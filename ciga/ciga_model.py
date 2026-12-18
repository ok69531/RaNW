"""CIGA: Causality Inspired Invariant Graph LeArning (Chen et al., NeurIPS 2022), ported from https://github.com/LFhase/CIGA.

    featurizer   h = GNN_enc(G)
    edge scores  s_(u,v) = edge_att([h_u, h_v])
    split        G_c = the ceil(r * #edges) highest-scored edges of each graph,  G_s = the remaining edges
    classifier   y_c = f(G_c) with messages weighted by sigmoid(s_e),  y_s = f_spu(G_s) with weights sigmoid(-s_e)

    L = CE(y_c, y) + contrast * L_contrast(rep_c, y) + spu_coe * L_hinge

L_contrast is a supervised contrastive loss on the invariant subgraphs (alpha of the paper); L_hinge is the mean of CE(y_s, y)
over the graphs whose spurious-subgraph loss exceeds their invariant-subgraph loss (beta of the paper, 0 = CIGAv1).

Differences from the original code:
  * no edge features and no OGB / DrugOOD encoders;
  * `--contrast_rep feat` pools the embeddings of the nodes of G_c (the original indexes them with renumbered node ids);
  * the NaN contrastive loss of a batch without a same-label pair is replaced by 0;
  * the unused `log_sigmas` parameter is dropped.
"""

import sys
sys.path.append('..')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import degree

from ciga_gnn import GNN, gnn_node
from ciga_utils import clear_masks, relabel, set_masks

POOLS = {'add': global_add_pool, 'max': global_max_pool, 'mean': global_mean_pool}


# top-k edges of every graph
def sparse_sort(src, index, dim=0, descending=False, eps=1e-12):
    """Sorts `src` within every group of `index`; the groups stay in ascending order."""
    f_src = src.float()
    f_min, f_max = f_src.min(dim)[0], f_src.max(dim)[0]
    norm = (f_src - f_min) / (f_max - f_min + eps) + index.float() * (-1) ** int(descending)
    perm = norm.argsort(dim=dim, descending=descending)
    return src[perm], perm


def sparse_topk(src, index, ratio, dim=0, descending=False, eps=1e-12):
    """(indices of the ceil(ratio * n_g) highest (descending) scores of every group g, indices of the rest)."""
    rank, perm = sparse_sort(src, index, dim, descending, eps)
    num = degree(index, dtype=torch.long)
    k = (ratio * num.to(float)).ceil().to(torch.long)
    start_indices = torch.cat([torch.zeros((1,), device=src.device, dtype=torch.long), num.cumsum(0)])
    mask = [torch.arange(k[i], dtype=torch.long, device=src.device) + start_indices[i] for i in range(len(num))]
    mask = torch.cat(mask, dim=0)
    mask = torch.zeros_like(index, device=index.device).index_fill(0, mask, 1).bool()
    return perm[mask], perm[~mask]


# model
class CIGA(nn.Module):
    def __init__(self, input_dim, output_dim, args):
        super(CIGA, self).__init__()
        if args.task == 'reg' or getattr(args, 'multi_label', False):
            raise NotImplementedError(f'CIGA supports single-label graph classification only (task={args.task}, '
                                      f'multi_label={getattr(args, "multi_label", False)})')
        if output_dim < 2:
            raise ValueError(f'classification needs >= 2 classes, got {output_dim}')
        self.args = args
        self.ratio = args.r
        self.c_rep, self.c_pool, self.s_rep, self.c_in = (args.contrast_rep.lower(), args.contrast_pooling.lower(),
                                                          args.spurious_rep.lower(), args.classifier_input_feat.lower())
        emb_dim = args.emb_dim

        # featurizer: node embeddings, and the MLP that scores an edge from the embeddings of its two end points
        self.gnn_encoder = gnn_node(args.num_layers, emb_dim, input_dim, args.dropout, 'last', False, args.model, args.virtual_node)
        self.edge_att = nn.Sequential(nn.Linear(emb_dim * 2, emb_dim * 4), nn.ReLU(), nn.Linear(emb_dim * 4, 1))

        # classifier on the invariant subgraph; its second head predicts from the spurious one
        c_dim = emb_dim if args.classifier_emb_dim < 0 else args.classifier_emb_dim
        c_input_dim = input_dim if self.c_in == 'raw' else emb_dim
        self.classifier = GNN(num_class=output_dim, num_layer=args.num_layers, emb_dim=c_dim, input_dim=c_input_dim,
                              gnn_type=args.model, virtual_node=args.virtual_node, residual=False, drop_ratio=args.dropout, JK='last',
                              graph_pooling=args.pooling, pred_head='spu' if self.s_rep == 'conv' else 'inv')

    # rationale
    def edge_scores(self, batch, h=None):
        """One raw score per entry of `batch.edge_index`."""
        if h is None:
            h = self.gnn_encoder(batch)
        row, col = batch.edge_index
        return self.edge_att(torch.cat([h[row], h[col]], dim=-1)).view(-1)

    def split_graph(self, data, edge_score, ratio):
        """((causal edge index, weight), (spurious edge index, weight)): the top ceil(ratio * #edges) edges of every graph and the rest.
        The weights are the scores (causal) and the negated scores (spurious)."""
        idx_reserve, idx_drop = sparse_topk(edge_score, data.batch[data.edge_index[0]], ratio, descending=True)
        return (data.edge_index[:, idx_reserve], edge_score[idx_reserve]), (data.edge_index[:, idx_drop], -edge_score[idx_drop])

    # forward
    def forward(self, batch, return_data='pred', return_spu=False):
        """return_data = 'pred': the logits of the invariant subgraph;  'rep': (logits, the classifier's graph representation of G_c);
        'feat': (logits, the featurizer's node embeddings of G_c pooled with `contrast_pooling`). With `return_spu` the logits are the
        pair (invariant, spurious)."""
        h = self.gnn_encoder(batch)
        pred_edge_weight = self.edge_scores(batch, h)
        if self.ratio < 0:  # the whole graph is both the invariant and the spurious subgraph
            (causal_edge_index, causal_edge_weight), (spu_edge_index, spu_edge_weight) = \
                (batch.edge_index, pred_edge_weight), (batch.edge_index, pred_edge_weight)
        else:
            (causal_edge_index, causal_edge_weight), (spu_edge_index, spu_edge_weight) = self.split_graph(batch, pred_edge_weight, self.ratio)

        feats = batch.x if self.c_in == 'raw' else h  # the input features of the classifier (--classifier_input_feat)
        causal_x, causal_edge_index, causal_batch, causal_nodes = relabel(feats, causal_edge_index, batch.batch)
        causal_graph = Data(x=causal_x, edge_index=causal_edge_index, batch=causal_batch)
        set_masks(causal_edge_weight, self.classifier)
        causal_pred, causal_rep = self.classifier(causal_graph, get_rep=True)
        clear_masks(self.classifier)

        if return_spu:
            spu_x, spu_edge_index, spu_batch, _ = relabel(feats, spu_edge_index, batch.batch)
            spu_graph = Data(x=spu_x, edge_index=spu_edge_index, batch=spu_batch)
            set_masks(spu_edge_weight, self.classifier)
            if self.s_rep == 'conv':
                spu_pred, _ = self.classifier.get_spu_pred_forward(spu_graph, get_rep=True)
            else:
                spu_pred, _ = self.classifier.get_spu_pred(spu_graph, get_rep=True)
            clear_masks(self.classifier)
            causal_pred = (causal_pred, spu_pred)

        return_data = return_data.lower()
        if return_data == 'pred':
            return causal_pred
        if return_data == 'rep':
            return causal_pred, causal_rep
        if return_data == 'feat':
            if self.c_pool not in POOLS:
                raise Exception('Not implemented contrastive feature pooling')
            return causal_pred, POOLS[self.c_pool](h[causal_nodes], batch=causal_batch)
        raise Exception('Not support return type')


@torch.no_grad()
def get_edge_importance(model, data):
    """score_fn of module.interpretation.interpretation_auc: the raw edge score of the featurizer."""
    model.eval()
    return model.edge_scores(data)


# objective
def get_contrast_loss(causal_rep, labels, normalize=True, contrast_t=1.0, sampling='mul'):
    """Supervised contrastive loss of the invariant-subgraph representations; positives are the graphs of the same class.
    `sampling`: 'mul' (all positives), 'var' ('mul' plus the variance of the per-graph terms), 'single' (one random positive and
    one random negative per graph)."""
    sampling = sampling.lower()
    if normalize:
        causal_rep = F.normalize(causal_rep)
    if sampling in ('mul', 'var'):
        device = causal_rep.device
        mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(1).T).float().to(device)
        anchor_dot_contrast = torch.div(torch.matmul(causal_rep, causal_rep.T), contrast_t)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        batch_size = labels.size(0)
        # mask out the self-contrast cases
        logits_mask = torch.scatter(torch.ones_like(mask), 1, torch.arange(batch_size).view(-1, 1).to(device), 0)
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        # mean log-likelihood over the positives (a graph without any positive is skipped)
        is_valid = mask.sum(1) != 0
        if not is_valid.any():
            return causal_rep.sum() * 0.0
        mean_log_prob_pos = (mask * log_prob).sum(1)[is_valid] / mask.sum(1)[is_valid]
        contrast_loss = -mean_log_prob_pos.mean()
        if sampling == 'var':
            contrast_loss = contrast_loss + mean_log_prob_pos.var()
        return contrast_loss
    if sampling == 'single':
        N = causal_rep.size(0)
        pos_idx = torch.arange(N)
        neg_idx = torch.randperm(N)
        for i in range(N):
            for j in range(N):
                if labels[i] == labels[j]:
                    pos_idx[i] = j
                else:
                    neg_idx[i] = j
        return -torch.mean(torch.bmm(causal_rep.unsqueeze(1), causal_rep[pos_idx].unsqueeze(1).transpose(1, 2)) -
                           torch.matmul(causal_rep.unsqueeze(1), causal_rep[neg_idx].unsqueeze(1).transpose(1, 2)))
    raise NotImplementedError(f"contrast sampling {sampling!r}: 'mul', 'var' and 'single' are ported ('cnc' / 'cncp' need a pre-trained ERM model)")


def get_hinge_loss(spu_logits, causal_logits, labels):
    """Mean spurious-subgraph CE over the graphs whose spurious loss exceeds their invariant loss."""
    spu_pred_loss = F.cross_entropy(spu_logits, labels, reduction='none')
    pred_loss = F.cross_entropy(causal_logits, labels, reduction='none')
    spu_loss_weight = torch.zeros(spu_pred_loss.size()).to(spu_pred_loss.device)
    spu_loss_weight[spu_pred_loss > pred_loss] = 1.0
    return spu_pred_loss.dot(spu_loss_weight) / ((spu_pred_loss > pred_loss).sum() + 1e-6), pred_loss.mean()


def ciga_loss(model, graph):
    """(loss, {'loss', 'cls', 'contrast', 'spu'}, logits) of one mini-batch; a term with weight 0 is not computed."""
    args = model.args
    y = graph.y.view(-1).to(torch.long)
    rep_type = 'feat' if args.contrast_rep.lower() == 'feat' else 'rep'
    spu_loss = torch.zeros(1, device=y.device)
    if args.spu_coe > 0:
        (causal_pred, spu_pred), causal_rep = model(graph, return_data=rep_type, return_spu=True)
        spu_loss, pred_loss = get_hinge_loss(spu_pred, causal_pred, y)
    else:
        causal_pred, causal_rep = model(graph, return_data=rep_type)
        pred_loss = F.cross_entropy(causal_pred, y)
    contrast_loss = torch.zeros(1, device=y.device)
    if args.contrast > 0:
        contrast_loss = get_contrast_loss(causal_rep, y, normalize=not args.not_norm, contrast_t=args.contrast_t,
                                          sampling=args.contrast_sampling)
    loss = pred_loss + args.contrast * contrast_loss + args.spu_coe * spu_loss
    return loss, {'loss': loss.item(), 'cls': pred_loss.item(), 'contrast': float(contrast_loss), 'spu': float(spu_loss)}, causal_pred


def make_train_loader(train, batch_size):
    """Training loader; a trailing batch with a single graph is dropped."""
    return DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=len(train) % batch_size == 1)
