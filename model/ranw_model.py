import math
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from torch_sparse import transpose
from torch_geometric.utils import is_undirected

from model.encoder import GNNEncoder
from model.xgnn import (EdgeImportanceEstimator, MixturePrior, concrete_sample, reorder_like,
                        run_one_epoch, get_preds, get_eval_score)  # noqa: F401

from module.ranw_argument import parse_num_references, resolve_num_eval_references


# finite stand-in for log(0): a fully masked row of a log-sum-exp keeps a defined gradient
_LOG_ZERO = -1e30


class SharedKernelMLP(nn.Module):
    """f_psi: z -> u, the MLP shared by the target and the reference graphs."""

    def __init__(self, args):
        super(SharedKernelMLP, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(args.hidden_dim, args.kernel_hidden_dim),
            nn.ReLU(),
            nn.Dropout(args.kernel_dropout_p),
            nn.Linear(args.kernel_hidden_dim, args.kernel_output_dim),
        )

    def forward(self, z):
        return self.mlp(z)


class GaussianKernelNW(nn.Module):
    """Smoothed Nadaraya-Watson class probabilities with a learned Gaussian kernel.

        u = f_psi(z),      k_psi(z_i, z_j) = exp(-||u_i - u_j||^2 / (2 tau^2))

        m~_c(z_i) = ( sum_{j in R_i} k_psi(z_i, z_j) 1[y_j = c] + eps / C ) / ( sum_{j in R_i} k_psi(z_i, z_j) + eps )

    Computed in the log domain for numerical stability."""

    def __init__(self, args):
        super(GaussianKernelNW, self).__init__()
        self.f_psi = SharedKernelMLP(args)
        self.tau = args.kernel_tau
        self.smoothing = args.nw_smoothing
        self.chunk = args.kernel_chunk

    def project(self, z):
        return self.f_psi(z)

    def log_probs(self, u, u_ref, y_ref, num_classes, ref_mask=None):
        """log m~_c(z_i), shape (B, C), for targets u (B, D) and references u_ref (R, D) with labels y_ref (R,).
        ref_mask (B, R) marks the references each target may use (None = all)."""
        batch_size, num_ref = u.size(0), u_ref.size(0)
        # adding log_onehot to log k keeps only the references of each class
        log_onehot = torch.full((num_ref, num_classes), _LOG_ZERO, device=u.device, dtype=u.dtype)
        log_onehot.scatter_(1, y_ref.view(-1, 1), 0.0)

        total, per_class = [], []
        for start in range(0, num_ref, self.chunk):
            end = min(start + self.chunk, num_ref)
            squared_dist = (u.unsqueeze(1) - u_ref[start:end].unsqueeze(0)).pow(2).sum(-1)  # (B, r)
            log_k = -squared_dist / (2 * self.tau ** 2)
            if ref_mask is not None:
                log_k = log_k.masked_fill(~ref_mask[:, start:end], _LOG_ZERO)
            total.append(torch.logsumexp(log_k, dim=1))                                               # (B,)
            per_class.append(torch.logsumexp(log_k.unsqueeze(-1) + log_onehot[start:end], dim=1))    # (B, C)

        log_eps = torch.full((batch_size, 1), math.log(self.smoothing), device=u.device, dtype=u.dtype)
        log_den = torch.logsumexp(torch.cat([torch.stack(total, dim=1), log_eps], dim=1), dim=1)  # log(sum k + eps)
        log_num = torch.logsumexp(torch.cat(
            [torch.stack(per_class, dim=1), (log_eps - math.log(num_classes)).unsqueeze(-1).expand(-1, 1, num_classes)],
            dim=1), dim=1)                                                                              # (B, C)
        return log_num - log_den.unsqueeze(-1)


class XGNNNW(nn.Module):
    """RaNW: an explainable GNN with a Nadaraya-Watson prediction head (single-label graph classification).

    f_phi assigns an importance alpha to every edge. One mask M_i per graph (Binary-Concrete in training, alpha in
    evaluation) selects the rationale subgraph, whose embedding is z_i = f_theta(G_i, M_i). The class probabilities
    are the smoothed Nadaraya-Watson estimate over labeled reference graphs R_i embedded in the same way
    (GaussianKernelNW).

        L = pred_loss_coef * L_NW + prior_loss_coef * L_prior,    L_NW = -(1/B) sum_i log m~_{y_i}(z_i)

    Reference graphs:
      * training: K graphs drawn uniformly without replacement from the other graphs of the mini-batch. Gradients
        also flow through the references.
      * validation / test: labeled graphs of the training split, embedded with the current parameters
        (`reference_graphs`).
    """

    def __init__(self, input_dim, output_dim, args):
        super(XGNNNW, self).__init__()

        if args.task == 'reg' or args.multi_label:
            raise NotImplementedError(
                'RaNW supports single-label graph classification only '
                f'(task={args.task}, multi_label={args.multi_label})')
        if output_dim < 2:
            raise ValueError(f'classification needs >= 2 classes, got {output_dim}')

        self.args = args
        self.num_classes = output_dim
        self.num_train_refs = parse_num_references(args.num_reference_graphs, 'num_reference_graphs')

        self.encoder = GNNEncoder(input_dim, args)
        self.edge_importance = EdgeImportanceEstimator(args)
        self.kernel = GaussianKernelNW(args)
        self.mixture_prior = MixturePrior(args)

        self._eval_refs = None  # (u_ref, y_ref), only inside `reference_graphs`
        self.reset_reference_stats()

    def __loss__(self, alpha, log_probs, clf_labels):
        pred_loss = F.nll_loss(log_probs, clf_labels.to(torch.long).view(-1))
        prior_loss = -self.mixture_prior.log_prob(alpha).mean() + self.mixture_prior.penalty()

        pred_loss = pred_loss * self.args.pred_loss_coef
        prior_loss = prior_loss * self.args.prior_loss_coef
        loss = pred_loss + prior_loss

        loss_dict = {'loss': loss.item(), 'pred': pred_loss.item(), 'prior': prior_loss.item()}
        return loss, loss_dict

    def _edge_log_logits(self, emb, data):
        """Edge logits of f_phi, averaged over the two directions of an undirected edge."""
        edge_log_logits = self.edge_importance(emb, data.edge_index, data.batch)
        if is_undirected(data.edge_index):
            trans_idx, trans_val = transpose(data.edge_index, edge_log_logits, None, None, coalesced=False)
            trans_val_perm = reorder_like(trans_idx, data.edge_index, trans_val)
            edge_log_logits = (edge_log_logits + trans_val_perm) / 2
        return edge_log_logits

    def edge_alpha(self, data):
        """Edge importance alpha, one value per entry of data.edge_index; the interpretation score of the model."""
        emb = self.encoder.get_emb(data)
        return torch.sigmoid(self._edge_log_logits(emb, data))

    def embed(self, data, training):
        """(alpha, u): the edge importance and the kernel embedding u = f_psi(z) of the selected subgraph."""
        emb = self.encoder.get_emb(data)
        edge_log_logits = self._edge_log_logits(emb, data)
        alpha = torch.sigmoid(edge_log_logits)
        edge_mask = concrete_sample(edge_log_logits, temp=self.args.tau, training=training)
        emb_masked = self.encoder.get_emb(data, edge_atten=edge_mask)
        z = self.encoder.pool_graph(emb_masked, data.batch)
        return alpha, self.kernel.project(z)

    def _training_reference_mask(self, batch_size, device):
        """(B, B) bool mask: row i marks the K reference graphs of target i, drawn from the other B - 1 graphs."""
        if batch_size < 2:
            raise ValueError('a training batch needs >= 2 graphs: the reference graphs are the other graphs of the '
                             'mini-batch and a graph is never its own reference (see make_train_loader)')
        others = ~torch.eye(batch_size, dtype=torch.bool, device=device)
        k = self.num_train_refs
        if k is None or k >= batch_size - 1:
            return others
        scores = torch.rand(batch_size, batch_size, device=device).masked_fill(~others, 2.0)  # the diagonal sorts last
        chosen = scores.argsort(dim=1)[:, :k]
        return torch.zeros_like(others).scatter_(1, chosen, True)

    @contextmanager
    def reference_graphs(self, loader, device):
        """Embeds the labeled reference graphs of `loader` with the current parameters (evaluation mode) for the
        validation / test passes run inside the block."""
        was_training = self.training
        self.eval()
        us, ys = [], []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                _, u = self.embed(batch, training=False)
                us.append(u)
                ys.append(batch.y.view(-1).to(torch.long))
        self._eval_refs = (torch.cat(us), torch.cat(ys))
        try:
            yield
        finally:
            self._eval_refs = None
            self.train(was_training)

    def reset_reference_stats(self):
        self._ref_stats = {'train': [0, 0, 0], 'eval': [0, 0, 0]}  # targets without a same-class reference, targets, references

    def reference_stats(self):
        """Per phase, since `reset_reference_stats`: the fraction of targets without a reference of their own class
        and the mean number of references per target."""
        stats = {}
        for phase, (no_pos, total, refs) in self._ref_stats.items():
            if total:
                stats[phase] = {'no_pos_ref_rate': no_pos / total, 'mean_num_refs': refs / total}
        return stats

    @torch.no_grad()
    def _record_reference_stats(self, phase, y, y_ref, ref_mask):
        same_class = y.view(-1, 1) == y_ref.view(1, -1)
        if ref_mask is not None:
            same_class = same_class & ref_mask
            num_refs = ref_mask.sum().item()
        else:
            num_refs = y.numel() * y_ref.numel()
        stats = self._ref_stats[phase]
        stats[0] += int((~same_class.any(dim=1)).sum().item())
        stats[1] += y.numel()
        stats[2] += num_refs

    def forward_pass(self, data, training):
        alpha, u = self.embed(data, training)
        y = data.y.view(-1).to(torch.long)

        if training:
            ref_mask = self._training_reference_mask(u.size(0), u.device)
            u_ref, y_ref = u, y
            phase = 'train'
        else:
            if self._eval_refs is None:
                raise RuntimeError('no reference graphs: evaluate inside `with model.reference_graphs(train_loader, device):`')
            ref_mask = None
            u_ref, y_ref = self._eval_refs
            phase = 'eval'

        self._record_reference_stats(phase, y, y_ref, ref_mask)
        log_probs = self.kernel.log_probs(u, u_ref, y_ref, self.num_classes, ref_mask)  # (B, C) = log m~_c(z_i)
        loss, loss_dict = self.__loss__(alpha, log_probs, y)

        return alpha.data, log_probs.exp().data, loss, loss_dict


def make_train_loader(train, batch_size):
    """Training loader; a trailing batch with a single graph is dropped because it has no reference graph."""
    if batch_size < 2:
        raise ValueError('--batch_size must be >= 2: the training references are the other graphs of the mini-batch')
    return DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=len(train) % batch_size == 1)


def make_reference_loader(train, args, seed):
    """Loader of the validation / test reference graphs: a random subset of the training split, fixed by `seed`
    (size: see resolve_num_eval_references)."""
    graphs = train
    k = resolve_num_eval_references(args)
    if k is not None and k < len(train):
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))[:k].tolist()
        graphs = Subset(train, order)
    return DataLoader(graphs, batch_size=args.batch_size, shuffle=False)


def evaluate(model, optimizer, loader, reference_loader, phase, device, args):
    with model.reference_graphs(reference_loader, device):
        return run_one_epoch(model, optimizer, loader, phase, device, args)


@torch.no_grad()
def get_edge_importance(model, data):
    """score_fn of module.interpretation.interpretation_auc: the edge importance alpha."""
    model.eval()
    return model.edge_alpha(data)
