"""Components shared by RaNW and its MLP-head ablation: the edge-importance estimator, the edge-mask sampler, the
mixture prior on the edge importance, and the training / evaluation loop."""

import warnings

import torch
import torch.nn as nn

from torch_geometric.utils import sort_edge_index
from torch_geometric.nn import InstanceNorm

from sklearn.metrics import roc_auc_score, accuracy_score


class BatchSequential(nn.Sequential):
    def forward(self, inputs, batch):
        for module in self._modules.values():
            if isinstance(module, InstanceNorm):
                inputs = module(inputs, batch)
            else:
                inputs = module(inputs)
        return inputs


class MLP(BatchSequential):
    def __init__(self, channels, dropout, bias=True):
        m = []
        for i in range(1, len(channels)):
            m.append(nn.Linear(channels[i - 1], channels[i], bias))
            if i < len(channels) - 1:
                m.append(InstanceNorm(channels[i]))
                m.append(nn.ReLU())
                m.append(nn.Dropout(dropout))
        super(MLP, self).__init__(*m)


class EdgeImportanceEstimator(nn.Module):
    """f_phi: maps the node embeddings (h_u, h_v) of an edge to its importance logit."""

    def __init__(self, args):
        super(EdgeImportanceEstimator, self).__init__()
        hidden_dim = args.hidden_dim
        self.mlp = MLP([hidden_dim * 2, hidden_dim * 2, hidden_dim, 1], dropout=args.extractor_dropout_p)

    def forward(self, emb, edge_index, batch):
        col, row = edge_index
        f12 = torch.cat([emb[col], emb[row]], dim=-1)
        edge_log_logits = self.mlp(f12, batch[col])
        return edge_log_logits.view(-1)


class MixturePrior(nn.Module):
    """Mixture prior on the edge importance alpha.

        L_prior = -mean(log(a * K(alpha; mu1, sigma1) + (1 - a) * K(alpha; mu2, sigma2))),
        K(x; mu, sigma) = exp(-(x - mu)^2 / (2 * sigma^2))

    K is an unnormalized Gaussian kernel (0 < K <= 1), so L_prior is non-negative up to the numerical constant `eps`.
    mu1, mu2 and a are fixed. sigma1 and sigma2 are fixed by default; with `--learn_prior_sigma` they are trained as
    sigma = exp(s), and gamma * (sigma1^2 + sigma2^2) is added to keep them from growing without bound.
    """

    def __init__(self, args):
        super(MixturePrior, self).__init__()
        self.mu1 = float(args.prior_mu1)
        self.mu2 = float(args.prior_mu2)
        self.a = float(args.prior_weight)
        self.learnable = bool(getattr(args, 'learn_prior_sigma', False))
        # prior_var1 / prior_var2 are standard deviations, despite their names
        if self.learnable:
            self.gamma = float(args.gamma)
            if self.gamma <= 0:
                warnings.warn('--learn_prior_sigma with gamma <= 0: nothing stops sigma from growing until the prior '
                              'vanishes (score -> 1); use gamma > 0')
            self.log_sigma1 = nn.Parameter(torch.log(torch.tensor(float(args.prior_var1))))
            self.log_sigma2 = nn.Parameter(torch.log(torch.tensor(float(args.prior_var2))))
        else:
            self._var1 = float(args.prior_var1) ** 2
            self._var2 = float(args.prior_var2) ** 2

    def variances(self):
        if self.learnable:
            return torch.exp(2 * self.log_sigma1), torch.exp(2 * self.log_sigma2)
        return self._var1, self._var2

    def penalty(self):
        if not self.learnable:
            return 0.0
        var1, var2 = self.variances()
        return self.gamma * (var1 + var2)

    @staticmethod
    def _gaussian_kernel(x, mu, var):
        return torch.exp(-0.5 * (x - mu) ** 2 / var)

    def log_prob(self, alpha, eps=1e-10):
        var1, var2 = self.variances()
        k1 = self._gaussian_kernel(alpha, self.mu1, var1)
        k2 = self._gaussian_kernel(alpha, self.mu2, var2)
        score = self.a * k1 + (1 - self.a) * k2
        return torch.log(score + eps)


def reorder_like(from_edge_index, to_edge_index, values):
    from_edge_index, values = sort_edge_index(from_edge_index, values)
    ranking_score = to_edge_index[0] * (to_edge_index.max() + 1) + to_edge_index[1]
    ranking = ranking_score.argsort().argsort()
    if not (from_edge_index[:, ranking] == to_edge_index).all():
        raise ValueError("Edges in from_edge_index and to_edge_index are different, impossible to match both.")
    return values[ranking]


def concrete_sample(edge_log_logits, temp, training):
    """Binary-Concrete edge mask during training, the deterministic mask sigmoid(logits) otherwise."""
    if training:
        random_noise = torch.empty_like(edge_log_logits).uniform_(1e-10, 1 - 1e-10)
        random_noise = torch.log(random_noise) - torch.log(1.0 - random_noise)
        edge_mask = ((edge_log_logits + random_noise) / temp).sigmoid()
    else:
        edge_mask = edge_log_logits.sigmoid()
    return edge_mask


@torch.no_grad()
def eval_one_batch(model, data):
    model.eval()
    alpha, p_hat, loss, loss_dict = model.forward_pass(data, training=False)
    return alpha.cpu().reshape(-1), loss_dict, p_hat.data.cpu()


def train_one_batch(model, optimizer, data):
    model.train()
    alpha, p_hat, loss, loss_dict = model.forward_pass(data, training=True)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return alpha.cpu().reshape(-1), loss_dict, p_hat.data.cpu()


def get_preds(p_hat, multi_label):
    if multi_label:
        preds = torch.where(p_hat >= 0.5, 1, 0)
        scores = p_hat
    else:
        scores = p_hat[:, 1] if p_hat.size(-1) == 2 else p_hat
        _, preds = torch.max(p_hat, -1)
    return scores, preds


def get_eval_score(clf_labels, p_hat, args, evaluator=None):
    if args.task == 'reg':
        return {'acc': 0, 'auc': 0}

    scores, preds = get_preds(p_hat, args.multi_label)
    if args.multi_label:
        metrics = {
            'acc': accuracy_score(clf_labels.to(torch.long), preds),
            'auc': evaluator.eval({'y_true': clf_labels, 'y_pred': scores})['rocauc'],
        }
    else:
        if args.dataset in ['IMDB-MULTI', 'COLLAB', 'spmotif', 'qed', 'hlm', 'rlm', 'mlm', 'MNIST']:
            auc = 0
        else:
            auc = roc_auc_score(clf_labels, scores)
        metrics = {'acc': accuracy_score(clf_labels, preds), 'auc': auc}

    return metrics


def run_one_epoch(model, optimizer, data_loader, phase, device, args, evaluator=None):
    loader_len = len(data_loader)

    all_clf_labels, all_p_hat = [], []
    all_loss_dict = {}

    for idx, batch in enumerate(data_loader):
        batch = batch.to(device)
        if phase == 'train':
            alpha, loss_dict, p_hat = train_one_batch(model, optimizer, batch)
        else:
            alpha, loss_dict, p_hat = eval_one_batch(model, batch)

        for k, v in loss_dict.items():
            all_loss_dict[k] = all_loss_dict.get(k, 0) + v

        all_clf_labels.append(batch.y.data.cpu().view(len(batch.y), -1))
        all_p_hat.append(p_hat)

        if idx == loader_len - 1:
            all_clf_labels = torch.cat(all_clf_labels)
            all_p_hat = torch.cat(all_p_hat)

            for k, v in all_loss_dict.items():
                all_loss_dict[k] = v / loader_len
            metrics = get_eval_score(all_clf_labels, all_p_hat, args, evaluator=evaluator)

    return all_loss_dict['loss'], metrics
