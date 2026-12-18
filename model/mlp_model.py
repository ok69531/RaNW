"""RaNW-MLP: RaNW with the Nadaraya-Watson head replaced by a 2-layer MLP classifier (ablation of the prediction head).

The encoder, the edge importance, the edge mask and the mixture prior are those of RaNW (model/ranw_model.py: XGNNNW):

    p(c | z_i) = softmax(W2 relu(W1 z_i + b1) + b2)
    L = pred_loss_coef * CrossEntropy(p, y) + prior_loss_coef * L_prior
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.encoder import GNNEncoder
from model.xgnn import EdgeImportanceEstimator, MixturePrior, concrete_sample

from model.ranw_model import XGNNNW, make_train_loader, get_edge_importance  # noqa: F401


# not part of the parser of module/ranw_argument.py
MLP_HEAD_DEFAULTS = {'clf_hidden_dim': 64, 'clf_dropout_p': 0.0}


def with_mlp_head_defaults(args):
    for k, v in MLP_HEAD_DEFAULTS.items():
        if not hasattr(args, k):
            setattr(args, k, v)
    return args


class MLPClassifier(nn.Module):
    def __init__(self, args, output_dim):
        super(MLPClassifier, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(args.hidden_dim, args.clf_hidden_dim),
            nn.ReLU(),
            nn.Dropout(args.clf_dropout_p),
            nn.Linear(args.clf_hidden_dim, output_dim),
        )

    def forward(self, z):
        return self.mlp(z)


class XGNNMLP(nn.Module):
    _edge_log_logits = XGNNNW._edge_log_logits
    edge_alpha = XGNNNW.edge_alpha

    def __init__(self, input_dim, output_dim, args):
        super(XGNNMLP, self).__init__()
        if args.task == 'reg' or args.multi_label:
            raise NotImplementedError(f'RaNW-MLP supports single-label graph classification only (task={args.task}, multi_label={args.multi_label})')
        if output_dim < 2:
            raise ValueError(f'classification needs >= 2 classes, got {output_dim}')
        args = with_mlp_head_defaults(args)

        self.args = args
        self.num_classes = output_dim
        self.encoder = GNNEncoder(input_dim, args)
        self.edge_importance = EdgeImportanceEstimator(args)
        self.classifier = MLPClassifier(args, output_dim)
        self.mixture_prior = MixturePrior(args)

    def embed(self, data, training):
        """(alpha, z): the edge importance and the embedding z = f_theta(G, M) of the selected subgraph."""
        emb = self.encoder.get_emb(data)
        edge_log_logits = self._edge_log_logits(emb, data)
        alpha = edge_log_logits.sigmoid()
        edge_mask = concrete_sample(edge_log_logits, temp=self.args.tau, training=training)
        z = self.encoder.pool_graph(self.encoder.get_emb(data, edge_atten=edge_mask), data.batch)
        return alpha, z

    def __loss__(self, alpha, logits, clf_labels):
        pred_loss = F.cross_entropy(logits, clf_labels.to(torch.long).view(-1))
        prior_loss = -self.mixture_prior.log_prob(alpha).mean() + self.mixture_prior.penalty()
        pred_loss = pred_loss * self.args.pred_loss_coef
        prior_loss = prior_loss * self.args.prior_loss_coef
        loss = pred_loss + prior_loss
        return loss, {'loss': loss.item(), 'pred': pred_loss.item(), 'prior': prior_loss.item()}

    def forward_pass(self, data, training):
        alpha, z = self.embed(data, training)
        logits = self.classifier(z)
        loss, loss_dict = self.__loss__(alpha, logits, data.y.view(-1))
        return alpha.data, F.softmax(logits, dim=-1).data, loss, loss_dict
