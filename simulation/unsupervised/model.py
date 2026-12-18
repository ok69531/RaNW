"""Graph Autoencoder (GAE) on the GIN encoder of RaNW.

    encoder  H_i = f_theta(X_i, A_i)                      model/encoder.py: GNNEncoder.get_emb
    decoder  A_hat_{i,uv} = sigmoid(h_{i,u}^T h_{i,v})
    loss     L = 1/N sum_i 1/2 [ mean_{(u,v) in P_i} -log A_hat_{i,uv} + mean_{(u,v) in Q_i} -log(1 - A_hat_{i,uv}) ]

P_i / Q_i are the edge / non-edge node pairs u < v of graph i. Labels and rationales are not used. The encoder ends with a ReLU,
so A_hat >= 0.5 for every pair and the loss is at least log(2) / 2.
"""

from argparse import Namespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_adj, to_dense_batch

from model.encoder import GNNEncoder


def build_encoder(input_dim, hidden_dim, num_layers, dropout_p, readout='max'):
    """The encoder of the simulation. `dataset='spmotif'` selects the linear node encoder without edge features; `readout` is only used
    for graph pooling."""
    args = Namespace(dataset='spmotif', gnn_type='gin', hidden_dim=hidden_dim, num_layers=num_layers,
                     dropout_p=dropout_p, readout=readout)
    return GNNEncoder(input_dim, args)


class GAE(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, data):
        """(total_nodes, d) node embeddings of a batch."""
        return self.encoder.get_emb(data)


def dense_pairs(h, edge_index, batch):
    """Per graph: logits (B, n, n), adjacency (B, n, n) and the mask of the valid pairs u < v."""
    z, node_mask = to_dense_batch(h, batch)                      # (B, n, d), (B, n)
    logits = torch.bmm(z, z.transpose(1, 2))
    adj = (to_dense_adj(edge_index, batch, max_num_nodes=z.size(1)) > 0).to(logits.dtype)
    upper = torch.ones_like(adj[0]).triu(diagonal=1).bool()  # each undirected pair once
    pairs = node_mask.unsqueeze(1) & node_mask.unsqueeze(2) & upper
    return logits, adj, pairs


def gae_loss_terms(h, edge_index, batch):
    """(edge_term, nonedge_term) per graph: the mean BCE over the edge pairs and over the non-edge pairs."""
    logits, adj, pairs = dense_pairs(h, edge_index, batch)
    bce = F.binary_cross_entropy_with_logits(logits, adj, reduction='none')
    terms = []
    for mask in (pairs & (adj > 0), pairs & (adj == 0)):
        mask = mask.to(bce.dtype)
        terms.append((bce * mask).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp(min=1))
    return terms[0], terms[1]


class FrozenGNNEncoder(GNNEncoder):
    """GNNEncoder that stays in evaluation mode when `.train()` is called on a model that contains it."""

    def train(self, mode=True):
        return super().train(False)


def load_pretrained_encoder(path, device='cpu', freeze=True, readout='max'):
    """The trained encoder of `encoder.pt`. With `freeze` it has no gradients and stays in evaluation mode; gradients still flow
    through it to the edge mask."""
    ckpt = torch.load(path, map_location=device)
    encoder = build_encoder(ckpt['input_dim'], readout=readout, **ckpt['encoder_args'])
    encoder.load_state_dict(ckpt['state_dict'])
    if freeze:
        encoder.__class__ = FrozenGNNEncoder
        encoder.requires_grad_(False)
        encoder.eval()
    return encoder.to(device)
