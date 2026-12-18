import torch
import torch.nn.functional as F

from torch_geometric.nn import MessagePassing
from torch_geometric.utils import degree

from ogb.graphproppred.mol_encoder import BondEncoder


class GINConv(MessagePassing):
    def __init__(self, emb_dim):
        super(GINConv, self).__init__(aggr='add')

        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(emb_dim, 2 * emb_dim),
            torch.nn.BatchNorm1d(2 * emb_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(2 * emb_dim, emb_dim),
        )
        self.eps = torch.nn.Parameter(torch.Tensor([0]))

    def forward(self, x, edge_index, edge_attr=None, edge_atten=None):
        out = self.mlp((1 + self.eps) * x + self.propagate(edge_index, x=x, edge_atten=edge_atten))
        return out

    def message(self, x_j, edge_atten=None):
        m = F.relu(x_j)
        if edge_atten is not None:
            m = m * edge_atten.view(-1, 1)
        return m

    def update(self, aggr_out):
        return aggr_out


class GINEConv(MessagePassing):
    def __init__(self, emb_dim):
        super(GINEConv, self).__init__(aggr='add')

        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(emb_dim, 2 * emb_dim),
            torch.nn.BatchNorm1d(2 * emb_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(2 * emb_dim, emb_dim),
        )
        self.eps = torch.nn.Parameter(torch.Tensor([0]))
        self.bond_encoder = BondEncoder(emb_dim=emb_dim)

    def forward(self, x, edge_index, edge_attr, edge_atten=None):
        edge_embedding = self.bond_encoder(edge_attr)
        out = self.mlp((1 + self.eps) * x + self.propagate(edge_index, x=x, edge_attr=edge_embedding, edge_atten=edge_atten))
        return out

    def message(self, x_j, edge_attr, edge_atten=None):
        m = F.relu(x_j + edge_attr)
        if edge_atten is not None:
            m = m * edge_atten.view(-1, 1)
        return m

    def update(self, aggr_out):
        return aggr_out


class GCNConv(MessagePassing):
    def __init__(self, emb_dim):
        super(GCNConv, self).__init__(aggr='add')

        self.linear = torch.nn.Linear(emb_dim, emb_dim)
        self.root_emb = torch.nn.Embedding(1, emb_dim)

    def forward(self, x, edge_index, edge_attr=None, edge_atten=None):
        x = self.linear(x)

        row, col = edge_index
        deg = degree(row, x.size(0), dtype=x.dtype) + 1
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        return self.propagate(edge_index, x=x, norm=norm, edge_atten=edge_atten) + \
            F.relu(x + self.root_emb.weight) * 1. / deg.view(-1, 1)

    def message(self, x_j, norm, edge_atten=None):
        m = norm.view(-1, 1) * F.relu(x_j)
        if edge_atten is not None:
            m = m * edge_atten.view(-1, 1)
        return m

    def update(self, aggr_out):
        return aggr_out


class GCNEConv(MessagePassing):
    def __init__(self, emb_dim):
        super(GCNEConv, self).__init__(aggr='add')

        self.linear = torch.nn.Linear(emb_dim, emb_dim)
        self.root_emb = torch.nn.Embedding(1, emb_dim)
        self.bond_encoder = BondEncoder(emb_dim=emb_dim)

    def forward(self, x, edge_index, edge_attr, edge_atten=None):
        x = self.linear(x)
        edge_embedding = self.bond_encoder(edge_attr)

        row, col = edge_index
        deg = degree(row, x.size(0), dtype=x.dtype) + 1
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        return self.propagate(edge_index, x=x, edge_attr=edge_embedding, norm=norm, edge_atten=edge_atten) + \
            F.relu(x + self.root_emb.weight) * 1. / deg.view(-1, 1)

    def message(self, x_j, edge_attr, norm, edge_atten=None):
        m = norm.view(-1, 1) * F.relu(x_j + edge_attr)
        if edge_atten is not None:
            m = m * edge_atten.view(-1, 1)
        return m

    def update(self, aggr_out):
        return aggr_out
