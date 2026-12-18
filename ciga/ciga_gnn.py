"""GNN of CIGA (models/conv.py and models/gnn.py of https://github.com/LFhase/CIGA), with a linear node encoder and no edge features.

`GNN` is the classifier: node GNN, graph pooling, the prediction head of the invariant subgraph and the head `spu_fw` of the
spurious subgraph:
    pred_head = 'inv'  (--spurious_rep rep )  the same node GNN and pooling, with the representation detached
    pred_head = 'spu'  (--spurious_rep conv)  its own one-layer GNN `spu_gcn`
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import degree


class GINConv(MessagePassing):
    def __init__(self, emb_dim):
        super(GINConv, self).__init__(aggr='add')
        self.mlp = nn.Sequential(nn.Linear(emb_dim, 2 * emb_dim), nn.BatchNorm1d(2 * emb_dim), nn.ReLU(), nn.Linear(2 * emb_dim, emb_dim))
        self.eps = nn.Parameter(torch.Tensor([0]))

    def forward(self, x, edge_index):
        return self.mlp((1 + self.eps) * x + self.propagate(edge_index, x=x))

    def message(self, x_j):
        return F.relu(x_j)


class GCNConv(MessagePassing):
    def __init__(self, emb_dim):
        super(GCNConv, self).__init__(aggr='add')
        self.linear = nn.Linear(emb_dim, emb_dim)
        self.root_emb = nn.Embedding(1, emb_dim)

    def forward(self, x, edge_index):
        x = self.linear(x)
        row, col = edge_index
        deg = degree(row, x.size(0), dtype=x.dtype) + 1
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        return self.propagate(edge_index, x=x, norm=norm) + F.relu(x + self.root_emb.weight) * 1. / deg.view(-1, 1)

    def message(self, x_j, norm):
        return norm.view(-1, 1) * F.relu(x_j)


def _conv(gnn_type, emb_dim):
    if gnn_type == 'gin':
        return GINConv(emb_dim)
    if gnn_type == 'gcn':
        return GCNConv(emb_dim)
    raise ValueError(f"CIGA's GNN is implemented for gnn_type 'gin' and 'gcn', got {gnn_type!r}")


class GNN_node(nn.Module):
    """Node representations: linear node encoder, `num_layer` x (conv, batch norm, relu, dropout; no relu after the last conv)."""

    def __init__(self, num_layer, emb_dim, input_dim, drop_ratio=0.5, JK='last', residual=False, gnn_type='gin'):
        super(GNN_node, self).__init__()
        self.num_layer, self.drop_ratio, self.JK, self.residual = num_layer, drop_ratio, JK, residual
        self.node_encoder = nn.Linear(input_dim, emb_dim)
        self.convs = nn.ModuleList([_conv(gnn_type, emb_dim) for _ in range(num_layer)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(emb_dim) for _ in range(num_layer)])

    def forward(self, batched_data):
        x, edge_index = batched_data.x, batched_data.edge_index
        h_list = [self.node_encoder(x)]
        for layer in range(self.num_layer):
            h = self.batch_norms[layer](self.convs[layer](h_list[layer], edge_index))
            if layer == self.num_layer - 1:  # no relu after the last layer
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)
            if self.residual:
                h += h_list[layer]
            h_list.append(h)
        if self.JK == 'last':
            return h_list[-1]
        return sum(h_list[:self.num_layer])  # JK == 'sum'


class GNN_node_Virtualnode(nn.Module):
    """GNN_node with a virtual node per graph (`--virtual_node`)."""

    def __init__(self, num_layer, emb_dim, input_dim, drop_ratio=0.5, JK='last', residual=False, gnn_type='gin'):
        super(GNN_node_Virtualnode, self).__init__()
        if num_layer < 2:
            raise ValueError('Number of GNN layers must be greater than 1.')
        self.num_layer, self.drop_ratio, self.JK, self.residual = num_layer, drop_ratio, JK, residual
        self.node_encoder = nn.Linear(input_dim, emb_dim)
        # the virtual node embedding is initialised to 0
        self.virtualnode_embedding = nn.Embedding(1, emb_dim)
        nn.init.constant_(self.virtualnode_embedding.weight.data, 0)
        self.convs = nn.ModuleList([_conv(gnn_type, emb_dim) for _ in range(num_layer)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(emb_dim) for _ in range(num_layer)])
        self.mlp_virtualnode_list = nn.ModuleList([
            nn.Sequential(nn.Linear(emb_dim, 2 * emb_dim), nn.BatchNorm1d(2 * emb_dim), nn.ReLU(),
                          nn.Linear(2 * emb_dim, emb_dim), nn.BatchNorm1d(emb_dim), nn.ReLU())
            for _ in range(num_layer - 1)])

    def forward(self, batched_data):
        x, edge_index, batch = batched_data.x, batched_data.edge_index, batched_data.batch
        virtualnode_embedding = self.virtualnode_embedding(torch.zeros(batch[-1].item() + 1).to(edge_index.dtype).to(edge_index.device))
        h_list = [self.node_encoder(x)]
        for layer in range(self.num_layer):
            # message from the virtual node to the graph nodes
            h_list[layer] = h_list[layer] + virtualnode_embedding[batch]
            h = self.batch_norms[layer](self.convs[layer](h_list[layer], edge_index))
            if layer == self.num_layer - 1:
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)
            if self.residual:
                h = h + h_list[layer]
            h_list.append(h)
            if layer < self.num_layer - 1:
                # message from the graph nodes to the virtual node, then an MLP
                virtualnode_embedding_temp = global_add_pool(h_list[layer], batch) + virtualnode_embedding
                update = F.dropout(self.mlp_virtualnode_list[layer](virtualnode_embedding_temp), self.drop_ratio, training=self.training)
                virtualnode_embedding = virtualnode_embedding + update if self.residual else update
        if self.JK == 'last':
            return h_list[-1]
        return sum(h_list[:self.num_layer])


def gnn_node(num_layer, emb_dim, input_dim, drop_ratio, JK, residual, gnn_type, virtual_node):
    cls = GNN_node_Virtualnode if virtual_node else GNN_node
    return cls(num_layer, emb_dim, input_dim=input_dim, drop_ratio=drop_ratio, JK=JK, residual=residual, gnn_type=gnn_type)


class GNN(nn.Module):
    """Classifier of CIGA (see the module docstring)."""

    def __init__(self, num_class, num_layer=5, emb_dim=300, input_dim=1, gnn_type='gin', virtual_node=True, residual=False,
                 drop_ratio=0.5, JK='last', graph_pooling='mean', pred_head='inv'):
        super(GNN, self).__init__()
        self.num_layer, self.drop_ratio, self.JK, self.emb_dim, self.num_class = num_layer, drop_ratio, JK, emb_dim, num_class
        self.graph_pooling = graph_pooling
        self.gnn_node = gnn_node(num_layer, emb_dim, input_dim, drop_ratio, JK, residual, gnn_type, virtual_node)

        pools = {'sum': global_add_pool, 'mean': global_mean_pool, 'max': global_max_pool}
        if graph_pooling not in pools:
            raise ValueError(f"graph pooling must be one of {sorted(pools)}, got {graph_pooling!r}")
        self.pool = pools[graph_pooling]

        def mlp():
            return nn.Sequential(nn.Linear(emb_dim, 2 * emb_dim), nn.ReLU(), nn.Linear(2 * emb_dim, num_class))

        if pred_head not in ('inv', 'spu'):
            raise ValueError(f"pred_head must be 'inv' or 'spu', got {pred_head!r}")
        self.graph_pred_linear = mlp()   # the prediction from the invariant subgraph
        self.spu_mlp = mlp()  # the prediction from the spurious subgraph
        self.cq = nn.Linear(num_class, num_class)
        self.spu_fw = nn.Sequential(self.spu_mlp, self.cq)
        if pred_head == 'spu':
            self.spu_gcn = GNN_node(num_layer=1, emb_dim=emb_dim, input_dim=emb_dim, drop_ratio=drop_ratio, JK=JK,
                                    residual=residual, gnn_type=gnn_type)

    def forward(self, batched_data, get_rep=False):
        h_graph = self.pool(self.gnn_node(batched_data), batched_data.batch)
        if get_rep:
            return self.graph_pred_linear(h_graph), h_graph
        return self.graph_pred_linear(h_graph)

    def get_spu_pred(self, batched_data, get_rep=False):
        """pred_head 'inv': the graph representation is detached."""
        h_graph = self.pool(self.gnn_node(batched_data), batched_data.batch).detach()
        if get_rep:
            return self.spu_fw(h_graph), h_graph
        return self.spu_fw(h_graph)

    def get_spu_pred_forward(self, batched_data, get_rep=False):
        """pred_head 'spu': the spurious prediction from its own GNN layer."""
        h_graph = self.pool(self.spu_gcn(batched_data), batched_data.batch)
        if get_rep:
            return self.spu_fw(h_graph), h_graph
        return self.spu_fw(h_graph)
