import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn.glob import global_mean_pool, global_add_pool, global_max_pool
from ogb.graphproppred.mol_encoder import AtomEncoder

from .conv_layers import GINConv, GINEConv, GCNConv, GCNEConv


def get_readout(readout):
    readout_dict = {'mean': global_mean_pool, 'sum': global_add_pool, 'max': global_max_pool}
    return readout_dict[readout.lower()]


class GNNEncoder(nn.Module):
    def __init__(self, input_dim, args):
        super(GNNEncoder, self).__init__()

        self.dataset = args.dataset
        self.hidden_dim = args.hidden_dim
        self.num_layers = args.num_layers
        self.dropout_p = args.dropout_p
        self.pool = get_readout(args.readout)

        if 'ogb' in args.dataset:
            self.node_encoder = AtomEncoder(emb_dim=self.hidden_dim)
        else:
            self.node_encoder = nn.Linear(input_dim, self.hidden_dim)

        self.convs = nn.ModuleList()
        for _ in range(self.num_layers):
            if args.gnn_type == 'gcn':
                self.convs.append(GCNEConv(self.hidden_dim) if 'ogb' in args.dataset else GCNConv(self.hidden_dim))
            else:
                self.convs.append(GINEConv(self.hidden_dim) if 'ogb' in args.dataset else GINConv(self.hidden_dim))

    def get_emb(self, data, edge_atten=None):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = data.edge_attr if 'ogb' in self.dataset else None

        node_features = self.node_encoder(x)
        for conv in self.convs:
            node_features = conv(node_features, edge_index, edge_attr, edge_atten=edge_atten)
            node_features = F.relu(node_features)
            node_features = F.dropout(node_features, p=self.dropout_p, training=self.training)

        return node_features

    def pool_graph(self, node_emb, batch):
        return self.pool(node_emb, batch)
