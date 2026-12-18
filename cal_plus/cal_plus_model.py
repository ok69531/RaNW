"""CAL+ model, ported from https://github.com/shuyao-wang/CAL-plus (SYN/model.py).

As in CAL, node and edge attention split the embedding into a context branch xc and an object (causal) branch xo. Here the
two branches are separate passes, because xc can come from a memory bank, and the combined branch pairs every xo with every
xc of the batch instead of one random permutation.
"""

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, BatchNorm1d, Sequential, ReLU
from torch_geometric.nn import global_add_pool, GINConv

from cal_plus_gcn_conv import GCNConv


class CausalGIN(torch.nn.Module):
    def __init__(self, num_features, num_classes, args, gfn=False, edge_norm=True):
        super(CausalGIN, self).__init__()

        hidden = args.hidden
        num_conv_layers = args.layers
        self.args = args
        self.global_pool = global_add_pool
        GConv = partial(GCNConv, edge_norm=edge_norm, gfn=gfn)
        hidden_in = num_features
        self.num_classes = num_classes
        self.task = args.task
        hidden_out = num_classes
        self.fc_num = args.fc_num

        if self.task == 'reg':
            self.criterion = torch.nn.MSELoss()
        self.bn_feat = BatchNorm1d(hidden_in)
        self.conv_feat = GCNConv(hidden_in, hidden, gfn=True)  # linear transform
        self.convs = torch.nn.ModuleList()
        for _ in range(num_conv_layers):
            self.convs.append(GINConv(
                Sequential(
                    Linear(hidden, hidden),
                    BatchNorm1d(hidden),
                    ReLU(),
                    Linear(hidden, hidden),
                    ReLU())))

        self.edge_att_mlp = nn.Linear(hidden * 2, 2)
        self.node_att_mlp = nn.Linear(hidden, 2)
        self.bnc = BatchNorm1d(hidden)
        self.bno = BatchNorm1d(hidden)
        self.context_convs = GConv(hidden, hidden)
        self.objects_convs = GConv(hidden, hidden)

        # context mlp
        self.fc1_bn_c = BatchNorm1d(hidden)
        self.fc1_c = Linear(hidden, hidden)
        self.fc2_bn_c = BatchNorm1d(hidden)
        self.fc2_c = Linear(hidden, hidden_out)
        # object mlp
        self.fc1_bn_o = BatchNorm1d(hidden)
        self.fc1_o = Linear(hidden, hidden)
        self.fc2_bn_o = BatchNorm1d(hidden)
        self.fc2_o = Linear(hidden, hidden_out)
        # combined (random) mlp
        if self.args.cat_or_add == "cat":
            self.fc1_bn_co = BatchNorm1d(hidden * 2)
            self.fc1_co = Linear(hidden * 2, hidden)
            self.fc2_bn_co = BatchNorm1d(hidden)
            self.fc2_co = Linear(hidden, hidden_out)
        elif self.args.cat_or_add == "add":
            self.fc1_bn_co = BatchNorm1d(hidden)
            self.fc1_co = Linear(hidden, hidden)
            self.fc2_bn_co = BatchNorm1d(hidden)
            self.fc2_co = Linear(hidden, hidden_out)
        else:
            assert False

        # BN initialization.
        for m in self.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0.0001)

    def get_emb(self, data):
        """Node embeddings of the shared backbone, before the context / object split."""
        x = data.x if data.x is not None else data.feat
        edge_index = data.edge_index
        x = self.bn_feat(x)
        x = F.relu(self.conv_feat(x, edge_index))
        for conv in self.convs:
            x = conv(x, edge_index)
        return x

    def forward_xc(self, data):
        x = self.get_emb(data)
        edge_index, batch = data.edge_index, data.batch
        row, col = edge_index

        edge_rep = torch.cat([x[row], x[col]], dim=-1)
        edge_att = F.softmax(self.edge_att_mlp(edge_rep), dim=-1)
        edge_weight_c = edge_att[:, 0]

        node_att = F.softmax(self.node_att_mlp(x), dim=-1)
        xc = node_att[:, 0].view(-1, 1) * x
        xc = F.relu(self.context_convs(self.bnc(xc), edge_index, edge_weight_c))
        xc = self.global_pool(xc, batch)
        return xc

    def forward_xo(self, data):
        x = self.get_emb(data)
        edge_index, batch = data.edge_index, data.batch
        row, col = edge_index

        edge_rep = torch.cat([x[row], x[col]], dim=-1)
        edge_att = F.softmax(self.edge_att_mlp(edge_rep), dim=-1)
        edge_weight_o = edge_att[:, 1]

        node_att = F.softmax(self.node_att_mlp(x), dim=-1)
        xo = node_att[:, 1].view(-1, 1) * x
        xo = F.relu(self.objects_convs(self.bno(xo), edge_index, edge_weight_o))
        xo = self.global_pool(xo, batch)
        return xo

    def forward(self, xo, xc):
        xc_logis = self.context_readout_layer(xc)
        xco_logis = self.random_readout_layer(xc, xo)
        xo_logis = self.objects_readout_layer(xo)
        return xc_logis, xo_logis, xco_logis

    def eval_forward(self, data):
        """Inference: the prediction of the object (causal) branch alone."""
        xo = self.forward_xo(data)
        return self.objects_readout_layer(xo)

    def context_readout_layer(self, x):
        # raw logits (task='cls') / raw scalar prediction (task='reg')
        x = self.fc1_bn_c(x)
        x = self.fc1_c(x)
        x = F.relu(x)
        x = self.fc2_bn_c(x)
        x = self.fc2_c(x)
        return x

    def objects_readout_layer(self, x):
        x = self.fc1_bn_o(x)
        x = self.fc1_o(x)
        x = F.relu(x)
        x = self.fc2_bn_o(x)
        x = self.fc2_o(x)
        return x

    def random_readout_layer(self, xc, xo):
        """Combines every xo_i with every xc_j; output row i * len(xc) + j corresponds to (xo_i, xc_j)."""
        if self.args.cat_or_add == "cat":
            xo_exp = xo.repeat_interleave(xc.shape[0], dim=0)
            xc_exp = xc.repeat(xo.shape[0], 1)
            x = torch.cat((xc_exp, xo_exp), dim=1)
        else:
            x = (xo.unsqueeze(1) + xc.unsqueeze(0)).contiguous().view(-1, self.args.hidden)

        x = self.fc1_bn_co(x)
        x = self.fc1_co(x)
        x = F.relu(x)
        x = self.fc2_bn_co(x)
        x = self.fc2_co(x)
        return x


@torch.no_grad()
def get_node_importance(model, data):
    """score_fn of module.interpretation.interpretation_auc: the node attention of the object (causal) branch."""
    model.eval()
    x = model.get_emb(data)
    node_att = F.softmax(model.node_att_mlp(x), dim=-1)
    return node_att[:, 1]


@torch.no_grad()
def predict_fn(model, data):
    """predict_fn of module.zinc_interpretation.zinc_interpretation_score: the prediction of the object (causal) branch."""
    model.eval()
    return model.eval_forward(data).view(-1)
