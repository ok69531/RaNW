import argparse
import os.path as osp
import random
import time
import sys
import torch
from torch import nn
from torch.nn import Linear, ReLU, ModuleList, Softmax, CrossEntropyLoss
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.nn import GCNConv, BatchNorm, MessagePassing, global_mean_pool ,global_max_pool, LEConv
from torch_geometric.data import DataLoader
import torch.nn.functional as F
from dir_utils import overload, split_graph, relabel, set_masks, clear_masks


class SPMotifNet(torch.nn.Module):
    def __init__(self, in_channels, num_classes, hid_channels=64, num_unit=2):
        super().__init__()

        self.num_unit = num_unit
        self.node_emb = Linear(in_channels, hid_channels)

        self.convs = ModuleList()
        self.relus = ModuleList()
        for i in range(num_unit):
            conv = LEConv(in_channels=hid_channels, out_channels=hid_channels)
            self.convs.append(conv)
            self.relus.append(ReLU())
        
        self.causal_mlp = torch.nn.Sequential(
            Linear(hid_channels, 2*hid_channels),
            ReLU(),
            Linear(2*hid_channels, num_classes)
        )

        self.conf_mlp = torch.nn.Sequential(
            Linear(hid_channels, 2*hid_channels),
            ReLU(),
            Linear(2*hid_channels, num_classes)
        )
        self.cq = Linear(num_classes, num_classes)
        self.conf_fw = torch.nn.Sequential(
            self.conf_mlp,
            self.cq
        )
    
    @overload
    def forward(self, x, edge_index, edge_attr, batch):
        node_x = self.get_node_reps(x, edge_index, edge_attr, batch)
        graph_x = global_mean_pool(node_x, batch)
        return self.get_causal_pred(graph_x)
    
    @overload
    def get_node_reps(self, x, edge_index, edge_attr, batch):
        x = self.node_emb(x)
        for conv, ReLU in \
                zip(self.convs, self.relus):
            x = conv(x=x, edge_index=edge_index, edge_weight=edge_attr)
            x = ReLU(x)
        node_x = x
        return node_x
    
    @overload
    def get_graph_rep(self, x, edge_index, edge_attr, batch):

        node_x = self.get_node_reps(x, edge_index, edge_attr, batch)
        graph_x = global_mean_pool(node_x, batch)
        return graph_x

    def get_causal_pred(self, causal_graph_x):
        pred = self.causal_mlp(causal_graph_x)
        return pred

    def get_conf_pred(self, conf_graph_x):
        pred = self.conf_fw(conf_graph_x)
        return pred

    def get_comb_pred(self, causal_graph_x, conf_graph_x):
        causal_pred = self.causal_mlp(causal_graph_x)
        conf_pred = self.conf_mlp(conf_graph_x).detach()
        return torch.sigmoid(conf_pred) * causal_pred

    def reset_parameters(self):
        with torch.no_grad():
            for param in self.parameters():
                param.uniform_(-1.0, 1.0)


class CausalAttNet(nn.Module):
    
    def __init__(self, in_channels, args):
        super(CausalAttNet, self).__init__()
        self.conv1 = LEConv(in_channels=in_channels, out_channels=args.channels)
        self.conv2 = LEConv(in_channels=args.channels, out_channels=args.channels)
        self.mlp = nn.Sequential(
            nn.Linear(args.channels*2, args.channels*4),
            nn.ReLU(),
            nn.Linear(args.channels*4, 1)
        )
        self.ratio = args.r
    
    def forward(self, data):
        # batch_norm
        x = F.relu(self.conv1(data.x, data.edge_index))
        x = self.conv2(x, data.edge_index)

        row, col = data.edge_index
        edge_rep = torch.cat([x[row], x[col]], dim=-1)
        edge_score = self.mlp(edge_rep).view(-1)

        row, col = data.edge_index
        edge_rep = torch.cat([x[row], x[col]], dim=-1)
        edge_score = self.mlp(edge_rep).view(-1)

        (causal_edge_index, causal_edge_attr, causal_edge_weight), \
        (conf_edge_index, conf_edge_attr, conf_edge_weight) = split_graph(data,edge_score, self.ratio)

        causal_x, causal_edge_index, causal_batch, _ = relabel(x, causal_edge_index, data.batch)
        conf_x, conf_edge_index, conf_batch, _ = relabel(x, conf_edge_index, data.batch)

        return (causal_x, causal_edge_index, causal_edge_attr, causal_edge_weight, causal_batch),\
                (conf_x, conf_edge_index, conf_edge_attr, conf_edge_weight, conf_batch),\
                edge_score


@torch.no_grad()
def get_edge_importance(att_net, data):
    """score_fn of module.interpretation.interpretation_auc: the edge score of CausalAttNet (`model` is `att_net`)."""
    att_net.eval()
    _, _, edge_score = att_net(data)
    return edge_score


class DIRPredictor:
    """The predictor g and the rationale extractor att_net as one model, for module.zinc_interpretation."""

    def __init__(self, g, att_net):
        self.g = g
        self.att_net = att_net

    def eval(self):
        self.g.eval()
        self.att_net.eval()


@torch.no_grad()
def predict_fn(model, data):
    """predict_fn of module.zinc_interpretation.zinc_interpretation_score: the prediction from the causal subgraph."""
    (causal_x, causal_edge_index, causal_edge_attr, causal_edge_weight, causal_batch), _, _ = model.att_net(data)
    set_masks(causal_edge_weight, model.g)
    out = model.g(x=causal_x, edge_index=causal_edge_index, edge_attr=causal_edge_attr, batch=causal_batch)
    clear_masks(model.g)
    return out.view(-1)
