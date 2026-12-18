from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, BatchNorm1d, Sequential, ReLU
from torch_geometric.nn import global_mean_pool, global_add_pool, GINConv, GATConv
from cal_gcn_conv import GCNConv
import random
from sklearn.metrics import roc_auc_score
import numpy as np
from itertools import accumulate


class CausalGIN(torch.nn.Module):
    def __init__(self, num_features,
                       num_classes, args,
                gfn=False,
                edge_norm=True):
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
        self.conv_feat = GCNConv(hidden_in, hidden, gfn=True) # linear transform
        self.bns_conv = torch.nn.ModuleList()
        self.convs = torch.nn.ModuleList()
        for i in range(num_conv_layers):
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
        self.bno= BatchNorm1d(hidden)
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
        # random mlp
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
            if isinstance(m, (torch.nn.BatchNorm1d)):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0.0001)

    def forward(self, data, eval_random=True, train_type="base"):

        x = data.x if data.x is not None else data.feat
        edge_index, batch = data.edge_index, data.batch
        row, col = edge_index
        x = self.bn_feat(x)
        x = F.relu(self.conv_feat(x, edge_index))
        
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
        
        edge_rep = torch.cat([x[row], x[col]], dim=-1)
        edge_att = F.softmax(self.edge_att_mlp(edge_rep), dim=-1)
        edge_weight_c = edge_att[:, 0]
        edge_weight_o = edge_att[:, 1]

        node_att = F.softmax(self.node_att_mlp(x), dim=-1)
        node_weight_c = node_att[:, 0] # non-causal
        node_weight_o = node_att[:, 1] # causal
        
        # graph embedding
        active = node_weight_o > 0.5
        active = active.squeeze()

        active_node_index = []
        node_number = [0]
        for i in range(batch[-1] + 1):
            node_number.append(len(batch[batch == i]))
        node_number = list(accumulate(node_number))

        for j in range(len(node_number) - 1):
            active_node_index.append(active[node_number[j] : node_number[j+1]].nonzero().squeeze().tolist())

        
        xc = node_weight_c.view(-1, 1) * x
        xo = node_weight_o.view(-1, 1) * x
        xc = F.relu(self.context_convs(self.bnc(xc), edge_index, edge_weight_c))
        xo = F.relu(self.objects_convs(self.bno(xo), edge_index, edge_weight_o))

        xc = self.global_pool(xc, batch)
        xo = self.global_pool(xo, batch)
        
        xc_logis = self.context_readout_layer(xc)
        xco_logis = self.random_readout_layer(xc, xo, eval_random=eval_random)
        xo_logis = self.objects_readout_layer(xo, train_type)
        return xc_logis, xo_logis, xco_logis, active_node_index
        


    def context_readout_layer(self, x):
        # raw logits (task='cls') / raw scalar prediction (task='reg')
        x = self.fc1_bn_c(x)
        x = self.fc1_c(x)
        x = F.relu(x)
        x = self.fc2_bn_c(x)
        x = self.fc2_c(x)
        return x

    def objects_readout_layer(self, x, train_type):
        x = self.fc1_bn_o(x)
        x = self.fc1_o(x)
        x = F.relu(x)
        x = self.fc2_bn_o(x)
        x = self.fc2_o(x)
        if train_type == "irm":
            return x, x
        else:
            return x

    def random_readout_layer(self, xc, xo, eval_random):

        num = xc.shape[0]
        l = [i for i in range(num)]
        if eval_random:
            random.shuffle(l)
        random_idx = torch.tensor(l)

        if self.args.cat_or_add == "cat":
            x = torch.cat((xc[random_idx], xo), dim=1)
        else:
            x = xc[random_idx] + xo

        x = self.fc1_bn_co(x)
        x = self.fc1_co(x)
        x = F.relu(x)
        x = self.fc2_bn_co(x)
        x = self.fc2_co(x)
        return x


def num_graphs(data):
    if data.batch is not None:
        return data.num_graphs
    else:
        return data.x.size(0)


def cal_train(model, optimizer, loader, device, args):
    model.train()

    total_loss = 0
    total_loss_c = 0
    total_loss_o = 0
    total_loss_co = 0
    correct_o = 0

    for it, data in enumerate(loader):

        optimizer.zero_grad()
        data = data.to(device)

        c_logs, o_logs, co_logs, active_node_index = model(data, eval_random=args.with_random)

        if args.task == 'reg':
            target = data.y.view(-1).to(torch.float)
            # regression: the context branch is pushed toward the batch mean instead of a uniform distribution
            c_loss = model.criterion(c_logs.view(-1), target.mean().expand_as(c_logs.view(-1)))
            o_loss = model.criterion(o_logs.view(-1), target)
            co_loss = model.criterion(co_logs.view(-1), target)
            correct_o += (o_logs.view(-1) - target).abs().sum().item()  # MAE, not an accuracy count
        else:
            one_hot_target = data.y.view(-1).to(torch.long)
            uniform_target = torch.ones_like(c_logs, dtype=torch.float).to(device) / model.num_classes
            c_loss = F.kl_div(F.log_softmax(c_logs, dim=-1), uniform_target, reduction='batchmean')
            o_loss = F.cross_entropy(o_logs, one_hot_target)
            co_loss = F.cross_entropy(co_logs, one_hot_target)

            pred_o = o_logs.max(1)[1]
            correct_o += pred_o.eq(data.y.view(-1)).sum().item()

        loss = args.c * c_loss + args.o * o_loss + args.co * co_loss

        loss.backward()
        total_loss += loss.item() * num_graphs(data)
        total_loss_c += c_loss.item() * num_graphs(data)
        total_loss_o += o_loss.item() * num_graphs(data)
        total_loss_co += co_loss.item() * num_graphs(data)
        optimizer.step()

    num = len(loader.dataset)
    total_loss = total_loss / num
    total_loss_c = total_loss_c / num
    total_loss_o = total_loss_o / num
    total_loss_co = total_loss_co / num
    correct_o = correct_o / num
    return total_loss, total_loss_c, total_loss_o, total_loss_co, correct_o


@torch.no_grad()
def cal_eval(model, device, loader, args, evaluator=None):
    model.eval()
    eval_random = args.eval_random

    loss_list = []
    y_true = []
    y_pred = []
    y_pred_prob = []

    for data in loader:
        data = data.to(device)

        c_logs, o_logs, co_logs, active_node_index = model(data, eval_random=eval_random)

        if args.task == 'reg':
            target = data.y.view(-1).to(torch.float)
            loss = model.criterion(co_logs.view(-1), target)
            y_true.append(target.detach().cpu())
            y_pred.append(co_logs.view(-1).detach().cpu())
        else:
            pred = co_logs.max(1)[1]
            one_hot_target = data.y.view(-1).to(torch.long)
            loss = F.cross_entropy(co_logs, one_hot_target)

            y_true.append(data.y.to(torch.long).view(-1).detach().cpu())
            y_pred.append(pred.detach().cpu())
            y_pred_prob.append(co_logs[:, 1].detach().cpu())
        loss_list.append(loss.item())

    y_pred = torch.cat(y_pred, dim = 0).numpy()
    y_true = torch.cat(y_true, dim = 0).numpy()

    if args.task == 'reg':
        acc = auc = 0
    else:
        y_pred_prob = torch.cat(y_pred_prob, dim=0).numpy()
        if args.multi_label:
            acc = (y_pred == y_true).sum() / y_true.size
            auc = evaluator.eval({'y_true': y_true, 'y_pred': y_pred_prob})['rocauc']
        else:
            acc = (y_pred == y_true).sum() / y_true.size
            if args.dataset in ['IMDB-MULTI', 'COLLAB', 'spmotif', 'qed', 'hlm', 'rlm', 'mlm', 'MNIST']:
                auc = 0
            else:
                auc = roc_auc_score(y_true, y_pred_prob)

    test_state = {
        'loss': np.average(loss_list),
        'acc': acc,
        'auc': auc
    }

    return test_state


@torch.no_grad()
def predict_fn(model, data):
    """predict_fn of module.zinc_interpretation.zinc_interpretation_score: the prediction of the object (causal) branch."""
    model.eval()
    _, o_logs, _, _ = model(data, eval_random=False)
    return o_logs.view(-1)


@torch.no_grad()
def get_node_importance(model, data):
    """score_fn of module.interpretation.interpretation_auc: the node attention of the object (causal) branch."""
    model.eval()
    x = data.x if data.x is not None else data.feat
    edge_index = data.edge_index

    x = model.bn_feat(x)
    x = F.relu(model.conv_feat(x, edge_index))
    for conv in model.convs:
        x = conv(x, edge_index)

    node_att = F.softmax(model.node_att_mlp(x), dim=-1)
    return node_att[:, 1]