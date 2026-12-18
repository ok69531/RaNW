from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, BatchNorm1d, Sequential, ReLU
from torch_geometric.nn import global_mean_pool, global_add_pool, GINConv, GATConv
from icl_gcn_conv import GCNConv
import random
import time
from torch.autograd import Variable
from icl_min_norm_solvers import MinNormSolver
import numpy as np
from sklearn.metrics import roc_auc_score
from itertools import accumulate

    
class BIG(torch.nn.Module):
    def __init__(self , num_features,
                        args,
                        bns_conv,
                        convs):
        super(BIG, self).__init__()
        self.args = args
        
        hidden_in = num_features
        hidden = args.hidden
        self.dropout = nn.Dropout(args.drop_out)

        self.bn_feat = BatchNorm1d(hidden_in)
        self.conv_feat = GCNConv(hidden_in, hidden, gfn=True) # linear transform
        self.bns_conv = bns_conv
        self.convs = convs
        # BN initialization.
        for m in self.modules():
            if isinstance(m, (torch.nn.BatchNorm1d)):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0.0001)

    def forward(self,x,edge_index,use_bns_conv = True):
        x = self.bn_feat(x)
        x = F.relu(self.conv_feat(x, edge_index))
        if use_bns_conv :
            for i, conv in enumerate(self.convs):
                x = self.bns_conv[i](x)
                x = F.relu(conv(x, edge_index))
        else:
            for i, conv in enumerate(self.convs):
                x = conv(x, edge_index)
        self.dropout(x)
        return x


class Att_cov(torch.nn.Module):
    def __init__(self,
                 in_channels,
                 hidden,
                gfn=False,edge_norm=True):
        super(Att_cov, self).__init__()
        GConv = partial(GCNConv, edge_norm=edge_norm, gfn=gfn)
        self.edge_att_mlp = nn.Linear(in_channels*2, 2)
        self.node_att_cov = GConv(in_channels,2)
        
    def forward(self, x,edge_index):
        row, col = edge_index
        edge_rep = torch.cat([x[row], x[col]], dim=-1)
        edge_att = F.softmax(self.edge_att_mlp(edge_rep),dim = -1)
        node_att = F.softmax(self.node_att_cov(x,edge_index),dim = -1)
        
        return edge_att,node_att


class XC(torch.nn.Module):
    def __init__(self, args,att_cov,gfn=False,edge_norm=True):
        super(XC, self).__init__()
        self.args = args
        
        self.without_node_attention = args.without_node_attention
        self.without_edge_attention = args.without_edge_attention
        hidden = args.hidden
        self.global_pool = global_add_pool
        GConv = partial(GCNConv, edge_norm=edge_norm, gfn=gfn)
        self.dropout = nn.Dropout(args.drop_out)
        
        self.att_cov = att_cov
        self.bn = BatchNorm1d(hidden)
        self.conv = GConv(hidden, hidden)
        # BN initialization.
        for m in self.modules():
            if isinstance(m, (torch.nn.BatchNorm1d)):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0.0001)
    
    def forward(self, x,edge_index, batch,eval_random=True):
        edge_att,node_att = self.att_cov(x,edge_index)
        edge_att,node_att = edge_att[:, 0],node_att[:, 0].view(-1, 1)
        xc = node_att * x
        xc = F.elu(self.conv(self.bn(xc), edge_index, edge_att))
        xc = self.dropout(xc)
        xc = self.global_pool(xc, batch)
        return xc,edge_att,node_att


class XO(torch.nn.Module):
    def __init__(self,args,att_cov,gfn=False,edge_norm=True):
        super(XO, self).__init__()
        self.args = args
        
        self.without_node_attention = args.without_node_attention
        self.without_edge_attention = args.without_edge_attention
        hidden = args.hidden
        self.dropout = nn.Dropout(args.drop_out)
        self.global_pool = global_add_pool
        GConv = partial(GCNConv, edge_norm=edge_norm, gfn=gfn)
        
        self.att_cov = att_cov
        self.bn = BatchNorm1d(hidden)
        self.conv = GConv(hidden, hidden)
        # BN initialization.
        for m in self.modules():
            if isinstance(m, (torch.nn.BatchNorm1d)):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0.0001)

    def forward(self,x,edge_index, batch, eval_random=True):
        edge_att,node_att = self.att_cov(x,edge_index)
        edge_att,node_att = edge_att[:, 1],node_att[:, 1].view(-1, 1)
        xo = node_att * x
        xo = F.elu(self.conv(self.bn(xo), edge_index, edge_att))
        xo = self.dropout(xo)
        xo = self.global_pool(xo, batch)
        return xo,edge_att,node_att


class C(torch.nn.Module):
    def __init__(self, num_classes, args):
        super(C, self).__init__()

        self.args = args
        
        hidden = args.hidden
        hidden_out = num_classes
        
        self.fc1_bn_c = BatchNorm1d(hidden)
        self.fc1_c = Linear(hidden, hidden)
        self.fc2_bn_c = BatchNorm1d(hidden)
        self.fc2_c = Linear(hidden, hidden_out)
        # BN initialization.
        for m in self.modules():
            if isinstance(m, (torch.nn.BatchNorm1d)):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0.0001)

    def forward(self,x):
        # raw logits (task='cls') / raw scalar prediction (task='reg')
        x = self.fc1_bn_c(x)
        x = self.fc1_c(x)
        x = F.relu(x)
        x = self.fc2_bn_c(x)
        x = self.fc2_c(x)
        return x


class O(torch.nn.Module):
    def __init__(self, num_classes, args):
        super(O, self).__init__()

        self.args = args
        
        hidden = args.hidden
        hidden_out = num_classes
        self.dorp = torch.nn.Dropout1d(p=0.4)
        
        self.fc1_bn_o = BatchNorm1d(hidden)
        self.fc1_o = Linear(hidden, hidden)
        self.fc2_bn_o = BatchNorm1d(hidden)
        self.fc2_o = Linear(hidden, hidden_out)
        # BN initialization.
        for m in self.modules():
            if isinstance(m, (torch.nn.BatchNorm1d)):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0.0001)

    def forward(self,x):
        x = self.dorp(x)
        x = self.fc1_bn_o(x)
        x = self.fc1_o(x)
        x = F.relu(x)
        x = self.fc2_bn_o(x)
        x = self.fc2_o(x)
        return x


class CO(torch.nn.Module):
    def __init__(self, num_classes, args):
        super(CO, self).__init__()

        hidden = args.hidden
        hidden_out = num_classes
        self.args = args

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

    def forward(self,xc,xo,eval_random):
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
        x = F.elu(x)
        x = self.fc2_bn_co(x)
        x = self.fc2_co(x)
        return x


class CausalGIN(torch.nn.Module):
    def __init__(self, num_features,
                       num_classes, args,
                gfn=False,
                edge_norm=True):
        super(CausalGIN, self).__init__()
        num_conv_layers = args.layers
        hidden = args.hidden
        self.num_classes=num_classes
        self.task = args.task
        self.use_bns_conv = False
        self.dropout = nn.Dropout(args.drop_out)

        if self.task == 'reg':
            self.criterion = torch.nn.MSELoss()
        bns_conv = torch.nn.ModuleList()
        convs = torch.nn.ModuleList()

        for i in range(num_conv_layers):
            convs.append(GINConv(
            Sequential(
                       Linear(hidden, hidden), 
                       BatchNorm1d(hidden), 
                       ReLU(),
                       Linear(hidden, hidden), 
                       ReLU())))
        attcov = Att_cov(hidden,hidden)
        self.Big = BIG(num_features,args,bns_conv,convs)
        self.xc = XC(args,attcov,gfn,edge_norm)
        self.xo = XO(args,attcov,gfn,edge_norm)
        self.c = C(num_classes,args)
        self.o = O(num_classes,args)
        self.co = CO(num_classes,args)

    def forward(self, data, eval_random=True):
        x = data.x if data.x is not None else data.feat
        edge_index, batch = data.edge_index, data.batch
        
        x = self.Big(x,edge_index,False)
        xc_,_,_ = self.xc(x,edge_index,batch,eval_random) # non-causal
        xo_,_,node_weight_o = self.xo(x,edge_index,batch,eval_random) # causal
        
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

        xc_logis = self.c(xc_)
        xo_logis = self.o(xo_)
        xco_logis = self.co(xc_,xo_,eval_random)

        return xc_logis, xo_logis, xco_logis, active_node_index


def num_graphs(data):
    if data.batch is not None:
        return data.num_graphs
    else:
        x = data.x if data.x is not None else data.feat
        return x.size(0)


def get_parameters_grad(model,using_xc = True):
    grads = []
    for param in model.Big.parameters():
        if param.grad is not None:
            grads.append(Variable(param.grad.data.clone(), requires_grad=False))
    return grads



def icl_train(model, optimizer, loader, device, lastc, args):
    model.train()
    total_loss = 0
    total_loss_c = 0
    total_loss_o = 0
    total_loss_co = 0
    correct_o = 0
    eval_random=args.with_random
    criterion = torch.nn.SmoothL1Loss()

    mgda = []
    for it, data in enumerate(loader):
    
        optimizer.zero_grad()
        data = data.to(device)

        x = data.x if data.x is not None else data.feat
        edge_index, batch = data.edge_index, data.batch

        # forward
        big_ = model.Big(x,edge_index,model.use_bns_conv)

        xo_,xo_edge_att,xo_node_att = model.xo(big_,edge_index,batch,eval_random)
        xc_,xc_edge_att,xc_node_att = model.xc(big_,edge_index,batch,eval_random)

        c_logs = model.c(xc_)
        o_logs = model.o(xo_)
        co_logs = model.co(xc_,xo_,eval_random)

        # MGDA

        loss_data = {}
        grads = {}
        start = time.time()
        if args.task == 'reg':
            target = data.y.view(-1).to(torch.float)
            # regression: the context branch is pushed toward the batch mean instead of a uniform distribution
            c_loss = model.criterion(c_logs.view(-1), target.mean().expand_as(c_logs.view(-1)))
        else:
            one_hot_target = data.y.view(-1).to(torch.long)
            uniform_target_1 = torch.ones_like(c_logs, dtype=torch.float).to(device) / model.num_classes
            c_loss = F.kl_div(F.log_softmax(c_logs, dim=-1), uniform_target_1, reduction='batchmean')
        loss_data['c'] = c_loss.data
        c_loss.backward(retain_graph=True)
        grads['c'] = get_parameters_grad(model)
        model.zero_grad()

        if args.task == 'reg':
            o_loss = model.criterion(o_logs.view(-1), target)
        else:
            o_loss = F.cross_entropy(o_logs, one_hot_target)
        loss_data['o'] = o_loss.data
        o_loss.backward(retain_graph=True)
        grads['o'] =  get_parameters_grad(model,False)
        model.zero_grad()

        if args.task == 'reg':
            co_loss = model.criterion(co_logs.view(-1), target)
        else:
            co_loss = F.cross_entropy(co_logs, one_hot_target)

        if args.mgda_with_double_co:
            co_logs_2 = model.co(xc_,xo_,eval_random)
            co_loss_2 = torch.pairwise_distance(co_logs,co_logs_2)
            co_loss + co_loss + co_loss_2
        
        loss_data['co'] = co_loss.data
        co_loss.backward(retain_graph=True)
        grads['co'] =  get_parameters_grad(model,False)
        model.zero_grad()
        loss_name = ['o','c']
        gn = MinNormSolver.gradient_normalizers(grads, loss_data, args.mgda_model)
        for name in loss_name:
            if gn[name] < 1e-3:
                gn[name] = torch.tensor(1e-3)

        for t in loss_data:
            for gr_i in range(len(grads[t])):
                grads[t][gr_i] = grads[t][gr_i] / gn[t].to(grads[t][gr_i].device)
        sol, _ = MinNormSolver.find_min_norm_element_FW([grads[t] for t in loss_name])
        sol = {k:sol[i] for i, k in enumerate(loss_name)}
        loss = sol['c']*c_loss +  sol['o']*o_loss + co_loss      
            
        attion_loss = 1/criterion(xo_edge_att,xc_edge_att) + 1/criterion(xo_node_att,xc_node_att)
        if attion_loss > 5 and args.attion_loss:
            loss = loss + attion_loss
       
        loss.backward()
        mytime = (time.time() - start)*1000
        optimizer.step()
        mgda.append([float(sol['c']) , float(sol['o'])])  

        if args.task == 'reg':
            correct_o += (o_logs.view(-1) - target).abs().sum().item()  # MAE, not an accuracy count
        else:
            pred_o = o_logs.max(1)[1]
            correct_o += pred_o.eq(data.y.view(-1)).sum().item()
        total_loss += loss.item() * num_graphs(data)
        total_loss_c += c_loss.item() * num_graphs(data)
        total_loss_o += o_loss.item() * num_graphs(data)
        total_loss_co += co_loss.item() * num_graphs(data)
        
    mgda = torch.tensor(mgda)
    num = len(loader.dataset)
    total_loss = total_loss / num
    total_loss_c = total_loss_c / num
    total_loss_o = total_loss_o / num
    total_loss_co = total_loss_co / num
    correct_o = correct_o / num
    
    return mytime, lastc, total_loss, total_loss_c, total_loss_o, total_loss_co, correct_o, mgda


@torch.no_grad()
def icl_eval(model, device, loader, args, evaluator = None):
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
def get_node_importance(model, data):
    """score_fn of module.interpretation.interpretation_auc: the node attention of the object (causal) branch."""
    model.eval()
    x = data.x if data.x is not None else data.feat
    edge_index, batch = data.edge_index, data.batch

    big_out = model.Big(x, edge_index, model.use_bns_conv)
    _, _, node_att = model.xo(big_out, edge_index, batch)
    return node_att.view(-1)


@torch.no_grad()
def predict_fn(model, data):
    """predict_fn of module.zinc_interpretation.zinc_interpretation_score: the prediction of the object (causal) branch."""
    model.eval()
    _, o_logs, _, _ = model(data, eval_random=False)
    return o_logs.view(-1)