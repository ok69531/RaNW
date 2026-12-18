# Based on https://github.com/Graph-COM/GSAT

import sys
sys.path.append('../')

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_sparse import transpose

from torch_geometric.utils import sort_edge_index, is_undirected
from torch_geometric.nn import global_add_pool, InstanceNorm

from ogb.graphproppred import Evaluator
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder

try:
    from .gsat_conv_layers import GINConv, GINEConv
except:
    from gsat_conv_layers import GINConv, GINEConv

from sklearn.metrics import roc_auc_score, accuracy_score


class GIN(nn.Module):
    def __init__(self, input_dim, output_dim, args):
        super(GIN, self).__init__()

        self.relu = nn.ReLU()
        self.pool = global_add_pool
        
        self.hidden_dim = args.hidden_dim
        self.dropout_p = args.dropout_p
        self.num_layers = args.num_layers
        self.dataset = args.dataset

        if 'ogb' in args.dataset:
            self.node_encoder = AtomEncoder(emb_dim=self.hidden_dim)
            self.edge_encoder = BondEncoder(emb_dim=self.hidden_dim)
        else: 
            self.node_encoder = nn.Linear(input_dim, self.hidden_dim)
        
        self.convs = nn.ModuleList()
        for layer in range(self.num_layers):
            if 'ogb' in args.dataset:
                self.convs.append(GINEConv(GIN.MLP(self.hidden_dim, self.hidden_dim), edge_dim=self.hidden_dim))
            else:
                self.convs.append(GINConv((GIN.MLP(self.hidden_dim, self.hidden_dim))))
        
        self.fc_out = nn.Linear(self.hidden_dim, output_dim)
    
    @staticmethod
    def MLP(in_channels: int, out_channels: int):
        return nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Linear(out_channels, out_channels),
        )
    
    def forward(self, data, edge_atten = None):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        
        if 'ogb' in self.dataset: 
            edge_attr = self.edge_encoder(data.edge_attr)
        else: edge_attr = None

        node_features = self.node_encoder(x)
        for conv in self.convs:
            node_features = conv(node_features, edge_index, edge_attr, edge_atten=edge_atten)
            node_features = self.relu(node_features)
            node_features = F.dropout(node_features, p = self.dropout_p, training = self.training)
        
        return self.fc_out(self.pool(node_features, batch))
    
    def get_emb(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        
        if 'ogb' in self.dataset: 
            edge_attr = self.edge_encoder(data.edge_attr)
        else: edge_attr = None

        node_features = self.node_encoder(x)
        for conv in self.convs:
            node_features = conv(node_features, edge_index, edge_attr)
            node_features = F.dropout(node_features, p = self.dropout_p, training = self.training)
        
        return node_features
    
    def get_pred_from_emb(self, emb, batch):
        return self.fc_out(self.pool(emb, batch))


class BatchSequential(nn.Sequential):
    def forward(self, inputs, batch):
        for module in self._modules.values():
            if isinstance(module, (InstanceNorm)):
                inputs = module(inputs, batch)
            else:
                inputs = module(inputs)
        return inputs


class MLP(BatchSequential):
    def __init__(self, channels, dropout, bias = True):
        m = []
        for i in range(1, len(channels)):
            m.append(nn.Linear(channels[i-1], channels[i], bias))
            if i < len(channels) - 1:
                m.append(InstanceNorm(channels[i]))
                m.append(nn.ReLU())
                m.append(nn.Dropout(dropout))
        super(MLP, self).__init__(*m)


class ExtractorMLP(nn.Module):
    def __init__(self, shared_config):
        super(ExtractorMLP, self).__init__()
        
        self.hidden_dim = shared_config.hidden_dim
        self.learn_edge_att = shared_config.learn_edge_att
        self.dropout_p = shared_config.extractor_dropout_p
        
        if self.learn_edge_att:
            self.feature_extractor = MLP([self.hidden_dim * 2, self.hidden_dim * 4, self.hidden_dim, 1],
                                         dropout = self.dropout_p)
        else:
            self.feature_extractor = MLP([self.hidden_dim * 1, self.hidden_dim * 2, self.hidden_dim, 1],
                                         dropout = self.dropout_p)
        
    def forward(self, emb, edge_index, batch):
        if self.learn_edge_att:
            col, row = edge_index
            f1, f2 = emb[col], emb[row]
            f12 = torch.cat([f1, f2], dim = -1)
            att_log_logits = self.feature_extractor(f12, batch[col])
        else:
            att_log_logits = self.feature_extractor(emb, batch)
        
        return att_log_logits


def reorder_like(from_edge_index, to_edge_index, values):
    from_edge_index, values = sort_edge_index(from_edge_index, values)
    ranking_score = to_edge_index[0] * (to_edge_index.max()+1) + to_edge_index[1]
    ranking = ranking_score.argsort().argsort()
    if not (from_edge_index[:, ranking] == to_edge_index).all():
        raise ValueError("Edges in from_edge_index and to_edge_index are different, impossible to match both.")
    return values[ranking]


def get_preds(logits, multi_label):
    if multi_label:
        preds = torch.where(F.sigmoid(logits) >= 0.5, 1, 0)
    else:  # binary, multi-class
        _, preds = torch.max(logits, -1)
        logits = logits[:, 1]
    return logits, preds



class GSAT(nn.Module):
    def __init__(self, clf, extractor, optimizer, device, args):
        super().__init__()
        
        self.clf = clf
        self.args = args
        self.extractor = extractor
        self.optimizer = optimizer
        self.multi_label = args.multi_label
        
        if args.multi_label:
            self.criterion = torch.nn.BCEWithLogitsLoss()
        elif args.task == 'cls':
            self.criterion = torch.nn.CrossEntropyLoss()
        elif args.task == 'reg':
            self.criterion = torch.nn.MSELoss()
        self.args = args
        self.device = device
    
    def __loss__(self, att, clf_logits, clf_labels, epoch):
        if self.multi_label:
            is_labeled = clf_labels == clf_labels
            pred_loss = self.criterion(clf_logits.to(torch.float32)[is_labeled], clf_labels.to(torch.float32)[is_labeled])
        elif self.args.task == 'cls':
            pred_loss = self.criterion(clf_logits, clf_labels.to(torch.long).view(-1))
        elif self.args.task == 'reg':
            pred_loss = self.criterion(clf_logits, clf_labels.view(clf_logits.shape))
        
        r = self.args.fix_r if self.args.fix_r else self.get_r(self.args.decay_interval, self.args.decay_r, epoch, self.args.final_r, self.args.init_r)
        info_loss = (att * torch.log(att / r + 1e-6) + (1 - att) * torch.log((1 - att) / (1-r+1e-6) + 1e-6)).mean()
        
        pred_loss = pred_loss * self.args.pred_loss_coef
        info_loss = info_loss * self.args.info_loss_coef
        loss = pred_loss + info_loss
        loss_dict = {
            'loss': loss.item(),
            'pred': pred_loss.item(),
            'info': info_loss.item()
        }
        
        return loss, loss_dict
    
    def forward_pass(self, data, epoch, training):
        emb = self.clf.get_emb(data)
        att_log_logits = self.extractor(emb, data.edge_index, data.batch)
        att = self.sampling(att_log_logits, training)

        if self.args.learn_edge_att:
            if is_undirected(data.edge_index):
                trans_idx, trans_val = transpose(data.edge_index, att, None, None, coalesced = False)
                trans_val_perm = reorder_like(trans_idx, data.edge_index, trans_val)
                edge_att = (att + trans_val_perm) / 2
            else:
                edge_att = att
        else:
            edge_att = self.lift_node_att_to_edge_att(att, data.edge_index)

        clf_logits = self.clf(data, edge_atten = edge_att)
        loss, loss_dict = self.__loss__(att, clf_logits, data.y, epoch)

        return edge_att, loss, loss_dict, clf_logits
    
    def get_r(self, decay_interval, decay_r, current_epoch, init_r=0.9, final_r=0.5):
        r = init_r - current_epoch // decay_interval * decay_r
        if r < final_r:
            r = final_r
        return r
    
    def sampling(self, att_log_logits, training):
        att = self.concrete_sample(att_log_logits, temp=1, training=training)
        return att
    
    @staticmethod
    def lift_node_att_to_edge_att(node_att, edge_index):
        src_lifted_att = node_att[edge_index[0]]
        dst_lifted_att = node_att[edge_index[1]]
        edge_att = src_lifted_att * dst_lifted_att
        return edge_att
    
    @staticmethod
    def concrete_sample(att_log_logit, temp, training):
        if training:
            random_noise = torch.empty_like(att_log_logit).uniform_(1e-10, 1 - 1e-10)
            random_noise = torch.log(random_noise) - torch.log(1.0 - random_noise)
            att_bern = ((att_log_logit + random_noise) / temp).sigmoid()
        else:
            att_bern = (att_log_logit).sigmoid()
        return att_bern


@torch.no_grad()
def eval_one_batch(model, data, epoch):
    model.clf.eval()
    model.extractor.eval()

    att, loss, loss_dict, clf_logits = model.forward_pass(data, epoch, training = False)

    return att.data.cpu().reshape(-1), loss_dict, clf_logits.data.cpu()    


def train_one_batch(model, data, epoch):
    model.extractor.train()
    model.clf.train()

    att, loss, loss_dict, clf_logits = model.forward_pass(data, epoch, training=True)
    model.optimizer.zero_grad()
    loss.backward()
    model.optimizer.step()
    return att.data.cpu().reshape(-1), loss_dict, clf_logits.data.cpu()


def run_one_epoch(model, data_loader, epoch, phase, device, gsat_args, evaluator = None):
    loader_len = len(data_loader)
    
    run_one_batch = train_one_batch if phase == 'train' else eval_one_batch
    
    all_exp_labels, all_att, all_clf_labels, all_clf_logits = ([] for i  in range(4))
    
    for idx, batch in enumerate(data_loader):
        
        att, loss_dict, clf_logits = run_one_batch(model, batch.to(device), epoch)
        
        all_loss_dict = {}
        
        for k, v in loss_dict.items():
            all_loss_dict[k] = all_loss_dict.get(k, 0) + v
        
        all_clf_labels.append(batch.y.data.cpu().view(len(batch.y), -1)) 
        all_clf_logits.append(clf_logits)

        if idx == loader_len - 1:
            all_clf_labels, all_clf_logits = torch.cat(all_clf_labels), torch.cat(all_clf_logits)

            for k, v in all_loss_dict.items():
                all_loss_dict[k] = v / loader_len
            metrics = get_eval_score(all_clf_labels, all_clf_logits, gsat_args, evaluator=evaluator)
            
    return all_loss_dict['loss'], metrics


def get_eval_score(clf_labels, clf_logits, args, evaluator):
    if args.task == 'reg':
        metrics = {'acc': 0, 'auc': 0}
    elif args.multi_label:
        clf_logits, clf_preds = get_preds(clf_logits, args.multi_label)
        if (args.dataset == 'ogbg-moltox21') or (args.dataset == 'ogbg-moltoxcast'):
            metrics = {
                'acc': 0,
                'auc': evaluator.eval({'y_true': clf_labels, 'y_pred': clf_logits})['rocauc']
            }
        else:
            metrics = {
                'acc': accuracy_score(clf_labels.to(torch.long), clf_preds),
                'auc': evaluator.eval({'y_true': clf_labels, 'y_pred': clf_logits})['rocauc']
            }
    elif args.task == 'cls':
        clf_logits, clf_preds = get_preds(clf_logits, args.multi_label)
        if args.dataset in ['IMDB-MULTI', 'COLLAB', 'spmotif', 'qed', 'hlm', 'rlm', 'mlm', 'MNIST']:
            auc = 0
        else:
            auc = roc_auc_score(clf_labels, clf_logits)
        metrics = {
            'acc': accuracy_score(clf_labels, clf_preds),
            'auc': auc
        }

    return metrics


@torch.no_grad()
def get_edge_importance(model, data):
    """score_fn of module.interpretation.interpretation_auc: the edge attention."""
    model.clf.eval()
    model.extractor.eval()
    edge_att, _, _, _ = model.forward_pass(data, epoch=0, training=False)
    return edge_att


@torch.no_grad()
def predict_fn(model, data):
    """predict_fn of module.zinc_interpretation.zinc_interpretation_score: the scalar prediction (task='reg')."""
    model.clf.eval()
    model.extractor.eval()
    _, _, _, clf_logits = model.forward_pass(data, epoch=0, training=False)
    return clf_logits.view(-1)
