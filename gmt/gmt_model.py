"""GMT baseline: GSAT-style edge attention on the GIN encoder of GMT (gmt_models.GIN)."""

import torch
import torch.nn as nn

from torch_sparse import transpose
from torch_geometric.utils import is_undirected

from sklearn.metrics import roc_auc_score, accuracy_score

from gmt.gmt_utils import Criterion, MLP, get_preds, reorder_like


def build_model_config(input_dim, args):
    return {
        'n_layers': args.num_layers,
        'hidden_size': args.hidden_dim,
        'dropout_p': args.dropout_p,
        'use_edge_attr': args.use_edge_attr,
        'atom_encoder': 'ogb' in args.dataset,
        'x_dim': input_dim,
        'edge_attr_dim': 0,
    }


class ExtractorMLP(nn.Module):
    def __init__(self, hidden_size, args):
        super(ExtractorMLP, self).__init__()
        self.learn_edge_att = args.learn_edge_att
        dropout_p = args.extractor_dropout_p

        if self.learn_edge_att:
            self.feature_extractor = MLP([hidden_size * 2, hidden_size * 4, hidden_size, 1], dropout=dropout_p)
        else:
            self.feature_extractor = MLP([hidden_size, hidden_size * 2, hidden_size, 1], dropout=dropout_p)

    def forward(self, emb, edge_index, batch):
        if self.learn_edge_att:
            col, row = edge_index
            f12 = torch.cat([emb[col], emb[row]], dim=-1)
            att_log_logits = self.feature_extractor(f12, batch[col])
        else:
            att_log_logits = self.feature_extractor(emb, batch)
        return att_log_logits


class GMT(nn.Module):
    def __init__(self, clf, extractor, optimizer, device, num_class, multi_label, args):
        super(GMT, self).__init__()
        self.clf = clf
        self.extractor = extractor
        self.optimizer = optimizer
        self.device = device

        self.task = args.task
        self.num_class = num_class
        self.multi_label = multi_label
        self.dataset_name = args.dataset

        self.learn_edge_att = args.learn_edge_att
        self.pred_loss_coef = args.pred_loss_coef
        self.info_loss_coef = args.info_loss_coef
        self.fix_r = args.fix_r
        self.decay_interval = args.decay_interval
        self.decay_r = args.decay_r
        self.final_r = args.final_r
        self.init_r = args.init_r

        self.criterion = Criterion(num_class, multi_label, args.task)

    def __loss__(self, att, clf_logits, clf_labels, epoch):
        if (self.task == 'reg') or (self.num_class <= 2):
            clf_labels = clf_labels.view(clf_logits.shape)
        pred_loss = self.criterion(clf_logits, clf_labels)

        r = self.final_r if self.fix_r else self.get_r(self.decay_interval, self.decay_r, epoch, final_r=self.final_r, init_r=self.init_r)
        info_loss = (att * torch.log(att / r + 1e-6) + (1 - att) * torch.log((1 - att) / (1 - r + 1e-6) + 1e-6)).mean()

        pred_loss = pred_loss * self.pred_loss_coef
        info_loss = info_loss * self.info_loss_coef
        loss = pred_loss + info_loss
        loss_dict = {'loss': loss.item(), 'pred': pred_loss.item(), 'info': info_loss.item()}
        return loss, loss_dict

    def attend(self, data, att_log_logits, epoch, training):
        att = self.concrete_sample(att_log_logits, temp=1, training=training)
        if self.learn_edge_att:
            if is_undirected(data.edge_index):
                trans_idx, trans_val = transpose(data.edge_index, att, None, None, coalesced=False)
                trans_val_perm = reorder_like(trans_idx, data.edge_index, trans_val)
                edge_att = (att + trans_val_perm) / 2
            else:
                edge_att = att
        else:
            edge_att = self.lift_node_att_to_edge_att(att, data.edge_index)
        return edge_att

    def forward_pass(self, data, epoch, training):
        emb = self.clf.get_emb(data.x, data.edge_index, batch=data.batch, edge_attr=data.edge_attr)
        att_log_logits = self.extractor(emb, data.edge_index, data.batch)
        edge_att = self.attend(data, att_log_logits, epoch, training)
        clf_logits = self.clf(data.x, data.edge_index, data.batch, edge_attr=data.edge_attr, edge_atten=edge_att)
        loss, loss_dict = self.__loss__(att_log_logits.sigmoid(), clf_logits, data.y, epoch)
        return edge_att.detach(), loss, loss_dict, clf_logits

    @staticmethod
    def get_r(decay_interval, decay_r, current_epoch, init_r=0.9, final_r=0.5):
        r = init_r - current_epoch // decay_interval * decay_r
        if r < final_r:
            r = final_r
        return r

    @staticmethod
    def lift_node_att_to_edge_att(node_att, edge_index):
        src_lifted_att = node_att[edge_index[0]]
        dst_lifted_att = node_att[edge_index[1]]
        return src_lifted_att * dst_lifted_att

    @staticmethod
    def concrete_sample(att_log_logit, temp, training):
        if training:
            random_noise = torch.empty_like(att_log_logit).uniform_(1e-10, 1 - 1e-10)
            random_noise = torch.log(random_noise) - torch.log(1.0 - random_noise)
            att_bern = ((att_log_logit + random_noise) / temp).sigmoid()
        else:
            att_bern = att_log_logit.sigmoid()
        return att_bern


@torch.no_grad()
def eval_one_batch(model, data, epoch):
    model.eval()
    att, loss, loss_dict, clf_logits = model.forward_pass(data, epoch, training=False)
    return att.cpu().reshape(-1), loss_dict, clf_logits.data.cpu()


def train_one_batch(model, data, epoch):
    model.train()
    att, loss, loss_dict, clf_logits = model.forward_pass(data, epoch, training=True)
    model.optimizer.zero_grad()
    loss.backward()
    model.optimizer.step()
    return att.cpu().reshape(-1), loss_dict, clf_logits.data.cpu()


def get_eval_score(clf_labels, clf_logits, args, evaluator=None):
    if args.task == 'reg':
        return {'acc': 0, 'auc': 0}

    clf_preds = get_preds(clf_logits, args.multi_label)
    if args.multi_label:
        metrics = {
            'acc': accuracy_score(clf_labels.to(torch.long), clf_preds),
            'auc': evaluator.eval({'y_true': clf_labels, 'y_pred': clf_logits})['rocauc'],
        }
    else:
        if args.dataset in ['IMDB-MULTI', 'COLLAB', 'spmotif', 'qed', 'hlm', 'rlm', 'mlm', 'MNIST']:
            auc = 0
        else:
            auc = roc_auc_score(clf_labels, clf_logits)
        metrics = {'acc': accuracy_score(clf_labels, clf_preds), 'auc': auc}

    return metrics


def run_one_epoch(model, data_loader, epoch, phase, device, args, evaluator=None):
    loader_len = len(data_loader)
    run_one_batch = train_one_batch if phase == 'train' else eval_one_batch

    all_clf_labels, all_clf_logits = [], []
    all_loss_dict = {}

    for idx, data in enumerate(data_loader):
        data = data.to(device)
        att, loss_dict, clf_logits = run_one_batch(model, data, epoch)

        for k, v in loss_dict.items():
            all_loss_dict[k] = all_loss_dict.get(k, 0) + v

        all_clf_labels.append(data.y.data.cpu().view(len(data.y), -1))
        all_clf_logits.append(clf_logits)

        if idx == loader_len - 1:
            all_clf_labels = torch.cat(all_clf_labels)
            all_clf_logits = torch.cat(all_clf_logits)

            for k, v in all_loss_dict.items():
                all_loss_dict[k] = v / loader_len
            metrics = get_eval_score(all_clf_labels, all_clf_logits, args, evaluator=evaluator)

    return all_loss_dict['loss'], metrics


@torch.no_grad()
def get_edge_importance(model, data):
    """score_fn of module.interpretation.interpretation_auc: the edge attention."""
    model.eval()
    edge_att, _, _, _ = model.forward_pass(data, epoch=0, training=False)
    return edge_att


@torch.no_grad()
def predict_fn(model, data):
    """predict_fn of module.zinc_interpretation.zinc_interpretation_score: the scalar prediction (task='reg')."""
    model.eval()
    _, _, _, clf_logits = model.forward_pass(data, epoch=0, training=False)
    return clf_logits.view(-1)
