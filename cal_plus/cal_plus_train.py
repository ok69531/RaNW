"""Training and evaluation loop of CAL+, ported from https://github.com/shuyao-wang/CAL-plus (SYN/train_causal_pro.py).

CAL+ adds to the loss of CAL:
  * `--prototype`: a class-prototype contrastive loss on the object embedding xo;
  * `--memory`: a cross-batch memory bank from which the context embedding xc is sampled.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score


def num_graphs(data):
    return data.num_graphs if data.batch is not None else data.x.size(0)


def init_memory_bank(args, device):
    return 0.5 * torch.ones(args.batch_size * args.me_batch_n, args.hidden, device=device)


def _class_split(y, xo, num_classes):
    """Object embeddings grouped by class; classes absent from the batch are skipped."""
    class_xo = {}
    j = 0
    for c in range(num_classes):
        idx = (y.view(-1) == c).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        class_xo[j] = xo[idx]
        j += 1
    return class_xo


def _softmax_with_temperature(x, t=1.0, dim=-1):
    ex = torch.exp(x / t)
    return ex / ex.sum(dim=dim, keepdim=True)


def prototype_loss(prototype, class_xo, args, device):
    """Returns (args.beta * contrastive_loss, updated prototype list)."""
    criterion = nn.CrossEntropyLoss().to(device)
    cos = nn.CosineSimilarity(dim=1, eps=1e-6)

    if prototype is None:
        prototype = [class_xo[k].to(torch.float32).mean(dim=0, keepdim=True).detach() for k in class_xo]
    else:
        for i in range(len(class_xo)):
            cosine = cos(prototype[i], class_xo[i])
            weights = _softmax_with_temperature(cosine, t=5).reshape(1, -1)
            prototype[i] = torch.mm(weights, class_xo[i]).detach()

    prototype_cat = torch.cat(prototype, dim=0)
    distance = None
    for i in range(len(class_xo)):
        # prototype_cat with row i rotated to the front: [proto_i, proto_others...]
        rotated = torch.cat((prototype_cat[i:i + 1], prototype_cat[:i], prototype_cat[i + 1:]), dim=0)
        sim = torch.einsum('nc,kc->nk', [
            F.normalize(class_xo[i], dim=1),
            F.normalize(rotated, dim=1),
        ])
        d = F.softmax(sim, dim=1)
        distance = d if distance is None else torch.cat((distance, d), dim=0)

    labels = torch.zeros(distance.shape[0], dtype=torch.long, device=device)
    if len(class_xo) == 1:
        # only one class present this batch: nothing to contrast against.
        loss = distance.mean(dim=0)[0]
    else:
        loss = criterion(distance, labels)
    return args.beta * loss, prototype


def cal_plus_train(model, optimizer, loader, device, args, memory_bank, prototype):
    """One training epoch. `memory_bank` and `prototype` carry state across epochs; `prototype` starts as None.
    Returns (avg_loss, avg_c_loss, avg_o_loss, avg_co_loss, avg_p_loss, prototype)."""
    model.train()
    total_loss = total_loss_c = total_loss_o = total_loss_co = total_loss_p = 0.0

    for data in loader:
        data = data.to(device)
        if data.x.shape[0] == 1:
            continue

        optimizer.zero_grad()

        if args.memory:
            with torch.no_grad():
                for step, data_ in enumerate(loader):
                    if step >= args.me_batch_n:
                        break
                    data_ = data_.to(device)
                    if data_.x.shape[0] == 1:
                        continue
                    n = data_.y.view(-1).shape[0]
                    memory_bank[step * args.batch_size:step * args.batch_size + n] = model.forward_xc(data_)
            pool_size = args.batch_size * args.me_batch_n
            random_idx = torch.randperm(pool_size, device=device)[:data.y.view(-1).shape[0]]
            xc = memory_bank[random_idx]
        else:
            xc = model.forward_xc(data)

        xo = model.forward_xo(data)

        # the prototype loss needs class labels, so it is skipped for regression
        if args.prototype and args.task != 'reg':
            class_xo = _class_split(data.y, xo, args.num_classes)
            p_loss, prototype = prototype_loss(prototype, class_xo, args, device)
            p_loss.backward(retain_graph=True)
        else:
            p_loss = torch.tensor(0.0)

        c_logs, o_logs, co_logs = model(xo, xc)
        # row i * len(xc) + j pairs xo_i with xc_j, so its target is the label of xo_i

        if args.task == 'reg':
            target = data.y.view(-1).to(torch.float)
            target_rep = target.repeat_interleave(xc.shape[0], dim=0)
            # regression: the context branch is pushed toward the batch mean instead of a uniform distribution
            c_loss = model.criterion(c_logs.view(-1), target.mean().expand_as(c_logs.view(-1)))
            o_loss = model.criterion(o_logs.view(-1), target)
            co_loss = model.criterion(co_logs.view(-1), target_rep)
        else:
            one_hot_target = data.y.view(-1).to(torch.long)
            target_rep = data.y.to(torch.long).view(-1).repeat_interleave(xc.shape[0], dim=0)
            uniform_target = torch.ones_like(c_logs, dtype=torch.float, device=device) / model.num_classes
            c_loss = F.kl_div(F.log_softmax(c_logs, dim=-1), uniform_target, reduction='batchmean')
            o_loss = F.cross_entropy(o_logs, one_hot_target)
            co_loss = F.cross_entropy(co_logs, target_rep)

        loss = args.c * c_loss + args.o * o_loss + args.co * co_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * num_graphs(data)
        total_loss_c += c_loss.item() * num_graphs(data)
        total_loss_o += o_loss.item() * num_graphs(data)
        total_loss_co += co_loss.item() * num_graphs(data)
        total_loss_p += float(p_loss) * num_graphs(data)

    n = len(loader.dataset)
    return (total_loss / n, total_loss_c / n, total_loss_o / n, total_loss_co / n, total_loss_p / n, prototype)


@torch.no_grad()
def cal_plus_eval(model, device, loader, args, evaluator=None):
    model.eval()

    loss_list = []
    y_true, y_pred, y_pred_prob = [], [], []

    for data in loader:
        data = data.to(device)
        o_logs = model.eval_forward(data)

        if args.task == 'reg':
            target = data.y.view(-1).to(torch.float)
            loss = model.criterion(o_logs.view(-1), target)
            y_true.append(target.detach().cpu())
            y_pred.append(o_logs.view(-1).detach().cpu())
        else:
            pred = o_logs.max(1)[1]
            one_hot_target = data.y.view(-1).to(torch.long)
            loss = F.cross_entropy(o_logs, one_hot_target)

            y_true.append(data.y.to(torch.long).view(-1).detach().cpu())
            y_pred.append(pred.detach().cpu())
            y_pred_prob.append(o_logs[:, 1].detach().cpu())
        loss_list.append(loss.item())

    y_pred = torch.cat(y_pred, dim=0).numpy()
    y_true = torch.cat(y_true, dim=0).numpy()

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

    return {'loss': np.average(loss_list), 'acc': acc, 'auc': auc}
