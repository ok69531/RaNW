"""Per-seed training of CIGA, shared by ciga_main.py, ciga_one_run.py and the simulation adapter.

As in `main.py` of https://github.com/LFhase/CIGA, the checkpoint with the best validation accuracy is kept, and after
`--pretrain` epochs the run stops once `--early_stopping` epochs have passed without improvement. The test set is evaluated
once, with the restored checkpoint.
"""

import sys
sys.path.append('..')

import logging
from copy import deepcopy

import torch
from torch.optim import Adam
from torch_geometric.loader import DataLoader

from module.interpretation import has_ground_truth, interpretation_auc

from ciga_model import CIGA, ciga_loss, get_edge_importance, make_train_loader


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = 0
    for batch in loader:
        batch = batch.to(device)
        correct += (model(batch).argmax(-1).view(-1) == batch.y.view(-1)).sum().item()
    return correct / len(loader.dataset)


def train_one_seed(train, val, test, input_dim, output_dim, device, args):
    train_loader = make_train_loader(train, args.batch_size)
    train_eval_loader = DataLoader(train, batch_size=args.batch_size, shuffle=False)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False)

    model = CIGA(input_dim, output_dim, args).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)

    cnt, best_val_acc, best_epoch = 0, 0, -1
    model_params = deepcopy(model.state_dict())

    for epoch in range(args.epoch):
        model.train()
        sums, n_batches = {}, 0
        for graph in train_loader:
            graph = graph.to(device)
            loss, loss_dict, _ = ciga_loss(model, graph)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            n_batches += 1
            for k, v in loss_dict.items():
                sums[k] = sums.get(k, 0.) + v
        val_acc = accuracy(model, val_loader, device)

        # checkpoint selection and early stopping (0-based epoch counter)
        if val_acc <= best_val_acc:
            cnt += epoch >= args.pretrain
        else:
            cnt = (cnt + int(epoch >= args.pretrain)) if best_val_acc == 1.0 else 0
            best_val_acc, best_epoch = val_acc, epoch
            model_params = deepcopy(model.state_dict())

        logging.info('Epoch [{:3d}/{:d}]  loss:{:.4f} (CE:{:.4f}  contrast:{:.4f}  hinge:{:.4f})  Val_ACC:{:.4f}  best:{:.4f} (epoch {})'.format(
            epoch, args.epoch, *[sums[k] / n_batches for k in ('loss', 'cls', 'contrast', 'spu')], val_acc, best_val_acc, best_epoch))
        if epoch >= args.pretrain and cnt >= args.early_stopping:
            logging.info('Early Stopping')
            break

    # score the best-validation checkpoint, not the last epoch
    model.load_state_dict(model_params)
    model.eval()
    train_acc = accuracy(model, train_eval_loader, device)
    val_acc = accuracy(model, val_loader, device)
    test_acc = accuracy(model, test_loader, device)
    interp_auc = interpretation_auc(model, test_loader, device, get_edge_importance, 'edge') if has_ground_truth(args.dataset) else None

    return {
        'train_acc': train_acc,
        'val_acc': val_acc,
        'test_acc': test_acc,
        'interp_auc': interp_auc,
        'best_epoch': best_epoch,
        'params': model_params,
    }
