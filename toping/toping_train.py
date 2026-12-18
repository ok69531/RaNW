"""Per-seed training loop of TopInG, shared by toping_main.py and toping_one_run.py.

Optional `args.warmup` epochs train the classifier without a mask; then the attention sampling, the Gaussian-mixture prior on
the edge scores and the persistent-homology readout are trained jointly.
"""

import sys
sys.path.append('..')

import logging
from copy import deepcopy

import torch
from sklearn.metrics import roc_auc_score

from model_utils import get_optimizer
from toping_model import build_baseline, get_edge_importance, get_node_importance, predict_fn, to_complex_batch
from module.interpretation import has_ground_truth, interpretation_auc
from module.zinc_interpretation import is_zinc_dataset, zinc_interpretation_score


def _run_epoch(baseline, optimizer, loader, is_train, warmup, device, output_dim, task):
    baseline.clf.train(is_train)
    if hasattr(baseline, 'extractor'):
        baseline.extractor.train(is_train)
    baseline.readout.train(is_train)
    baseline.gaus.train(is_train)

    total_loss, n_graphs = 0.0, 0
    all_logits, all_labels = [], []

    for data in loader:
        data = data.to(device)

        if data.dimension < 2:
            # LRIBern.forward_pass needs a 2-cell, so a batch in which no graph has a ring is skipped
            continue

        num_samples = data.cochains[0].x.size(0)
        for dim in range(1, data.dimension + 1):
            num_samples = min(num_samples, data.cochains[dim].num_cells)
        if num_samples <= 1:
            # a batch with a single cell can break BatchNorm inside the backbone
            continue

        if is_train:
            loss, loss_dict, org_logits, masked_logits, _, _, _ = baseline.forward_pass(
                data, epoch=0, warmup=warmup, do_sampling=True)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                loss, loss_dict, org_logits, masked_logits, _, _, _ = baseline.forward_pass(
                    data, epoch=0, warmup=warmup, do_sampling=False)

        bs = data.y.size(0)
        total_loss += loss_dict['loss'] * bs
        n_graphs += bs

        logits = org_logits if warmup else masked_logits
        all_logits.append(logits.detach().cpu())
        all_labels.append(data.y.detach().cpu())

    avg_loss = total_loss / max(n_graphs, 1)
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)

    if task == 'reg':
        # regression: avg_loss is the metric, accuracy and AUC are not defined
        acc = auc = 0.0
    elif output_dim > 1:
        preds = logits.argmax(dim=-1)
        acc = (preds == labels.view(-1).long()).float().mean().item()
        auc = 0.0  # not computed for multi-class datasets
    else:
        preds = (logits.sigmoid() > 0.5).long().view(-1)
        acc = (preds == labels.view(-1).long()).float().mean().item()
        try:
            auc = roc_auc_score(labels.view(-1).cpu().numpy(), logits.sigmoid().view(-1).cpu().numpy())
        except ValueError:
            auc = 0.0  # only one class present in this batch/epoch

    return avg_loss, acc, auc


def train_one_seed(train_loader, val_loader, test_loader, x_dim, edge_attr_dim, output_dim, device, args,
                   test_graphs=None, feature_map=None):
    baseline, clf, extractor = build_baseline(x_dim, edge_attr_dim, output_dim, args, device)

    optimizer_config = {
        'wp_lr': args.wp_lr, 'wp_wd': args.wp_wd,
        'attn_lr': args.attn_lr, 'attn_wd': args.attn_wd,
        'emb_lr': args.emb_lr, 'emb_wd': args.emb_wd,
    }
    method_config = {'pred_lr': args.pred_lr, 'pred_wd': args.pred_wd}

    if args.warmup > 0:
        warmup_optimizer = get_optimizer(clf, extractor, optimizer_config, method_config,
                                         warmup=True, slayer=baseline.readout)
        for epoch in range(args.warmup):
            train_loss, train_acc, train_auc = _run_epoch(
                baseline, warmup_optimizer, train_loader, True, True, device, output_dim, args.task)
            if epoch % 10 == 0:
                logging.info('=== warmup epoch: {}'.format(epoch))
                logging.info('Train loss: {:.5f}, Acc: {:.5f}'.format(train_loss, train_acc))

    optimizer = get_optimizer(clf, extractor, optimizer_config, method_config,
                              warmup=False, slayer=baseline.readout, gaus=baseline.gaus)

    best_val_loss, best_val_acc, best_val_auc = 100, 0, 0
    final_test_loss, final_test_acc, final_test_auc = 100, 0, 0
    model_params = deepcopy(baseline.state_dict())

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_auc = _run_epoch(
            baseline, optimizer, train_loader, True, False, device, output_dim, args.task)
        val_loss, val_acc, val_auc = _run_epoch(
            baseline, None, val_loader, False, False, device, output_dim, args.task)
        test_loss, test_acc, test_auc = _run_epoch(
            baseline, None, test_loader, False, False, device, output_dim, args.task)

        if args.task == 'reg':
            # val_acc/auc are always 0 for regression (see _run_epoch), so
            # checkpoint selection is purely val_loss-based.
            is_best = val_loss < best_val_loss
        elif 'ogb' in args.dataset:
            is_best = (val_auc > best_val_auc) or ((val_loss < best_val_loss) and (val_auc == best_val_auc))
        else:
            is_best = (val_acc > best_val_acc) or ((val_loss < best_val_loss) and (val_acc == best_val_acc))

        if is_best:
            best_val_loss, best_val_auc, best_val_acc = val_loss, val_auc, val_acc
            final_test_loss, final_test_acc, final_test_auc = test_loss, test_acc, test_auc
            model_params = deepcopy(baseline.state_dict())

        logging.info('=== epoch: {}'.format(epoch))
        logging.info('Train loss: {:.5f} | Validation loss: {:.5f}, Acc: {:.5f}, Auc: {:.5f} | '
                     'Test loss: {:.5f}, Acc: {:.5f}, Auc: {:.5f}'.format(
                         train_loss, val_loss, val_acc, val_auc, test_loss, test_acc, test_auc))

    interp_auc = None
    if has_ground_truth(args.dataset):
        baseline.load_state_dict(model_params)  # score the best (is_best) checkpoint, not the last epoch
        interp_auc = interpretation_auc(baseline, test_loader, device, get_edge_importance, 'edge')
        logging.info('Interpretation AUC (edge): {}'.format(
            'n/a' if interp_auc is None else '{:.5f}'.format(interp_auc)))

    zinc_interp_mean = zinc_interp_std = None
    if is_zinc_dataset(args.dataset) and test_graphs is not None:
        baseline.load_state_dict(model_params)
        zinc_interp_mean, zinc_interp_std = zinc_interpretation_score(
            baseline, test_graphs, get_node_importance, 'node', predict_fn, feature_map, device,
            to_batch=to_complex_batch(args))
        logging.info('Interpretability (fragment |pred - true|): {}'.format(
            'n/a' if zinc_interp_mean is None else '{:.5f} ({:.5f})'.format(zinc_interp_mean, zinc_interp_std)))

    return {
        'val_loss': best_val_loss, 'val_acc': best_val_acc, 'val_auc': best_val_auc,
        'test_loss': final_test_loss, 'test_acc': final_test_acc, 'test_auc': final_test_auc,
        'interp_auc': interp_auc,
        'zinc_interp_mean': zinc_interp_mean,
        'zinc_interp_std': zinc_interp_std,
        'params': model_params,
    }
