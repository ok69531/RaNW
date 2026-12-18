import logging
from copy import deepcopy

import numpy as np
import wandb

import torch
from torch.optim import Adam
from torch_geometric.loader import DataLoader

from module.load_dataset import get_dataset, get_split
from module.utils import set_seed
from module.interpretation import has_ground_truth, interpretation_auc

from model.ranw_model import (XGNNNW, run_one_epoch, evaluate, get_edge_importance, make_train_loader,
                      make_reference_loader)
from module.ranw_argument import load_ranw_args


logging.basicConfig(format='', level=logging.INFO)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logging.info(f'Cuda Available: {torch.cuda.is_available()}, {device}')

args = load_ranw_args(use_config=False)


wandb.login(key=open('wandb_key.txt', 'r').readline())

# selection metric: validation interpretation AUC for datasets with a ground-truth rationale, else validation accuracy
tuning_metric = 'avg val interp auc' if has_ground_truth(args.dataset) else 'avg val acc'

sweep_configuration = {
    'method': 'random',
    'name': 'sweep',
    'metric': {'goal': 'maximize', 'name': tuning_metric},
    'parameters': {
        'readout': {'values': [args.readout]},
        'epochs': {'values': [100]},
        'lr': {'values': [0.005, 0.001, 0.0005]},
        'hidden_dim': {'values': [64, 128]},
        'tau': {'values': [0.5, 1.0]},
        'extractor_dropout_p': {'values': [0.3, 0.5]},
        'prior_weight': {'values': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]},
        'prior_loss_coef': {'values': [1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001]},
        # Nadaraya-Watson head
        'num_reference_graphs': {'values': ['16', '32', '64', 'all']},
        'kernel_tau': {'values': [0.1, 0.5, 1.0, 2.0]},
        'nw_smoothing': {'values': [0.01, 0.1, 1.0]},
        'kernel_output_dim': {'values': [1, 2, 4, 8, 16, 32]},
        'kernel_dropout_p': {'values': [0.0, 0.3]},
        'bias': {'values': [args.bias]}
    }
}

args.num_runs = 3

sweep_id = wandb.sweep(sweep_configuration, project=f'ranw-{args.dataset}')


def main():
    wandb.init()

    args.readout = wandb.config.readout
    args.epochs = wandb.config.epochs
    args.lr = wandb.config.lr
    args.hidden_dim = wandb.config.hidden_dim
    args.tau = wandb.config.tau
    args.extractor_dropout_p = wandb.config.extractor_dropout_p
    args.prior_weight = wandb.config.prior_weight
    args.prior_loss_coef = wandb.config.prior_loss_coef
    args.num_reference_graphs = wandb.config.num_reference_graphs
    args.kernel_tau = wandb.config.kernel_tau
    args.nw_smoothing = wandb.config.nw_smoothing
    args.kernel_hidden_dim = args.hidden_dim
    args.kernel_output_dim = wandb.config.kernel_output_dim
    args.kernel_dropout_p = wandb.config.kernel_dropout_p
    args.bias = wandb.config.bias

    dataset, multi_label = get_dataset(args.data_root, args)
    args.multi_label = multi_label

    try:
        input_dim = dataset.num_features
    except AttributeError:
        input_dim = args.max_degree

    if args.dataset == 'spmotif':
        output_dim = args.num_classes
    elif args.multi_label:
        output_dim = dataset.y.shape[-1]
    elif args.task == 'reg':
        output_dim = 1
    else:
        output_dim = dataset.num_classes

    logging.info(f'Dataset: {args.dataset}')
    logging.info('')

    if args.dataset != 'spmotif':
        avg_nodes = 0.0
        avg_edge_index = 0.0
        for i in range(len(dataset)):
            avg_nodes += dataset[i].x.shape[0]
            avg_edge_index += dataset[i].edge_index.shape[1]

        avg_nodes /= len(dataset)
        avg_edge_index /= len(dataset)
        logging.info('graphs {}, avg_nodes {:.4f}, avg_edge_index {:.4f}'.format(
            len(dataset), avg_nodes, avg_edge_index / 2))

    val_losses, val_accs, val_aucs = [], [], []
    test_losses, test_accs, test_aucs = [], [], []
    val_interp_aucs, interp_aucs = [], []

    for seed in range(args.num_runs):
        logging.info(f'======================= Run: {seed} =================')
        set_seed(seed)

        train, val, test = get_split(dataset, args, seed)

        train_loader = make_train_loader(train, args.batch_size)
        val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False)

        model = XGNNNW(input_dim, output_dim, args).to(device)
        optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        # validation / test references: labeled graphs of the training split only
        reference_loader = make_reference_loader(train, args, seed)

        best_val_loss, best_val_acc, best_val_auc = 100, 0, 0
        model_params = None

        for epoch in range(1, args.epochs + 1):
            train_loss, _ = run_one_epoch(model, optimizer, train_loader, 'train', device, args)
            # the references are embedded by the updated parameters; the test set is not used for the selection
            val_loss, val_eval_dict = evaluate(model, optimizer, val_loader, reference_loader, 'valid', device, args)
            val_acc, val_auc = val_eval_dict['acc'], val_eval_dict['auc']

            if 'ogb' in args.dataset:
                is_best = (val_auc > best_val_auc) or ((val_loss < best_val_loss) and (val_auc == best_val_auc))
            else:
                is_best = (val_acc > best_val_acc) or ((val_loss < best_val_loss) and (val_acc == best_val_acc))

            if is_best:
                best_val_loss = val_loss
                best_val_auc = val_auc
                best_val_acc = val_acc

                model_params = deepcopy(model.state_dict())

            if epoch % 10 == 0:
                logging.info('=== epoch: {}'.format(epoch))
                logging.info('Train loss: {:.5f} | Validation loss: {:.5f}, Acc: {:.5f}'.format(
                    train_loss, val_loss, val_acc))

        # test evaluation with the best (validation-selected) checkpoint
        model.load_state_dict(model_params)
        final_test_loss, test_eval_dict = evaluate(model, optimizer, test_loader, reference_loader, 'test', device, args)
        final_test_acc, final_test_auc = test_eval_dict['acc'], test_eval_dict['auc']

        val_interp_auc = interp_auc = None
        if has_ground_truth(args.dataset):
            val_interp_auc = interpretation_auc(model, val_loader, device, get_edge_importance, 'edge')
            interp_auc = interpretation_auc(model, test_loader, device, get_edge_importance, 'edge')

        val_losses.append(best_val_loss)
        val_accs.append(best_val_acc)
        val_aucs.append(best_val_auc)
        val_interp_aucs.append(val_interp_auc)
        test_losses.append(final_test_loss)
        test_accs.append(final_test_acc)
        test_aucs.append(final_test_auc)
        interp_aucs.append(interp_auc)

    mean_val_acc = np.mean(val_accs)
    mean_val_auc = np.mean(val_aucs)
    mean_test_acc = np.mean(test_accs)
    mean_test_auc = np.mean(test_aucs)

    log_dict = {
        'avg val acc': mean_val_acc,
        'avg val auc': mean_val_auc,
        'avg test acc': mean_test_acc,
        'avg test auc': mean_test_auc,
    }

    valid_val_interp_aucs = [x for x in val_interp_aucs if x is not None]
    if valid_val_interp_aucs:
        log_dict['avg val interp auc'] = np.mean(valid_val_interp_aucs)

    valid_interp_aucs = [x for x in interp_aucs if x is not None]
    if valid_interp_aucs:
        log_dict['avg test interp auc'] = np.mean(valid_interp_aucs)

    logging.info('')
    logging.info('Test AUC: {:.2f} ({:.2f})'.format(np.mean(test_aucs) * 100, np.std(test_aucs) * 100))
    logging.info('Test Accuracy: {:.2f} ({:.2f})'.format(np.mean(test_accs) * 100, np.std(test_accs) * 100))
    if valid_val_interp_aucs:
        logging.info('Validation Interpretation AUC (edge): {:.2f} ({:.2f})'.format(
            np.mean(valid_val_interp_aucs) * 100, np.std(valid_val_interp_aucs) * 100))
    if valid_interp_aucs:
        logging.info('Interpretation AUC (edge): {:.2f} ({:.2f})'.format(
            np.mean(valid_interp_aucs) * 100, np.std(valid_interp_aucs) * 100))

    wandb.log(log_dict)


wandb.agent(sweep_id=sweep_id, function=main, count=150)
