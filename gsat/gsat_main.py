import sys
sys.path.append('..')

import logging
from copy import deepcopy

import numpy as np

import torch
from torch.optim import Adam
from torch_geometric.loader import DataLoader

from module.load_dataset import get_dataset, get_split
from module.utils import set_seed, save_model
from module.interpretation import has_ground_truth, interpretation_auc
from module.zinc_interpretation import is_zinc_dataset, load_feature_map, zinc_interpretation_score

from gsat_model import GIN, ExtractorMLP, GSAT, run_one_epoch, get_edge_importance, predict_fn
from gsat_argument import load_gsat_args

from ogb.graphproppred import Evaluator


logging.basicConfig(format='', level=logging.INFO)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logging.info(f'Cuda Available: {torch.cuda.is_available()}, {device}')


args = load_gsat_args()


def main():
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

    logging.info(f'GNN Type: {args.gnn_type}')
    logging.info(f'Dataset: {args.dataset}')
    logging.info(f'Arguments: {args}')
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
    interp_aucs = []
    zinc_interp_means, zinc_interp_stds = [], []
    params_list = []
    optim_params_list = []

    if is_zinc_dataset(args.dataset):
        feature_map = load_feature_map(dataset)

    for seed in range(args.num_runs):
        logging.info(f'======================= Run: {seed} =================')
        set_seed(seed)

        train, val, test = get_split(dataset, args, seed)

        train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False)

        gnn = GIN(input_dim, output_dim, args).to(device)
        extractor = ExtractorMLP(args).to(device)
        optimizer = Adam(list(gnn.parameters()) + list(extractor.parameters()), lr=args.lr, weight_decay=args.weight_decay)
        model = GSAT(gnn, extractor, optimizer, device, args)

        evaluator = Evaluator(args.dataset) if args.multi_label else None

        best_val_loss, best_val_acc, best_val_auc = 100, 0, 0
        final_test_loss, final_test_acc, final_test_auc = 100, 0, 0

        for epoch in range(1, args.epochs + 1):
            train_loss, _ = run_one_epoch(model, train_loader, epoch, 'train', device, args, evaluator)
            val_loss, val_eval_dict = run_one_epoch(model, val_loader, epoch, 'valid', device, args, evaluator)
            val_acc, val_auc = val_eval_dict['acc'], val_eval_dict['auc']
            test_loss, test_eval_dict = run_one_epoch(model, test_loader, epoch, 'test', device, args, evaluator)
            test_acc, test_auc = test_eval_dict['acc'], test_eval_dict['auc']

            if args.task == 'reg':
                # val_acc/auc are always 0 for regression (see get_eval_score), so
                # checkpoint selection is purely val_loss-based.
                is_best = val_loss < best_val_loss
            elif 'ogb' in args.dataset:
                is_best = (val_auc > best_val_auc) or ((val_loss < best_val_loss) and (val_auc == best_val_auc))
            else:
                is_best = (val_acc > best_val_acc) or ((val_loss < best_val_loss) and (val_acc == best_val_acc))

            if is_best:
                best_val_loss = val_loss
                best_val_auc = val_auc
                best_val_acc = val_acc
                final_test_loss = test_loss
                final_test_acc = test_acc
                final_test_auc = test_auc

                model_params = deepcopy(model.state_dict())
                optim_params = deepcopy(optimizer.state_dict())

            logging.info('=== epoch: {}'.format(epoch))
            logging.info('Train loss: {:.5f} | Validation loss: {:.5f}, Acc: {:.5f}, Auc: {:.5f} | '
                         'Test loss: {:.5f}, Acc: {:.5f}, Auc: {:.5f} '.format(
                             train_loss, val_loss, val_acc, val_auc, test_loss, test_acc, test_auc))

        interp_auc = None
        if has_ground_truth(args.dataset):
            model.load_state_dict(model_params)  # score the best (is_best) checkpoint, not the last epoch
            interp_auc = interpretation_auc(model, test_loader, device, get_edge_importance, 'edge')
            logging.info('Interpretation AUC (edge): {}'.format(
                'n/a' if interp_auc is None else '{:.5f}'.format(interp_auc)))

        zinc_interp_mean = zinc_interp_std = None
        if is_zinc_dataset(args.dataset):
            model.load_state_dict(model_params)
            zinc_interp_mean, zinc_interp_std = zinc_interpretation_score(
                model, test, get_edge_importance, 'edge', predict_fn, feature_map, device)
            logging.info('Interpretability (fragment |pred - true|): {}'.format(
                'n/a' if zinc_interp_mean is None else '{:.5f} ({:.5f})'.format(zinc_interp_mean, zinc_interp_std)))

        val_losses.append(best_val_loss)
        val_accs.append(best_val_acc)
        val_aucs.append(best_val_auc)
        test_losses.append(final_test_loss)
        test_accs.append(final_test_acc)
        test_aucs.append(final_test_auc)
        interp_aucs.append(interp_auc)
        zinc_interp_means.append(zinc_interp_mean)
        zinc_interp_stds.append(zinc_interp_std)

        params_list.append(model_params)
        optim_params_list.append(optim_params)

    checkpoints = {
        'val_accs': val_accs,
        'val_aucs': val_aucs,
        'test_accs': test_accs,
        'test_aucs': test_aucs,
        'interp_aucs': interp_aucs,
        'zinc_interp_means': zinc_interp_means,
        'zinc_interp_stds': zinc_interp_stds,
        'params_dict': params_list,
        'optim_params_dict': optim_params_list,
    }

    path = '../saved_model/gsat'
    file_name = f'{args.dataset}_bias{args.bias}' if args.dataset == 'spmotif' else f'{args.dataset}'

    save_model(checkpoints, path, file_name)

    logging.info('')
    logging.info('GSAT')
    logging.info(f'# MLP Layers: {args.num_mlp_layers}')
    logging.info(f'Dataset: {args.dataset}')
    logging.info('Validation Loss: {:.2f} ({:.2f})'.format(np.mean(val_losses), np.std(val_losses)))
    logging.info('Validation AUC: {:.2f} ({:.2f})'.format(np.mean(val_aucs) * 100, np.std(val_aucs) * 100))
    logging.info('Validation Accuracy: {:.2f} ({:.2f})'.format(np.mean(val_accs) * 100, np.std(val_accs) * 100))
    logging.info('Test Loss: {:.2f} ({:.2f})'.format(np.mean(test_losses), np.std(test_losses)))
    logging.info('Test AUC: {:.2f} ({:.2f})'.format(np.mean(test_aucs) * 100, np.std(test_aucs) * 100))
    logging.info('Test Accuracy: {:.2f} ({:.2f})'.format(np.mean(test_accs) * 100, np.std(test_accs) * 100))

    valid_interp_aucs = [x for x in interp_aucs if x is not None]
    if valid_interp_aucs:
        logging.info('Interpretation AUC (edge): {:.2f} ({:.2f})'.format(
            np.mean(valid_interp_aucs) * 100, np.std(valid_interp_aucs) * 100))

    valid_zinc_means = [x for x in zinc_interp_means if x is not None]
    if valid_zinc_means:
        logging.info('Interpretability (fragment |pred - true|): {:.5f} ({:.5f})'.format(
            np.mean(valid_zinc_means), np.std(valid_zinc_means)))


if __name__ == '__main__':
    main()
