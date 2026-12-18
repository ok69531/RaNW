import graph_tool  # noqa: F401 -- must be imported before torch (see cell_utils.py)

import sys
sys.path.append('..')

import logging

import numpy as np
import torch

from module.load_dataset import get_dataset, get_split
from module.utils import set_seed, save_model

from toping_argument import load_toping_args
from toping_dataset import get_complex_loaders
from toping_train import train_one_seed
from module.interpretation import has_ground_truth
from module.zinc_interpretation import is_zinc_dataset, load_feature_map


logging.basicConfig(format='', level=logging.INFO)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logging.info(f'Cuda Available: {torch.cuda.is_available()}, {device}')


args = load_toping_args()


def main():
    dataset, multi_label = get_dataset(args.data_root, args)
    args.multi_label = multi_label

    if args.dataset == 'spmotif':
        output_dim = args.num_classes
    elif args.multi_label:
        output_dim = dataset.y.shape[-1]
    elif args.task == 'reg':
        output_dim = 1
    else:
        output_dim = dataset.num_classes

    logging.info(f'Dataset: {args.dataset}')
    logging.info(f'Arguments: {args}')
    logging.info('')

    v_label = e_label = has_ground_truth(args.dataset)

    val_losses, val_accs, val_aucs = [], [], []
    test_losses, test_accs, test_aucs = [], [], []
    interp_aucs = []
    zinc_interp_means, zinc_interp_stds = [], []
    params_list = []

    feature_map = load_feature_map(dataset) if is_zinc_dataset(args.dataset) else None

    for seed in range(args.num_runs):
        logging.info(f'======================= Run: {seed} =================')
        set_seed(seed)

        train, val, test = get_split(dataset, args, seed)
        train_loader, val_loader, test_loader, x_dim, edge_attr_dim = get_complex_loaders(
            train, val, test, args, v_label, e_label)

        result = train_one_seed(train_loader, val_loader, test_loader, x_dim, edge_attr_dim,
                                output_dim, device, args, test_graphs=test, feature_map=feature_map)

        val_losses.append(result['val_loss'])
        val_accs.append(result['val_acc'])
        val_aucs.append(result['val_auc'])
        test_losses.append(result['test_loss'])
        test_accs.append(result['test_acc'])
        test_aucs.append(result['test_auc'])
        interp_aucs.append(result['interp_auc'])
        zinc_interp_means.append(result['zinc_interp_mean'])
        zinc_interp_stds.append(result['zinc_interp_std'])
        params_list.append(result['params'])

    checkpoints = {
        'val_accs': val_accs,
        'val_aucs': val_aucs,
        'test_accs': test_accs,
        'test_aucs': test_aucs,
        'interp_aucs': interp_aucs,
        'zinc_interp_means': zinc_interp_means,
        'zinc_interp_stds': zinc_interp_stds,
        'params_dict': params_list,
    }

    path = '../saved_model/toping'
    file_name = f'{args.dataset}_bias{args.bias}' if args.dataset == 'spmotif' else f'{args.dataset}'

    save_model(checkpoints, path, file_name)

    logging.info('')
    logging.info('toping (LRIBern + CIN++ + PH)')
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
