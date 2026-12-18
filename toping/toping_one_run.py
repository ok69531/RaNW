import graph_tool  # noqa: F401 -- must be imported before torch (see cell_utils.py)

import sys
sys.path.append('..')

import logging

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

    set_seed(args.run_seed)

    train, val, test = get_split(dataset, args, args.run_seed)
    train_loader, val_loader, test_loader, x_dim, edge_attr_dim = get_complex_loaders(
        train, val, test, args, v_label, e_label)

    feature_map = load_feature_map(dataset) if is_zinc_dataset(args.dataset) else None
    result = train_one_seed(train_loader, val_loader, test_loader, x_dim, edge_attr_dim,
                            output_dim, device, args, test_graphs=test, feature_map=feature_map)

    path = '../saved_model/toping'
    if args.dataset == 'spmotif':
        file_name = f'{args.dataset}_seed{args.run_seed}_bias{args.bias}'
    else:
        file_name = f'{args.dataset}_seed{args.run_seed}'

    save_model(result, path, file_name)

    logging.info('')
    logging.info('toping (LRIBern + CIN++ + PH)')
    logging.info(f'Dataset: {args.dataset}')
    logging.info('Validation Loss: {:.5f}, Acc: {:.2f}, Auc: {:.2f}'.format(
        result['val_loss'], result['val_acc'] * 100, result['val_auc'] * 100))
    logging.info('Test Loss: {:.5f}, Acc: {:.2f}, Auc: {:.2f}'.format(
        result['test_loss'], result['test_acc'] * 100, result['test_auc'] * 100))
    if result['interp_auc'] is not None:
        logging.info('Interpretation AUC (edge): {:.2f}'.format(result['interp_auc'] * 100))
    if result['zinc_interp_mean'] is not None:
        logging.info('Interpretability (fragment |pred - true|): {:.5f} ({:.5f})'.format(
            result['zinc_interp_mean'], result['zinc_interp_std']))


if __name__ == '__main__':
    main()
