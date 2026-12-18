import sys
sys.path.append('..')

import logging

import torch

from module.load_dataset import get_dataset, get_split
from module.utils import set_seed, save_model
from module.zinc_interpretation import is_zinc_dataset, load_feature_map

from dir_argument import load_dir_args
from dir_train import train_one_seed


logging.basicConfig(format='', level=logging.INFO)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logging.info(f'Cuda Available: {torch.cuda.is_available()}, {device}')


args = load_dir_args()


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

    logging.info(f'Dataset: {args.dataset}')
    logging.info(f'Arguments: {args}')
    logging.info('')

    logging.info(f'======================= Run: {args.run_seed} =================')
    set_seed(args.run_seed)

    train, val, test = get_split(dataset, args, args.run_seed)

    feature_map = load_feature_map(dataset) if is_zinc_dataset(args.dataset) else None
    result = train_one_seed(train, val, test, input_dim, output_dim, device, args, feature_map)

    path = '../saved_model/dir'
    if args.dataset == 'spmotif':
        file_name = f'{args.dataset}_seed{args.run_seed}_bias{args.bias}'
    else:
        file_name = f'{args.dataset}_seed{args.run_seed}'

    save_model(result, path, file_name)

    logging.info('')
    logging.info('DIR')
    logging.info(f'Dataset: {args.dataset}')
    logging.info(f'Bias: {args.bias}')
    logging.info('Causal ACC: {:.2f}  Conf ACC: {:.2f}  Train ACC: {:.2f}  Val ACC: {:.2f}  Test ACC: {:.2f}'.format(
        float(result['causal_acc']) * 100, float(result['conf_acc']) * 100,
        result['train_acc'] * 100, result['val_acc'] * 100, result['test_acc'] * 100))
    if result['interp_auc'] is not None:
        logging.info('Interpretation AUC (edge): {:.2f}'.format(result['interp_auc'] * 100))
    if result['zinc_interp_mean'] is not None:
        logging.info('Interpretability (fragment |pred - true|): {:.5f} ({:.5f})'.format(
            result['zinc_interp_mean'], result['zinc_interp_std']))


if __name__ == '__main__':
    main()
