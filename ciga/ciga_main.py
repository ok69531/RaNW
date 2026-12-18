import sys
sys.path.append('..')

import logging

import numpy as np
import torch

from module.load_dataset import get_dataset, get_split
from module.utils import set_seed, save_model

from ciga_argument import load_ciga_args
from ciga_train import train_one_seed

logging.basicConfig(format='', level=logging.INFO)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logging.info(f'Cuda Available: {torch.cuda.is_available()}, {device}')


args = load_ciga_args()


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

    logging.info(f'GNN Type: {args.model}')
    logging.info(f'Dataset: {args.dataset}')
    logging.info(f'Arguments: {args}')
    logging.info('')

    train_accs, val_accs, test_accs, interp_aucs, params_list = [], [], [], [], []

    for seed in range(args.num_runs):
        logging.info(f'======================= Run: {seed} =================')
        set_seed(seed)

        train, val, test = get_split(dataset, args, seed)
        result = train_one_seed(train, val, test, input_dim, output_dim, device, args)

        logging.info('Best epoch {} | Train ACC: {:.4f}  Val ACC: {:.4f}  Test ACC: {:.4f}'.format(
            result['best_epoch'], result['train_acc'], result['val_acc'], result['test_acc']))
        if result['interp_auc'] is not None:
            logging.info('Interpretation AUC (edge): {:.5f}'.format(result['interp_auc']))

        train_accs.append(result['train_acc'])
        val_accs.append(result['val_acc'])
        test_accs.append(result['test_acc'])
        interp_aucs.append(result['interp_auc'])
        params_list.append(result['params'])

    checkpoints = {
        'train_accs': train_accs,
        'val_accs': val_accs,
        'test_accs': test_accs,
        'interp_aucs': interp_aucs,
        'params_dict': params_list,
        'args': vars(args),  # architecture of the saved models
    }

    path = '../saved_model/ciga'
    file_name = f'{args.dataset}_bias{args.bias}' if args.dataset == 'spmotif' else f'{args.dataset}'

    save_model(checkpoints, path, file_name)

    logging.info('')
    logging.info('CIGA')
    logging.info(f'Dataset: {args.dataset}')
    logging.info('Train Accuracy: {:.2f} ({:.2f})'.format(np.mean(train_accs) * 100, np.std(train_accs) * 100))
    logging.info('Validation Accuracy: {:.2f} ({:.2f})'.format(np.mean(val_accs) * 100, np.std(val_accs) * 100))
    logging.info('Test Accuracy: {:.2f} ({:.2f})'.format(np.mean(test_accs) * 100, np.std(test_accs) * 100))

    valid_interp_aucs = [x for x in interp_aucs if x is not None]
    if valid_interp_aucs:
        logging.info('Interpretation AUC (edge): {:.2f} ({:.2f})'.format(
            np.mean(valid_interp_aucs) * 100, np.std(valid_interp_aucs) * 100))


if __name__ == '__main__':
    main()
