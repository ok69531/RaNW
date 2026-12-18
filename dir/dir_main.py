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

    all_info = {'causal_acc': [], 'conf_acc': [], 'train_acc': [], 'val_acc': [], 'test_acc': [], 'interp_auc': [],
                'zinc_interp_means': [], 'zinc_interp_stds': [], 'params_dict': []}

    feature_map = load_feature_map(dataset) if is_zinc_dataset(args.dataset) else None

    for seed in range(args.num_runs):
        logging.info(f'======================= Run: {seed} =================')
        set_seed(seed)

        train, val, test = get_split(dataset, args, seed)

        result = train_one_seed(train, val, test, input_dim, output_dim, device, args, feature_map)
        if result['interp_auc'] is not None:
            logging.info('Interpretation AUC (edge): {:.5f}'.format(result['interp_auc']))
        if result['zinc_interp_mean'] is not None:
            logging.info('Interpretability (fragment |pred - true|): {:.5f} ({:.5f})'.format(
                result['zinc_interp_mean'], result['zinc_interp_std']))

        all_info['causal_acc'].append(result['causal_acc'])
        all_info['conf_acc'].append(result['conf_acc'])
        all_info['train_acc'].append(result['train_acc'])
        all_info['val_acc'].append(result['val_acc'])
        all_info['test_acc'].append(result['test_acc'])
        all_info['interp_auc'].append(result['interp_auc'])
        all_info['zinc_interp_means'].append(result['zinc_interp_mean'])
        all_info['zinc_interp_stds'].append(result['zinc_interp_std'])
        all_info['params_dict'].append(result['params'])

    checkpoints = all_info
    path = '../saved_model/dir'
    file_name = f'{args.dataset}_bias{args.bias}' if args.dataset == 'spmotif' else f'{args.dataset}'

    save_model(checkpoints, path, file_name)

    logging.info("Causal ACC:{:.2f}±{:.2f}  Conf ACC:{:.2f}±{:.2f}  Train ACC:{:.2f}±{:.2f}  "
                "Val ACC:{:.2f}±{:.2f}  Test ACC:{:.2f}±{:.2f}  ".format(
                    torch.tensor(all_info['causal_acc']).mean() * 100, torch.tensor(all_info['causal_acc']).std() * 100,
                    torch.tensor(all_info['conf_acc']).mean() * 100, torch.tensor(all_info['conf_acc']).std() * 100,
                    torch.tensor(all_info['train_acc']).mean() * 100, torch.tensor(all_info['train_acc']).std() * 100,
                    torch.tensor(all_info['val_acc']).mean() * 100, torch.tensor(all_info['val_acc']).std() * 100,
                    torch.tensor(all_info['test_acc']).mean() * 100, torch.tensor(all_info['test_acc']).std() * 100))

    valid_interp_aucs = [x for x in all_info['interp_auc'] if x is not None]
    if valid_interp_aucs:
        interp_t = torch.tensor(valid_interp_aucs)
        logging.info('Interpretation AUC (edge): {:.2f} ({:.2f})'.format(interp_t.mean() * 100, interp_t.std() * 100))

    valid_zinc_means = [x for x in all_info['zinc_interp_means'] if x is not None]
    if valid_zinc_means:
        zinc_t = torch.tensor(valid_zinc_means)
        logging.info('Interpretability (fragment |pred - true|): {:.5f} ({:.5f})'.format(
            zinc_t.mean(), zinc_t.std()))


if __name__ == '__main__':
    main()
