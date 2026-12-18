import sys
sys.path.append('..')

import logging
from copy import deepcopy

import torch
from torch.optim import Adam
from torch_geometric.loader import DataLoader

from module.load_dataset import get_dataset, get_split
from module.utils import set_seed, save_model
from module.interpretation import has_ground_truth, interpretation_auc
from module.zinc_interpretation import is_zinc_dataset, load_feature_map, zinc_interpretation_score

from cal_plus_model import CausalGIN, get_node_importance, predict_fn
from cal_plus_train import cal_plus_train, cal_plus_eval, init_memory_bank
from cal_plus_argument import load_cal_plus_args

from ogb.graphproppred import Evaluator


logging.basicConfig(format='', level=logging.INFO)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logging.info(f'Cuda Available: {torch.cuda.is_available()}, {device}')


args = load_cal_plus_args()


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

    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False)

    model = CausalGIN(input_dim, output_dim, args).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    evaluator = Evaluator(args.dataset) if args.multi_label else None

    memory_bank = init_memory_bank(args, device)
    prototype = None

    best_val_loss, best_val_acc, best_val_auc = 100, 0, 0
    final_test_loss, final_test_acc, final_test_auc = 100, 0, 0

    for epoch in range(1, args.epochs + 1):
        train_loss, loss_c, loss_o, loss_co, loss_p, prototype = cal_plus_train(
            model, optimizer, train_loader, device, args, memory_bank, prototype)
        eval_state_dict = cal_plus_eval(model, device, val_loader, args, evaluator)
        val_loss, val_acc, val_auc = eval_state_dict['loss'], eval_state_dict['acc'], eval_state_dict['auc']
        test_eval_dict = cal_plus_eval(model, device, test_loader, args, evaluator)
        test_loss, test_acc, test_auc = test_eval_dict['loss'], test_eval_dict['acc'], test_eval_dict['auc']

        if args.task == 'reg':
            # val_acc/auc are always 0 for regression (see cal_plus_eval), so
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
        logging.info('Train loss: {:.5f}={:.5f}(c)+{:.5f}(o)+{:.5f}(co)+{:.5f}(proto) | '
                     'Validation loss: {:.5f}, Acc: {:.5f}, Auc: {:.5f} | '
                     'Test loss: {:.5f}, Acc: {:.5f}, Auc: {:.5f} '.format(
                         train_loss, loss_c, loss_o, loss_co, loss_p,
                         val_loss, val_acc, val_auc, test_loss, test_acc, test_auc))

    interp_auc = None
    if has_ground_truth(args.dataset):
        model.load_state_dict(model_params)  # score the best (is_best) checkpoint, not the last epoch
        interp_auc = interpretation_auc(model, test_loader, device, get_node_importance, 'node')

    zinc_interp_mean = zinc_interp_std = None
    if is_zinc_dataset(args.dataset):
        model.load_state_dict(model_params)
        feature_map = load_feature_map(dataset)
        zinc_interp_mean, zinc_interp_std = zinc_interpretation_score(
            model, test, get_node_importance, 'node', predict_fn, feature_map, device)

    checkpoints = {
        'val_acc': best_val_acc,
        'val_auc': best_val_auc,
        'test_acc': final_test_acc,
        'test_auc': final_test_auc,
        'interp_auc': interp_auc,
        'zinc_interp_mean': zinc_interp_mean,
        'zinc_interp_std': zinc_interp_std,
        'params_dict': model_params,
        'optim_params_dict': optim_params,
    }

    path = '../saved_model/cal_plus'
    if args.dataset == 'spmotif':
        file_name = f'{args.dataset}_seed{args.run_seed}_bias{args.bias}'
    else:
        file_name = f'{args.dataset}_seed{args.run_seed}'

    save_model(checkpoints, path, file_name)

    logging.info('')
    logging.info('CAL+')
    logging.info(f'Dataset: {args.dataset}')
    logging.info(f'Bias: {args.bias}')
    logging.info('Validation Loss: {:.5f}, Acc: {:.2f}, Auc: {:.2f}'.format(best_val_loss, best_val_acc * 100, best_val_auc * 100))
    logging.info('Test Loss: {:.5f}, Acc: {:.2f}, Auc: {:.2f}'.format(final_test_loss, final_test_acc * 100, final_test_auc * 100))
    if interp_auc is not None:
        logging.info('Interpretation AUC (node): {:.2f}'.format(interp_auc * 100))
    if zinc_interp_mean is not None:
        logging.info('Interpretability (fragment |pred - true|): {:.5f} ({:.5f})'.format(
            zinc_interp_mean, zinc_interp_std))


if __name__ == '__main__':
    main()
