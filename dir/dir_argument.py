import argparse


def load_dir_args():
    parser = argparse.ArgumentParser(description='Training for Causal Feature Learning')
    parser.add_argument('--data_root', type=str, default='../dataset',
                         help='local dataset root (relative to the dir/ directory this script runs from)')
    parser.add_argument('--cuda', default=0, type=int, help='cuda device')
    parser.add_argument('--epoch', default=400, type=int, help='training iterations')
    parser.add_argument('--reg', default=True, type=bool)
    parser.add_argument('--channels', default=32, type=int, help='width of network')
    parser.add_argument('--exp_name', default='', type=str, help='experiment name')
    # hyper
    parser.add_argument('--pretrain', default=10, type=int, help='pretrain epoch')
    parser.add_argument('--alpha', default=1e-2, type=float, help='invariant loss')
    parser.add_argument('--r', default=0.25, type=float, help='causal_ratio')
    # basic
    parser.add_argument('--batch_size', default=32, type=int, help='batch size')
    parser.add_argument('--net_lr', default=1e-3, type=float, help='learning rate for the predictor')

    parser.add_argument('--dataset', type=str, default='MUTAG')
    parser.add_argument('--task', type=str, default='cls')
    parser.add_argument('--num_runs', type=int, default=10)
    parser.add_argument('--run_seed', type=int, default=0)
    parser.add_argument('--train_frac', type=float, default=0.8)
    parser.add_argument('--val_frac', type=float, default=0.1)

    # spmotif arguments
    parser.add_argument('--max_degree', type=int, default=10)
    parser.add_argument('--bias', type=float, default=0.5)
    parser.add_argument('--num_classes', type=int, default=3)

    try:
        args = parser.parse_args()
    except SystemExit:
        args = parser.parse_args([])

    return args
