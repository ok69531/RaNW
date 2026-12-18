import argparse


def load_gmt_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='../dataset',
                         help='local dataset root (relative to the gmt/ directory this script runs from)')
    parser.add_argument('--dataset', type=str, default='MUTAG')
    parser.add_argument('--train_frac', type=float, default=0.8)
    parser.add_argument('--val_frac', type=float, default=0.1)
    parser.add_argument('--num_runs', type=int, default=10)
    parser.add_argument('--run_seed', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=128)

    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--dropout_p', type=float, default=0.3)
    parser.add_argument('--use_edge_attr', type=bool, default=False, help='use edge_attr via gmt_models.GIN\'s GINEConv (ogb datasets only)')

    parser.add_argument('--learn_edge_att', type=bool, default=False)
    parser.add_argument('--extractor_dropout_p', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=0)

    parser.add_argument('--pred_loss_coef', type=float, default=1)
    parser.add_argument('--info_loss_coef', type=float, default=1)
    parser.add_argument('--fix_r', type=bool, default=False)
    parser.add_argument('--decay_r', type=float, default=0.1)
    parser.add_argument('--decay_interval', type=int, default=10)
    parser.add_argument('--final_r', type=float, default=0.5)
    parser.add_argument('--init_r', type=float, default=0.9)

    # spmotif arguments
    parser.add_argument('--max_degree', type=int, default=10)
    parser.add_argument('--bias', type=float, default=0.5)
    parser.add_argument('--num_classes', type=int, default=3)

    parser.add_argument('--task', type=str, default='cls', help='reg when dataset is hlm, mlm, qed, and rlm')

    try:
        args = parser.parse_args()
    except SystemExit:
        args = parser.parse_args([])

    return args
