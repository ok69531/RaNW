import argparse


def load_cal_plus_args():
    """Arguments of CAL+ (https://github.com/shuyao-wang/CAL-plus)."""
    str2bool = lambda x: x.lower() == "true"
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_root', type=str, default='../dataset',
                         help='local dataset root (relative to the cal_plus/ directory this script runs from)')
    parser.add_argument('--max_degree', type=int, default=10)
    parser.add_argument('--num_classes', type=int, default=3)
    parser.add_argument('--bias', type=float, default=0.5)

    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=128)

    # causal GNN settings (shared with CAL)
    parser.add_argument('--layers', type=int, default=3)
    parser.add_argument('--c', type=float, default=0.5, help='context/confounder loss coefficient')
    parser.add_argument('--o', type=float, default=1.0, help='object/causal loss coefficient')
    parser.add_argument('--co', type=float, default=0.5, help='combined (context+object) loss coefficient')
    parser.add_argument('--cat_or_add', type=str, default="add", help='how the random_readout_layer combines xc/xo: cat or add')
    parser.add_argument('--fc_num', type=str, default="222")

    # CAL+: class-prototype loss and memory bank
    parser.add_argument('--prototype', type=str2bool, default=True,
                         help='class-prototype contrastive loss on the object/causal embedding')
    parser.add_argument('--beta', type=float, default=0.5, help='prototype loss coefficient')
    parser.add_argument('--memory', type=str2bool, default=False,
                         help='sample the context/confounder embedding from a cross-batch memory bank '
                              'instead of the current batch alone')
    parser.add_argument('--me_batch_n', type=int, default=8, help='number of batches worth of context embeddings kept in the memory bank')

    parser.add_argument('--dataset', type=str, default='MUTAG')
    parser.add_argument('--hidden', type=int, default=128)

    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=0)

    parser.add_argument('--task', type=str, default='cls')
    parser.add_argument('--num_runs', type=int, default=10)
    parser.add_argument('--run_seed', type=int, default=0)
    parser.add_argument('--train_frac', type=float, default=0.8)
    parser.add_argument('--val_frac', type=float, default=0.1)

    try:
        args = parser.parse_args()
    except SystemExit:
        args = parser.parse_args([])

    return args
