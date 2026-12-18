import argparse


def load_ciga_args():
    """Arguments of CIGA (names and defaults of https://github.com/LFhase/CIGA, `main.py`) plus the dataset / run arguments shared
    by all models."""
    parser = argparse.ArgumentParser(description='Causality Inspired Invariant Graph LeArning')

    # data / runs
    parser.add_argument('--data_root', type=str, default='../dataset',
                        help='local dataset root (relative to the ciga/ directory this script runs from)')
    parser.add_argument('--dataset', type=str, default='MUTAG')
    parser.add_argument('--task', type=str, default='cls')
    parser.add_argument('--num_runs', type=int, default=10, help='training seeds 0 .. num_runs - 1')
    parser.add_argument('--run_seed', type=int, default=0, help='the seed of ciga_one_run.py')
    parser.add_argument('--train_frac', type=float, default=0.8)
    parser.add_argument('--val_frac', type=float, default=0.1)
    # spmotif arguments
    parser.add_argument('--max_degree', type=int, default=10)
    parser.add_argument('--bias', type=float, default=0.5)
    parser.add_argument('--num_classes', type=int, default=3)

    # training config
    parser.add_argument('--batch_size', default=32, type=int, help='batch size')
    parser.add_argument('--epoch', default=400, type=int, help='training iterations')
    parser.add_argument('--lr', default=1e-3, type=float, help='learning rate')
    parser.add_argument('--pretrain', default=20, type=int, help='pretrain epoch before early stopping')
    parser.add_argument('--early_stopping', default=5, type=int,
                        help='stop after this many epochs (counted after --pretrain) without a better validation accuracy')

    # model config
    parser.add_argument('--emb_dim', default=32, type=int)
    parser.add_argument('--r', default=0.25, type=float, help='selected ratio: the invariant subgraph keeps ceil(r * #edges) edges')
    parser.add_argument('-c_dim', '--classifier_emb_dim', default=32, type=int, help='emb dim of the classifier')
    parser.add_argument('-c_in', '--classifier_input_feat', default='raw', type=str,
                        help="inputs of the classifier: 'raw' features or 'feat' (hidden features of the featurizer)")
    parser.add_argument('--model', default='gin', type=str, help="GNN: 'gin' or 'gcn'")
    parser.add_argument('--pooling', default='mean', type=str, help="graph pooling: 'mean', 'sum' or 'max'")
    parser.add_argument('--num_layers', default=2, type=int)
    parser.add_argument('--dropout', default=0.5, type=float)
    parser.add_argument('--virtual_node', action='store_true')

    # Invariant Graph Learning config
    parser.add_argument('--contrast_t', default=1.0, type=float, help='temperature parameter in the contrastive loss')
    # weight of the contrastive loss (alpha in the paper)
    parser.add_argument('--contrast', default=4, type=float, help='strength of the contrastive loss, alpha in the paper')
    parser.add_argument('--not_norm', action='store_true', help='do not normalise the representations in the contrastive loss')
    parser.add_argument('-c_sam', '--contrast_sampling', default='mul', type=str, help="'mul', 'var' or 'single'")
    # contrasting summary from the classifier or the featurizer: rep = classifier rep, feat = featurizer rep
    parser.add_argument('-c_rep', '--contrast_rep', default='rep', type=str, help="'rep' (classifier) or 'feat' (featurizer)")
    parser.add_argument('-c_pool', '--contrast_pooling', default='add', type=str, help="pooling of the featurizer rep: 'add', 'max', 'mean'")
    # spurious rep for maximizing I(G_S; Y): rep = classifier rep, conv = featurizer rep + one GNN layer
    parser.add_argument('-s_rep', '--spurious_rep', default='rep', type=str, help="'rep' or 'conv'")
    parser.add_argument('--spu_coe', default=0, type=float, help='strength of the hinge loss, beta in the paper (0: off)')

    # unknown flags are an error, except the kernel-file flag (-f) that Jupyter adds to sys.argv
    args, unknown_args = parser.parse_known_args()
    unknown, skip = [], False
    for token in unknown_args:
        if skip:
            skip = False
        elif token == '-f':
            skip = True
        elif not token.startswith(('--f=', '-f=')):
            unknown.append(token)
    if unknown:
        parser.error('unrecognized arguments: ' + ' '.join(unknown))

    check_ciga_args(args)
    return args


def check_ciga_args(args):
    if args.task == 'reg':
        raise NotImplementedError('CIGA supports single-label graph classification only (--task cls)')
    if args.model not in ('gin', 'gcn'):
        raise ValueError(f"--model must be 'gin' or 'gcn', got {args.model!r}")
    if args.pooling not in ('mean', 'sum', 'max'):
        raise ValueError(f"--pooling must be 'mean', 'sum' or 'max', got {args.pooling!r}")
    if args.classifier_input_feat.lower() not in ('raw', 'feat'):
        raise ValueError(f"--classifier_input_feat must be 'raw' or 'feat', got {args.classifier_input_feat!r}")
    if args.contrast_rep.lower() not in ('rep', 'feat'):
        raise ValueError(f"--contrast_rep must be 'rep' or 'feat', got {args.contrast_rep!r}")
    if args.contrast_pooling.lower() not in ('add', 'max', 'mean'):
        raise ValueError(f"--contrast_pooling must be 'add', 'max' or 'mean', got {args.contrast_pooling!r}")
    if args.spurious_rep.lower() not in ('rep', 'conv'):
        raise ValueError(f"--spurious_rep must be 'rep' or 'conv', got {args.spurious_rep!r}")
    if args.spurious_rep.lower() == 'conv' and args.classifier_input_feat.lower() != 'feat':
        raise ValueError("--spurious_rep conv applies a GNN layer to the featurizer's node embeddings of the spurious subgraph: it needs "
                         "--classifier_input_feat feat (and --classifier_emb_dim equal to --emb_dim)")
    if args.contrast_sampling.lower() not in ('mul', 'var', 'single'):
        raise NotImplementedError(f"--contrast_sampling {args.contrast_sampling!r}: 'mul', 'var' and 'single' are ported "
                                  "('cnc' / 'cncp' need a pre-trained ERM model)")
    if args.contrast < 0 or args.spu_coe < 0:
        raise ValueError('--contrast and --spu_coe must be >= 0')
    if args.r == 0:
        raise ValueError('--r must be non-zero (r < 0: the whole graph is used as the invariant subgraph)')
    if args.batch_size < 2:
        raise ValueError('--batch_size must be >= 2 (batch norm, and the contrastive loss needs pairs)')
