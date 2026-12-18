from module.argument import get_args
from configs.ranw import get_ranw_config


def parse_num_references(spec, name):
    """'all' -> None (every available reference graph); an integer K >= 1 -> K."""
    spec = str(spec).strip().lower()
    if spec == 'all':
        return None
    try:
        k = int(spec)
    except ValueError:
        k = 0
    if k < 1:
        raise ValueError(f"--{name} must be 'all' or an integer >= 1, got '{spec}'")
    return k


def resolve_num_eval_references(args):
    """Number of validation/test reference graphs (None = the whole training split). 'match_train' is the number of
    references of a training target: min(K, B - 1), or B - 1 for 'all'."""
    if str(args.num_eval_references).strip().lower() == 'match_train':
        k = parse_num_references(args.num_reference_graphs, 'num_reference_graphs')
        return args.batch_size - 1 if k is None else min(k, args.batch_size - 1)
    return parse_num_references(args.num_eval_references, 'num_eval_references')


def load_ranw_args(use_config=True):
    """The arguments of module/argument.py plus those of the Nadaraya-Watson head.

    With `use_config`, the dataset's tuned hyperparameters (configs/ranw.py) replace the defaults; an explicit
    command-line flag always takes precedence. ranw_tuning.py passes False."""
    parser = get_args()
    parser.set_defaults(data_root='dataset')

    # validation / test references
    parser.add_argument('--num_eval_references', type=str, default='match_train',
                        help="validation/test: number of TRAINING graphs used as references, a random subset of the "
                             "training split fixed by the seed. 'match_train' (default) = as many as a training target "
                             "has (--num_reference_graphs K, or batch_size - 1 for 'all'); an integer = that many "
                             "(e.g. train K=8, eval K=32); 'all' = the whole training split")

    # kernel k_psi(z, z') = exp(-||f_psi(z) - f_psi(z')||^2 / (2 kernel_tau^2))
    parser.add_argument('--kernel_tau', type=float, default=1.0,
                        help='bandwidth tau of the Gaussian kernel (not the Binary-Concrete --tau of the mask)')
    parser.add_argument('--kernel_hidden_dim', type=int, default=64, help='hidden dimension of the shared MLP f_psi')
    parser.add_argument('--kernel_output_dim', type=int, default=32, help='output dimension of the shared MLP f_psi')
    parser.add_argument('--kernel_dropout_p', type=float, default=0.0, help='dropout of the shared MLP f_psi')
    parser.add_argument('--kernel_chunk', type=int, default=256,
                        help='reference graphs per chunk when the kernel is evaluated (memory only, no effect on the result)')

    # uniform smoothing of the Nadaraya-Watson estimator
    parser.add_argument('--nw_smoothing', type=float, default=0.1,
                        help='epsilon > 0 of the smoothed estimator (sum_j k 1[y_j=c] + eps/C) / (sum_j k + eps)')

    # unknown flags are an error, except the kernel-file flag (-f) that Jupyter adds to sys.argv
    args, unknown_args = parser.parse_known_args()
    if use_config:
        cfg = get_ranw_config(args.dataset, args.bias)
        if cfg is not None:
            parser.set_defaults(**cfg)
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

    check_ranw_args(args)
    return args


def check_ranw_args(args):
    parse_num_references(args.num_reference_graphs, 'num_reference_graphs')
    resolve_num_eval_references(args)
    if args.kernel_tau <= 0:
        raise ValueError(f'--kernel_tau must be > 0, got {args.kernel_tau}')
    if args.nw_smoothing <= 0:
        raise ValueError(f'--nw_smoothing must be > 0, got {args.nw_smoothing}')
    if args.kernel_chunk < 1:
        raise ValueError(f'--kernel_chunk must be >= 1, got {args.kernel_chunk}')
    if args.task == 'reg':
        raise NotImplementedError("RaNW supports single-label graph classification only (--task cls)")
