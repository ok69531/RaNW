"""Prints the results of a saved DIR checkpoint (prediction accuracy and interpretation AUC), from dir_main.py (multi-seed)
or dir_one_run.py (single seed).

    cd dir
    python print_results.py --path ../saved_model/dir/spmotif_bias0.5
    python print_results.py --dataset spmotif --bias 0.5
    python print_results.py --dataset MUTAG --seed 0
"""

import argparse
import os

import torch


def _fmt_pct(values):
    """'mean (std)' of a list of values, or a single value, in percent."""
    if isinstance(values, (list, tuple)):
        t = torch.as_tensor([float(v) for v in values])
        if t.numel() > 1:
            return '{:.2f} ({:.2f})'.format(t.mean().item() * 100, t.std().item() * 100)
        return '{:.2f}'.format(t.item() * 100)
    return '{:.2f}'.format(float(values) * 100)


def _fmt_interp_auc(values):
    """As _fmt_pct, skipping None entries."""
    if isinstance(values, (list, tuple)):
        valid = [float(v) for v in values if v is not None]
        if not valid:
            return 'n/a'
        t = torch.as_tensor(valid)
        if t.numel() > 1:
            return '{:.2f} ({:.2f})'.format(t.mean().item() * 100, t.std().item() * 100)
        return '{:.2f}'.format(t.item() * 100)
    if values is None:
        return 'n/a'
    return '{:.2f}'.format(float(values) * 100)


def print_results(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f'No checkpoint at {path}')

    ckpt = torch.load(path, map_location='cpu')

    is_multi_seed = isinstance(ckpt.get('test_acc'), (list, tuple))
    num_runs = len(ckpt['test_acc']) if is_multi_seed else 1

    print(f'Checkpoint: {path}')
    print(f'Mode: {"multi-seed (" + str(num_runs) + " runs)" if is_multi_seed else "single-seed"}')
    print()
    print('Prediction accuracy (%):')
    print('  Train:  {}'.format(_fmt_pct(ckpt['train_acc'])))
    print('  Val:    {}'.format(_fmt_pct(ckpt['val_acc'])))
    print('  Test:   {}'.format(_fmt_pct(ckpt['test_acc'])))
    print('  Causal subgraph only:      {}'.format(_fmt_pct(ckpt['causal_acc'])))
    print('  Confounding subgraph only: {}'.format(_fmt_pct(ckpt['conf_acc'])))
    print()
    print('Explanation AUC (%, edge-level, test set):')
    print('  Interpretation AUC: {}'.format(_fmt_interp_auc(ckpt['interp_auc'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--path', type=str, default=None,
                        help='direct path to the saved checkpoint; overrides --dataset/--bias/--seed')
    parser.add_argument('--saved_model_root', type=str, default='../saved_model/dir',
                        help='where dir_main.py/dir_one_run.py save checkpoints (relative to dir/)')
    parser.add_argument('--dataset', type=str, default=None)
    parser.add_argument('--bias', type=float, default=None, help='only for --dataset spmotif')
    parser.add_argument('--seed', type=int, default=None,
                        help='pass this for a dir_one_run.py (single-seed) checkpoint; '
                             'omit for a dir_main.py (multi-seed) checkpoint')
    args = parser.parse_args()

    if args.path is not None:
        path = args.path
    else:
        if args.dataset is None:
            parser.error('pass either --path or --dataset (matching how dir_main.py/dir_one_run.py named the file)')

        if args.seed is not None:
            file_name = f'{args.dataset}_seed{args.seed}_bias{args.bias}' if args.dataset == 'spmotif' \
                else f'{args.dataset}_seed{args.seed}'
        else:
            file_name = f'{args.dataset}_bias{args.bias}' if args.dataset == 'spmotif' else f'{args.dataset}'
        path = os.path.join(args.saved_model_root, file_name)

    print_results(path)


if __name__ == '__main__':
    main()
