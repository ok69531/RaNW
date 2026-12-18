"""Mean and standard deviation over the per-seed checkpoints of toping_one_run.py (prediction accuracy and interpretation AUC).

    cd toping
    python print_results.py --dataset spmotif --bias 0.5
    python print_results.py --dataset MUTAG
    python print_results.py --dataset spmotif --bias 0.5 --seeds 0 1 2
"""

import argparse
import glob
import os
import re
import sys

import torch

sys.path.append('..')
from module.zinc_interpretation import is_zinc_dataset  # noqa: E402


def _find_checkpoints(root, dataset, bias, seeds=None):
    if dataset == 'spmotif':
        if bias is None:
            raise ValueError('--bias is required for --dataset spmotif (toping_one_run.py bakes it into the file name)')
        pattern = f'{dataset}_seed*_bias{bias}'
    else:
        pattern = f'{dataset}_seed*'

    paths = sorted(glob.glob(os.path.join(root, pattern)),
                   key=lambda p: int(re.search(r'_seed(\d+)', os.path.basename(p)).group(1)))

    if seeds is not None:
        wanted = set(seeds)
        paths = [p for p in paths if int(re.search(r'_seed(\d+)', os.path.basename(p)).group(1)) in wanted]

    return paths


def _fmt_pct(values):
    if not values:
        return 'n/a'
    t = torch.tensor(values, dtype=torch.float)
    if t.numel() > 1:
        return '{:.2f} ({:.2f})'.format(t.mean().item() * 100, t.std().item() * 100)
    return '{:.2f}'.format(t.item() * 100)


def _fmt_raw(values, digits=5):
    t = torch.tensor(values, dtype=torch.float)
    if t.numel() > 1:
        return '{:.{d}f} ({:.{d}f})'.format(t.mean().item(), t.std().item(), d=digits)
    return '{:.{d}f}'.format(t.item(), d=digits)


def print_results(root, dataset, bias, seeds):
    paths = _find_checkpoints(root, dataset, bias, seeds)
    if not paths:
        raise FileNotFoundError(
            f'No per-seed checkpoints found under {root} for dataset={dataset}'
            + (f' bias={bias}' if dataset == 'spmotif' else ''))

    is_regression = is_zinc_dataset(dataset)
    test_accs, test_losses, interp_aucs = [], [], []
    zinc_interp_means, zinc_interp_stds = [], []
    print(f'Found {len(paths)} seed checkpoint(s) under {root}:')
    for path in paths:
        ckpt = torch.load(path, map_location='cpu')
        seed = re.search(r'_seed(\d+)', os.path.basename(path)).group(1)

        test_acc = float(ckpt['test_acc'])
        test_loss = float(ckpt['test_loss'])
        interp_auc = ckpt.get('interp_auc')
        zinc_interp_mean = ckpt.get('zinc_interp_mean')
        zinc_interp_std = ckpt.get('zinc_interp_std')
        test_accs.append(test_acc)
        test_losses.append(test_loss)

        interp_str = 'n/a'
        if interp_auc is not None:
            interp_auc = float(interp_auc)
            interp_aucs.append(interp_auc)
            interp_str = '{:.2f}'.format(interp_auc * 100)

        zinc_str = 'n/a'
        if zinc_interp_mean is not None:
            zinc_interp_mean = float(zinc_interp_mean)
            zinc_interp_means.append(zinc_interp_mean)
            zinc_str = '{:.5f}'.format(zinc_interp_mean)
            if zinc_interp_std is not None:
                zinc_interp_std = float(zinc_interp_std)
                zinc_interp_stds.append(zinc_interp_std)
                zinc_str += ' ({:.5f})'.format(zinc_interp_std)

        if is_regression:
            # test_acc/auc are always 0 for regression (see get_eval_score), so report loss instead.
            print('  seed {}: test_loss={:.5f}  zinc_interp={}'.format(seed, test_loss, zinc_str))
        else:
            print('  seed {}: test_acc={:.2f}  interp_auc={}  zinc_interp={}'.format(
                seed, test_acc * 100, interp_str, zinc_str))

    print()
    header = f'Dataset: {dataset}' + (f' (bias={bias})' if dataset == 'spmotif' else '')
    print(header)
    if is_regression:
        print('Test loss:                          {}'.format(_fmt_raw(test_losses)))
    else:
        print('Prediction accuracy (test, %):      {}'.format(_fmt_pct(test_accs)))
        print('Interpretation AUC (edge, test, %): {}'.format(_fmt_pct(interp_aucs)))
        if len(interp_aucs) < len(test_accs):
            print('(note: {} of {} seeds have no interp_auc -- likely a dataset without ground truth)'.format(
                len(test_accs) - len(interp_aucs), len(test_accs)))

    if zinc_interp_means:
        print('Interpretability (fragment |pred - true|, across seeds): {}'.format(_fmt_raw(zinc_interp_means)))
        if zinc_interp_stds:
            print('  mean within-seed std over fragments:                   {}'.format(_fmt_raw(zinc_interp_stds)))
    elif is_regression:
        print('(note: no zinc_interp_mean in the checkpoints -- rerun toping_one_run.py with the current code)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--saved_model_root', type=str, default='../saved_model/toping',
                        help='where toping_one_run.py saves checkpoints (relative to toping/)')
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--bias', type=float, default=None, help='required for --dataset spmotif')
    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                        help='only average these specific seeds; omit to auto-discover every matching file')
    args = parser.parse_args()

    print_results(args.saved_model_root, args.dataset, args.bias, args.seeds)


if __name__ == '__main__':
    main()
