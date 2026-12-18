"""Classification accuracy of the saved RaNW models in the Seen and Unseen contexts, recomputed from the checkpoints in
output/context_swap/ranw/refs_{K}/checkpoints/ with the evaluation references of each run.

    python -m simulation.evaluate_ranw_accuracy
    python -m simulation.evaluate_ranw_accuracy --num_reference_graphs 32 --seeds 0 1 2

Output, in the refs_{K} directory:
    accuracy_from_checkpoints.csv            per seed, with the accuracy saved by simulation.main
    accuracy_from_checkpoints_summary.csv    mean / std over the seeds
"""

import argparse
import logging
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# imports graph_tool before torch
import simulation  # noqa: F401, E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from simulation.config import add_cli_args, from_args, resolve_device  # noqa: E402
from simulation.data import load_or_build_dataset  # noqa: E402
from simulation.data.context_swap import FAMILY_NAMES, SEEN_FAMILIES, UNSEEN_FAMILIES  # noqa: E402
from simulation.ranw_restore import RestoreError, make_reference_loader, restore_model  # noqa: E402

logging.basicConfig(format='%(message)s', level=logging.INFO)


@torch.no_grad()
def predict(model, reference_loader, graphs, device, batch_size):
    """Class probabilities (N, C) of `graphs`."""
    model.eval()
    probs = []
    with model.reference_graphs(reference_loader, device):
        for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False):
            _, p_hat, _, _ = model.forward_pass(batch.to(device), training=False)
            probs.append(p_hat.cpu().numpy())
    return np.concatenate(probs)


def accuracy_row(probs, labels, families):
    """Seen / Unseen / per-context accuracy of one model. `families`: context family id of every graph."""
    correct = probs.argmax(1) == labels
    row = {}
    for name, fams in (('seen', SEEN_FAMILIES), ('unseen', UNSEEN_FAMILIES)):
        m = np.isin(families, fams)
        row[f'{name}_accuracy'] = float(correct[m].mean())
        row[f'n_{name}'] = int(m.sum())
    for f, name in enumerate(FAMILY_NAMES):
        row[f'accuracy_{name.lower()}'] = float(correct[families == f].mean())
    return row


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_args(p)
    p.add_argument('--seeds', type=int, nargs='+', default=None, help='seeds to evaluate (default: every seed with a checkpoint)')
    p.add_argument('--checkpoint_dir', default=None, help='default: {output_root}/context_swap/ranw/refs_{K}/checkpoints')
    p.add_argument('--checkpoint_pattern', default='seed{seed}.pt')
    p.add_argument('--config_dir', default=None, help='saved configs/seed{S}.json (default: ranw/refs_{K}/configs)')
    p.add_argument('--saved_results_dir', default=None, help='ranw/refs_{K}/ with raw_results.csv (default: that folder)')
    p.add_argument('--dataset_path', default=None, help='a specific cached dataset .pt (default: the simulation cache)')
    p.add_argument('--out_dir', default=None, help='default: the saved results folder ranw/refs_{K}/')
    return p


def find_seeds(ckpt_dir, pattern):
    prefix, suffix = pattern.split('{seed}')
    seeds = []
    for f in os.listdir(ckpt_dir) if os.path.isdir(ckpt_dir) else []:
        if f.startswith(prefix) and f.endswith(suffix) and f[len(prefix):len(f) - len(suffix)].isdigit():
            seeds.append(int(f[len(prefix):len(f) - len(suffix)]))
    return sorted(seeds)


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = from_args(args).for_model('RaNW')
    tag = cfg.reference_tag()
    refs_dir = args.saved_results_dir or os.path.join(cfg.output_root, 'context_swap', 'ranw', tag)
    ckpt_dir = args.checkpoint_dir or os.path.join(refs_dir, 'checkpoints')
    cfg_dir = args.config_dir or os.path.join(refs_dir, 'configs')
    out_dir = args.out_dir or refs_dir
    seeds = args.seeds if args.seeds is not None else find_seeds(ckpt_dir, args.checkpoint_pattern)
    if not seeds:
        logging.error(f'no checkpoint found in {ckpt_dir} (this script never trains; run simulation.main first)')
        return 1

    dataset = load_or_build_dataset(cfg, use_cache=True, log=logging.info, path=args.dataset_path, reuse_single_cached=True)
    train, test = dataset['train'], dataset['test']
    labels = np.array([int(g.y.item()) for g in test])
    families = np.array([int(g.context_family_id.item()) for g in test])
    device = resolve_device(cfg)
    logging.info(f'RaNW | K = {cfg.reference_count()} ({tag}) | seeds {seeds} | {len(test)} test graphs | checkpoints: {ckpt_dir}')

    saved = None
    raw = os.path.join(refs_dir, 'raw_results.csv')
    if os.path.exists(raw):
        saved = pd.read_csv(raw).set_index('seed')

    rows = []
    for seed in seeds:
        try:
            model, model_args, _ = restore_model(seed, ckpt_dir, cfg_dir, dataset['input_dim'], dataset['output_dim'], device, args.checkpoint_pattern)
        except RestoreError as e:
            logging.warning(f'[SKIP] seed {seed}: {e.status}: {e.detail}')
            continue
        probs = predict(model, make_reference_loader(train, model_args, seed), test, device, model_args.batch_size)
        row = {'seed': seed, **accuracy_row(probs, labels, families)}
        if saved is not None and seed in saved.index and 'seen_accuracy' in saved.columns:
            for name in ('seen', 'unseen'):
                row[f'saved_{name}_accuracy'] = float(saved.loc[seed, f'{name}_accuracy'])
                row[f'diff_{name}_accuracy'] = row[f'{name}_accuracy'] - row[f'saved_{name}_accuracy']
        rows.append(row)
        extra = (f" | saved by main: seen {row['saved_seen_accuracy']:.4f} unseen {row['saved_unseen_accuracy']:.4f}"
                 if 'saved_seen_accuracy' in row else '')
        logging.info(f"seed {seed}: seen accuracy {row['seen_accuracy']:.4f} | unseen accuracy {row['unseen_accuracy']:.4f}{extra}")

    if not rows:
        logging.error('no seed could be restored -- nothing written')
        return 1
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c not in ('seed', 'n_seen', 'n_unseen') and not c.startswith(('saved_', 'diff_'))]
    summary = df[cols].agg(['mean', 'std']).T.reset_index()
    summary.columns = ['metric', 'mean', 'std']
    summary.insert(0, 'n_seeds', len(df))
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, 'accuracy_from_checkpoints.csv'), index=False)
    summary.to_csv(os.path.join(out_dir, 'accuracy_from_checkpoints_summary.csv'), index=False)

    for name in ('seen', 'unseen'):
        s = summary.set_index('metric').loc[f'{name}_accuracy']
        logging.info(f'{name:6s} accuracy over {len(df)} seeds: {s["mean"]:.4f} ({s["std"]:.4f})')
    if 'diff_seen_accuracy' in df:
        worst = max(df['diff_seen_accuracy'].abs().max(), df['diff_unseen_accuracy'].abs().max())
        logging.info(f'largest |difference| to the accuracy saved by simulation.main: {worst:.4f} ({worst * len(test) / 2:.1f} graphs of a setting)')
    logging.info(f'wrote {os.path.join(out_dir, "accuracy_from_checkpoints.csv")} and ..._summary.csv')
    return 0


if __name__ == '__main__':
    sys.exit(main())
