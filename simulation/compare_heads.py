"""Comparison of the prediction heads: RaNW (Nadaraya-Watson) against RaNW-MLP (2-layer MLP classifier).

Reads output/context_swap/ranw/refs_{K}/raw_results.csv and output/context_swap/ranw_mlp/raw_results.csv and reports, for the
Seen and Unseen test contexts, the mean +- std over seeds of the interpretation AUC, Recall@k, Consistent Recall@k and the
accuracy, plus the difference of the means.

    python -m simulation.compare_heads             # -> output/context_swap/head_comparison/head_comparison.{csv,md,tex}
    python -m simulation.compare_heads --num_reference_graphs 32
"""

import argparse
import logging
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd

from simulation.config import add_cli_args, from_args

logging.basicConfig(format='%(message)s', level=logging.INFO)

# (column suffix, header) of each setting; the raw_results.csv columns are f'{setting}_{suffix}'
METRICS = [('interpretation_auc', 'AUC'), ('recall_at_k', 'Recall@k'), ('consistent_recall_at_k', 'CR@k'), ('accuracy', 'Acc')]
SETTINGS = ('seen', 'unseen')
NOTE = ('Mean ± std over training seeds. AUC: Interpretation AUC. Recall@k: fraction of the k top-ranked edges (k = number of ground-truth core '
        'edges) that are core edges. CR@k: Consistent Recall@k (core edges kept in the top-k of every context of the setting). Acc: classification '
        'accuracy. Seen: ER/BA/WS, Unseen: Tree/RGG/SBM. RaNW: Nadaraya-Watson head; RaNW-MLP: the same model with a 2-layer MLP classifier.')


def _fmt(mean, std, d=3):
    if not np.isfinite(mean):
        return 'n/a'
    return f'{mean:.{d}f} ± {std:.{d}f}' if np.isfinite(std) else f'{mean:.{d}f}'


def load_ranw(refs_dir):
    """raw_results.csv of RaNW, with the accuracy columns filled from accuracy_from_checkpoints.csv if they are missing."""
    path = os.path.join(refs_dir, 'raw_results.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found (run `python -m simulation.main --model ranw`)')
    df = pd.read_csv(path)
    acc_cols = [f'{s}_accuracy' for s in SETTINGS]
    if any(c not in df.columns or df[c].isna().any() for c in acc_cols):
        ckpt = os.path.join(refs_dir, 'accuracy_from_checkpoints.csv')
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f'{path} has no accuracy columns; run `python -m simulation.evaluate_ranw_accuracy` first')
        df = df.drop(columns=[c for c in acc_cols if c in df.columns]).merge(pd.read_csv(ckpt)[['seed'] + acc_cols], on='seed', how='left')
        logging.info(f'RaNW accuracy taken from {ckpt}')
    return df


def summarize(df):
    out = {'n_seeds': int(df['seed'].nunique())}
    for s in SETTINGS:
        for m, _ in METRICS:
            col = f'{s}_{m}'
            out[f'{col}_mean'], out[f'{col}_std'] = float(df[col].mean()), float(df[col].std(ddof=1)) if len(df) > 1 else np.nan
    return out


def build_table(ranw, mlp):
    s_ranw, s_mlp = summarize(ranw), summarize(mlp)
    rows = [{'model': 'RaNW (NW head)', **s_ranw}, {'model': 'RaNW-MLP', **s_mlp}]
    diff = {'model': 'RaNW-MLP - RaNW', 'n_seeds': np.nan}
    for k in s_ranw:
        if k.endswith('_mean'):
            diff[k] = s_mlp[k] - s_ranw[k]
            diff[k[:-5] + '_std'] = np.nan
    rows.append(diff)
    return pd.DataFrame(rows)


def write_tables(df, out_dir):
    header = ['Model'] + [f'{s.capitalize()} {h}' for s in SETTINGS for _, h in METRICS]
    cols = [f'{s}_{m}' for s in SETTINGS for m, _ in METRICS]
    rows = []
    for _, r in df.iterrows():
        diff = r['model'].endswith('- RaNW')
        rows.append([r['model']] + [(f'{r[c + "_mean"]:+.3f}' if diff else _fmt(r[c + '_mean'], r[c + '_std'])) for c in cols])
    md = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] * len(header)) + '|'] + ['| ' + ' | '.join(r) + ' |' for r in rows]
    with open(os.path.join(out_dir, 'head_comparison.md'), 'w') as f:
        f.write('\n'.join(md) + '\n\n' + NOTE + '\n')

    n = len(METRICS)
    tex = ['\\begin{tabular}{l' + 'c' * (2 * n) + '}', '\\toprule',
           ' & '.join(['Model', f'\\multicolumn{{{n}}}{{c}}{{Seen}}', f'\\multicolumn{{{n}}}{{c}}{{Unseen}}']) + ' \\\\',
           f'\\cmidrule(lr){{2-{n + 1}}}\\cmidrule(lr){{{n + 2}-{2 * n + 1}}}',
           ' & '.join([''] + [h for _ in SETTINGS for _, h in METRICS]) + ' \\\\', '\\midrule']
    tex += [' & '.join(c.replace('±', '$\\pm$') for c in r) + ' \\\\' for r in rows]
    tex += ['\\bottomrule', '\\end{tabular}', '% ' + NOTE]
    with open(os.path.join(out_dir, 'head_comparison.tex'), 'w') as f:
        f.write('\n'.join(tex) + '\n')
    return md


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_args(parser)  # --num_reference_graphs (RaNW's K; default: its tuned value), --output_root
    parser.add_argument('--ranw_dir', default=None, help='default: {output_root}/context_swap/ranw/refs_{K}')
    parser.add_argument('--mlp_dir', default=None, help='default: {output_root}/context_swap/ranw_mlp')
    parser.add_argument('--out_dir', default=None, help='default: {output_root}/context_swap/head_comparison')
    args = parser.parse_args(argv)
    cfg = from_args(args).for_model('RaNW')
    root = os.path.join(cfg.output_root, 'context_swap')
    ranw_dir = args.ranw_dir or os.path.join(root, 'ranw', cfg.reference_tag())
    mlp_dir = args.mlp_dir or os.path.join(root, 'ranw_mlp')
    out_dir = args.out_dir or os.path.join(root, 'head_comparison')

    mlp_path = os.path.join(mlp_dir, 'raw_results.csv')
    if not os.path.exists(mlp_path):
        logging.error(f'{mlp_path} not found: run `python -m simulation.main --model ranwmlp` first')
        return 1
    ranw, mlp = load_ranw(ranw_dir), pd.read_csv(mlp_path)
    for name, df in (('RaNW', ranw), ('RaNW-MLP', mlp)):
        missing = [f'{s}_{m}' for s in SETTINGS for m, _ in METRICS if f'{s}_{m}' not in df.columns]
        if missing:
            logging.error(f'{name} results lack the columns {missing} (written by an older schema: rerun the model)')
            return 1
    logging.info(f'RaNW: {ranw_dir} ({ranw["seed"].nunique()} seeds) | RaNW-MLP: {mlp_dir} ({mlp["seed"].nunique()} seeds)')
    if set(ranw['seed']) != set(mlp['seed']):
        logging.warning(f'the two models were run with different seeds (RaNW {sorted(set(ranw["seed"]))}, RaNW-MLP {sorted(set(mlp["seed"]))})')

    table = build_table(ranw, mlp)
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(os.path.join(out_dir, 'head_comparison.csv'), index=False)
    md = write_tables(table, out_dir)
    logging.info('\n'.join(md) + '\n\n' + NOTE)
    logging.info(f'\nwrote {out_dir}/head_comparison.{{csv,md,tex}}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
