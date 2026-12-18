"""Recall@k, Pairwise Consistent Recall@k and Triple Consistent Recall@k of models trained with simulation.main, computed from
their saved test edge scores (attribution_raw_test.pkl). Nothing is retrained.

    python -m simulation.evaluate_recall_consistency --all-models
    python -m simulation.evaluate_recall_consistency --model gsat dir
    python -m simulation.evaluate_recall_consistency --model ranw --num_reference_graphs 32
    python -m simulation.evaluate_recall_consistency --plot_only      # redraw the table and figure

The metrics are defined in metrics/consistent_recall.py. They are averaged within each test core, then over the cores, for the
Seen (ER, BA, WS) and Unseen (Tree, RGG, SBM) contexts. Triple Consistent Recall@k is the Consistent Recall@k of raw_results.csv.

Output, in {output_root}/context_swap/ (an existing different result is kept unless --overwrite is given):
    metrics/{Model}_seed{S}.csv                        one row (RaNW with a given K: RaNW_refs_{K}_seed{S}.csv)
    recall_consistency_all_models_raw.csv
    recall_consistency_summary.csv                     mean / std over seeds
    recall_consistency_table.{md,tex}
    figures/recall_consistency_diagnostic.{png,pdf}
"""

import argparse
import dataclasses
import json
import logging
import os
import pickle
import sys

_REPO_ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd

from simulation.config import add_cli_args, from_args
from simulation.data.context_swap import FAMILY_NAMES, SEEN_FAMILIES, UNSEEN_FAMILIES
from simulation.metrics.consistent_recall import recall_consistency_at_k
from simulation.metrics.interpretation import interpretation_auc
from simulation.tuning.hparam_overrides import load_best_hparams
from simulation.model_names import MODEL_DIR_NAMES, MODEL_DISPLAY_NAMES, MODEL_PLOT_ORDER, resolve_model
from simulation.results_io import (RECALL_SETTING_METRICS, load_recall_consistency,
                                   main_recall_summary, recall_metrics_dir, recall_summary)
from simulation.sanity_checks import check_recall_consistency_toy_cases

logging.basicConfig(format='%(message)s', level=logging.INFO)

SETTINGS = {'seen': SEEN_FAMILIES, 'unseen': UNSEEN_FAMILIES}
TOL = 1e-9
# columns of raw_results.csv that can be recomputed from the saved scores
STORED_CHECKS = {'seen_interpretation_auc': 'seen_interpretation_auc', 'unseen_interpretation_auc': 'unseen_interpretation_auc',
                 'seen_consistent_recall_at_k': 'seen_triple_consistent_recall_at_k',
                 'unseen_consistent_recall_at_k': 'unseen_triple_consistent_recall_at_k',
                 'seen_recall_at_k': 'seen_recall_at_k', 'unseen_recall_at_k': 'unseen_recall_at_k'}


def has_reference_dirs(cfg, model):
    """The refs_{K} directories are used for RaNW only, and only if K was given."""
    return model == 'RaNW' and cfg.reference_given()


def model_dir(output_root, model, reference_tag, per_reference=None):
    d = os.path.join(output_root, 'context_swap', MODEL_DIR_NAMES[model])
    return os.path.join(d, reference_tag) if per_reference else d


def seed_file_name(model, reference_tag, seed, per_reference=None):
    tag = f'_{reference_tag}' if per_reference else ''
    return f'{MODEL_DISPLAY_NAMES[model]}{tag}_seed{seed}.csv'


def compute_seed_metrics(records):
    """All metrics of one model and training seed."""
    m = recall_consistency_at_k(records, SETTINGS, family_names=FAMILY_NAMES)
    for name, fams in SETTINGS.items():
        m[f'{name}_interpretation_auc'] = interpretation_auc([r for r in records if r['context_id'] in fams])
    return m


def hyperparameter_source(out_dir, seed, model=None):
    """(path, short description) of the hyperparameters this seed's model was trained with."""
    path = os.path.join(out_dir, 'configs', f'seed{seed}.json')
    if not os.path.exists(path):
        return None, 'not found (configs/seed{}.json missing)'.format(seed)
    with open(path) as f:
        rec = json.load(f)
    used, current = rec.get('tuned_hparams'), (load_best_hparams(model) if model else None)
    if used is None:
        tuned = 'defaults (not tuned)' if current is None else 'defaults -- trained BEFORE tuning; best_hparams.json exists now, rerun main'
    else:
        tuned = 'tuned' if used == current else 'tuned, but best_hparams.json has changed since -- rerun main'
    return path, (f'{tuned}, {len(rec.get("model_hparams", {}))} model hyperparameters, '
                  f'budget {rec.get("common_training_budget")}')


def check_against_stored(raw_path, seed, metrics):
    """Compares the values with the run's raw_results.csv: True / False / None (no such row)."""
    if not os.path.exists(raw_path):
        return None
    df = pd.read_csv(raw_path)
    row = df[df['seed'] == seed]
    if row.empty:
        return None
    ok = True
    for stored_col, col in STORED_CHECKS.items():
        if stored_col in row.columns and not np.isclose(float(row.iloc[0][stored_col]), metrics[col], atol=TOL, rtol=0):
            logging.warning(f'  MISMATCH {stored_col}: stored {float(row.iloc[0][stored_col]):.6f} vs recomputed {metrics[col]:.6f}')
            ok = False
    return ok


def write_seed_file(path, row, overwrite):
    """One-row CSV per model and seed. An existing different file is replaced only with --overwrite."""
    new = pd.DataFrame([row])
    if os.path.exists(path) and not overwrite:
        old = pd.read_csv(path, dtype={'num_reference_graphs': str}, keep_default_na=False)
        num = [c for c in new.columns if c in old.columns and pd.api.types.is_float_dtype(new[c])]
        same = (set(old.columns) == set(new.columns)
                and np.allclose(old[num].to_numpy(float), new[num].to_numpy(float), atol=TOL, equal_nan=True))
        if not same:
            raise FileExistsError(f'{path} exists with different values; rerun with --overwrite to replace it')
        return False
    new.to_csv(path, index=False)
    return True


def evaluate_model(cfg, model, overwrite):
    """(per-seed rows, reason if the model could not be evaluated)."""
    reference_tag = cfg.reference_tag()
    per_reference = has_reference_dirs(cfg, model)
    out_dir = model_dir(cfg.output_root, model, reference_tag, per_reference)
    pkl = os.path.join(out_dir, 'attribution_raw_test.pkl')
    if not os.path.exists(pkl):
        return [], (f'missing {pkl}: no saved test attributions, and this script does not run models, so nothing '
                    f'can be computed without retraining (run `python -m simulation.main --model {MODEL_DIR_NAMES[model]}`)')
    with open(pkl, 'rb') as f:
        saved = pickle.load(f)
    if saved.get('model') != model:
        return [], f'{pkl} belongs to model {saved.get("model")!r}, not {model!r}'
    metrics_dir = recall_metrics_dir(cfg.output_root)
    os.makedirs(metrics_dir, exist_ok=True)

    rows = []
    for seed in sorted(saved['seeds']):
        records = saved['seeds'][seed]
        hp_path, hp_info = hyperparameter_source(out_dir, seed, model)
        logging.info(f'{model} | seed {seed} | attributions: {pkl} ({len(records)} graphs) | hyperparameters: {hp_path or "-"} [{hp_info}]')
        metrics = compute_seed_metrics(records)
        stored_ok = check_against_stored(os.path.join(out_dir, 'raw_results.csv'), seed, metrics)
        logging.info('  ' + ' | '.join(f'{st} AUC {metrics[f"{st}_interpretation_auc"]:.4f} Recall {metrics[f"{st}_recall_at_k"]:.4f} '
                                       f'PCR {metrics[f"{st}_pairwise_consistent_recall_at_k"]:.4f} '
                                       f'TCR {metrics[f"{st}_triple_consistent_recall_at_k"]:.4f}' for st in SETTINGS)
                     + f' | matches raw_results.csv: {stored_ok}')
        row = {'model': model, 'seed': int(seed), 'num_reference_graphs': cfg.reference_label() if per_reference else 'n/a',
               **{k: v for k, v in metrics.items()}, 'attribution_source': pkl, 'hyperparameter_source': hp_path or '',
               'matches_raw_results': stored_ok}
        path = os.path.join(metrics_dir, seed_file_name(model, reference_tag, seed, per_reference))
        if write_seed_file(path, row, overwrite):
            logging.info(f'  wrote {path}')
        rows.append(row)
    return rows, None


def _fmt(mean, std, d=3):
    if not np.isfinite(mean):
        return 'n/a'
    return f'{mean:.{d}f} ± {std:.{d}f}' if np.isfinite(std) else f'{mean:.{d}f}'


_LABELS = {'interpretation_auc': 'AUC', 'recall_at_k': 'Recall@k', 'pairwise_consistent_recall_at_k': 'Pairwise CR@k',
           'triple_consistent_recall_at_k': 'Triple CR@k'}
_NOTE = ('Mean ± std over training seeds. AUC: Interpretation AUC. Recall@k: fraction of the ground-truth rationale edges in '
         'the top-k (k = number of ground-truth edges) of each context graph. Pairwise CR@k: ... in the top-k of both graphs of a '
         'context pair (mean over the 3 pairs). Triple CR@k: ... in the top-k of all three contexts (the strict Consistent '
         'Recall@k). Seen: ER/BA/WS, Unseen: Tree/RGG/SBM. RaNW is the Nadaraya-Watson XGNN.')


def write_tables(summary, root):
    rows = [(MODEL_DISPLAY_NAMES[r['model']], r) for _, r in summary.iterrows()]
    md = []
    for st, title in (('seen', 'Seen'), ('unseen', 'Unseen')):
        header = ['Model'] + [_LABELS[m] for m in RECALL_SETTING_METRICS]
        md += [f'**{title}**', '', '| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] * len(header)) + '|']
        md += ['| ' + ' | '.join([name] + [_fmt(r[f'{st}_{m}_mean'], r[f'{st}_{m}_std']) for m in RECALL_SETTING_METRICS]) + ' |'
               for name, r in rows]
        md.append('')
    with open(os.path.join(root, 'recall_consistency_table.md'), 'w') as f:
        f.write('\n'.join(md) + '\n' + _NOTE + '\n')

    tex = ['\\begin{tabular}{lcccccccc}', '\\toprule',
           'Model & \\multicolumn{4}{c}{Seen} & \\multicolumn{4}{c}{Unseen} \\\\',
           '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}',
           ' & '.join([''] + [_LABELS[m] for m in RECALL_SETTING_METRICS] * 2) + ' \\\\', '\\midrule']
    for name, r in rows:
        cells = [_fmt(r[f'{st}_{m}_mean'], r[f'{st}_{m}_std']).replace('±', '$\\pm$')
                 for st in ('seen', 'unseen') for m in RECALL_SETTING_METRICS]
        tex.append(' & '.join([name] + cells) + ' \\\\')
    tex += ['\\bottomrule', '\\end{tabular}', '% ' + _NOTE]
    with open(os.path.join(root, 'recall_consistency_table.tex'), 'w') as f:
        f.write('\n'.join(tex) + '\n')
    logging.info(f'wrote {root}/recall_consistency_table.{{md,tex}}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_args(parser)
    parser.add_argument('--model', nargs='+', default=None, help='model(s) to evaluate: cal calplus ciga dir gmt gsat icl toping ranw')
    parser.add_argument('--all-models', '--all_models', dest='all_models', action='store_true', help='evaluate every supported model')
    parser.add_argument('--overwrite', action='store_true', help='replace an existing per-seed file whose values differ')
    parser.add_argument('--no_figure', action='store_true')
    parser.add_argument('--ranw_refs', type=int, default=None,
                        help='main table/figure: RaNW trained with this many reference graphs (ranw/refs_K/). Default: the '
                             'tuned K of RaNW (tuning/results/ranw/best_hparams.json; all = the batch size if not tuned); '
                             '0 = only the runs without a reference count')
    parser.add_argument('--plot_only', '--plot-only', dest='plot_only', action='store_true',
                        help='do not evaluate any model: rebuild the summary, table and figure from the per-seed files '
                             'already in metrics/')
    args, _unknown = parser.parse_known_args()
    cfg = from_args(args)
    if not args.plot_only and args.all_models == (args.model is not None):
        parser.error('give exactly one of --model <names> or --all-models (or --plot_only)')
    models = [] if args.plot_only else (list(MODEL_PLOT_ORDER) if args.all_models else [resolve_model(m) for m in args.model])
    if any(m != 'RaNW' for m in models) and cfg.reference_given():
        logging.info('--num_reference_graphs only applies to RaNW; the other models are read from their own directories')

    if not args.plot_only:
        check_recall_consistency_toy_cases(log=logging.info)
    root = os.path.join(cfg.output_root, 'context_swap')
    not_computable = {}
    for model in models:
        cfg_m = cfg.for_model(model) if model == 'RaNW' else dataclasses.replace(cfg, num_reference_graphs='auto')
        _rows, reason = evaluate_model(cfg_m, model, args.overwrite)
        if reason:
            not_computable[model] = reason
            logging.warning(f'[SKIP] {MODEL_DISPLAY_NAMES[model]}: {reason}')

    raw = load_recall_consistency(cfg.output_root)
    if raw.empty:
        logging.warning('no per-seed results available -- nothing to summarize')
        return
    raw.to_csv(os.path.join(root, 'recall_consistency_all_models_raw.csv'), index=False)
    summary = recall_summary(raw)
    summary.to_csv(os.path.join(root, 'recall_consistency_summary.csv'), index=False)
    ranw_k = cfg.for_model('RaNW').reference_count() if args.ranw_refs is None else (args.ranw_refs or None)
    main_summary = main_recall_summary(summary, ranw_k)
    if main_summary.empty:
        logging.warning('no main-comparison rows (for RaNW: no run with the tuned / --ranw_refs reference count) -- no main table or figure')
        return
    write_tables(main_summary, root)
    if not args.no_figure:
        from simulation.plots.recall_consistency import plot_recall_consistency
        plot_recall_consistency(main_summary, os.path.join(root, 'figures'))
    logging.info(f'wrote {root}/recall_consistency_all_models_raw.csv, recall_consistency_summary.csv')
    missing = [MODEL_DISPLAY_NAMES[m] for m in MODEL_PLOT_ORDER if m not in set(main_summary['model'])]
    if missing:
        logging.info('Models without results in the summary: ' + ', '.join(missing))


if __name__ == '__main__':
    main()
