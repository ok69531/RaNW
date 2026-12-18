"""Reads and summarizes the saved results of the context-swap simulation, {output_root}/context_swap/{model_dir}/raw_results.csv.
The runs of RaNW are in ranw/refs_{K}/; a run directly in ranw/ is also read (see ranw_result_path).
"""

import glob
import os

import numpy as np
import pandas as pd

from simulation.model_names import MODEL_DIR_NAMES, MODEL_PLOT_ORDER

# main metrics, for Seen and Unseen contexts
METRICS = ['seen_interpretation_auc', 'unseen_interpretation_auc',
           'seen_consistent_recall_at_k', 'unseen_consistent_recall_at_k']
# diagnostics
DIAGNOSTICS = (['seen_recall_at_k', 'unseen_recall_at_k',
                'recall_at_k_er', 'recall_at_k_ba', 'recall_at_k_ws',
                'recall_at_k_tree', 'recall_at_k_rgg', 'recall_at_k_sbm',
                'seen_interpretation_auc_pooled', 'unseen_interpretation_auc_pooled',
                'seen_accuracy', 'unseen_accuracy',
                'seen_context_sensitivity_raw', 'unseen_context_sensitivity_raw',
                'seen_context_sensitivity', 'unseen_context_sensitivity']
               + ['attribution_min', 'attribution_max', 'attribution_range'])


def _root(output_root):
    return os.path.join(output_root, 'context_swap')


def main_result_path(output_root, model):
    d = os.path.join(_root(output_root), MODEL_DIR_NAMES[model])
    return os.path.join(d, 'raw_results.csv')


def _is_current(df):
    """Whether the file has the columns of the current metric schema."""
    return all(c in df.columns for c in METRICS)


def ranw_result_path(output_root, ranw_k=None):
    """(path of the RaNW results, their K or None if unknown, note or None). ranw/refs_{ranw_k}/ is used if it exists, else the run
    in ranw/, with a note if its K differs."""
    ranw_dir = os.path.join(_root(output_root), MODEL_DIR_NAMES['RaNW'])
    main = os.path.join(ranw_dir, 'raw_results.csv')
    tuned = _tuned_reference_count(ranw_dir)
    if ranw_k is None:
        return main, (tuned[0] if tuned else None), None
    explicit = os.path.join(ranw_dir, f'refs_{ranw_k}', 'raw_results.csv')
    if os.path.exists(explicit):
        return explicit, ranw_k, None
    if tuned is not None and tuned[0] == ranw_k:
        return main, ranw_k, None
    return main, (tuned[0] if tuned else None), (f'no RaNW run with K = {ranw_k} (ranw/refs_{ranw_k}/ is missing and the main '
                                                  f'run ranw/ used K = {tuned[0] if tuned else "unknown"})')


def load_main_results(output_root, models=None, ranw_k=None, notes=None):
    """(raw_df of every model with results, [keys without results], [keys with an older metric schema]). ranw_k: reference count
    of RaNW; `notes` (a list) receives what was used."""
    frames, missing, outdated = [], [], []
    for model in (models or MODEL_PLOT_ORDER):
        path = main_result_path(output_root, model)
        if model == 'RaNW':
            path, used_k, note = ranw_result_path(output_root, ranw_k)
            if notes is not None and os.path.exists(path):
                notes.append(f'RaNW: K = {used_k} reference graphs ({os.path.relpath(path, output_root)})')
                if note:
                    notes.append('WARNING ' + note)
        if not os.path.exists(path):
            missing.append(model)
            continue
        df = pd.read_csv(path)
        if _is_current(df):
            frames.append(df)
        else:
            outdated.append(model)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), missing, outdated


def summarize(raw, cols=METRICS + DIAGNOSTICS, by='model'):
    """mean / std over seeds per `by`, plus n_seeds (std is NaN with one seed)."""
    g = raw.groupby(by, sort=False)
    out = g[cols].agg(['mean', 'std'])
    out.columns = ['_'.join(c) for c in out.columns]
    out['n_seeds'] = g['seed'].nunique()
    return out.reset_index()


def main_summary(raw):
    """One row per model, in the fixed model order."""
    s = summarize(raw)
    order = {m: i for i, m in enumerate(MODEL_PLOT_ORDER)}
    return s.sort_values('model', key=lambda c: c.map(order)).reset_index(drop=True)


# Recall@k / Pairwise CR@k / Triple CR@k (simulation/evaluate_recall_consistency.py)
RECALL_SETTING_METRICS = ['interpretation_auc', 'recall_at_k', 'pairwise_consistent_recall_at_k',
                          'triple_consistent_recall_at_k']
RECALL_METRICS = [f'{st}_{m}' for st in ('seen', 'unseen') for m in RECALL_SETTING_METRICS]
RECALL_DIAGNOSTICS = ([f'recall_at_k_{f}' for f in ('er', 'ba', 'ws', 'tree', 'rgg', 'sbm')]
                      + [f'seen_pairwise_cr_{a}_{b}' for a, b in (('er', 'ba'), ('er', 'ws'), ('ba', 'ws'))]
                      + [f'unseen_pairwise_cr_{a}_{b}' for a, b in (('tree', 'rgg'), ('tree', 'sbm'), ('rgg', 'sbm'))])


def recall_metrics_dir(output_root):
    return os.path.join(_root(output_root), 'metrics')


def load_recall_consistency(output_root):
    """Every per-(model, seed) file written by evaluate_recall_consistency.py -> one DataFrame."""
    paths = sorted(glob.glob(os.path.join(recall_metrics_dir(output_root), '*_seed*.csv')))
    # keeps the string 'n/a', since groupby drops NaN keys
    frames = [pd.read_csv(p, dtype={'num_reference_graphs': str}, keep_default_na=False) for p in paths]
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return raw[raw['model'].isin(MODEL_PLOT_ORDER)].reset_index(drop=True) if not raw.empty else raw


def recall_summary(raw):
    """mean / std over seeds per (model, num_reference_graphs), in the fixed model order."""
    cols = RECALL_METRICS + [c for c in RECALL_DIAGNOSTICS if c in raw.columns]
    g = raw.groupby(['model', 'num_reference_graphs'], sort=False)
    out = g[cols].agg(['mean', 'std'])
    out.columns = ['_'.join(c) for c in out.columns]
    out['n_seeds'] = g['seed'].nunique()
    out = out.reset_index()
    order = {m: i for i, m in enumerate(MODEL_PLOT_ORDER)}
    out['_m'] = out['model'].map(order)
    out['_k'] = out['num_reference_graphs'].map(lambda v: np.inf if v in ('all', 'n/a') else (-1 if v == 'none' else int(v)))
    return out.sort_values(['_m', '_k']).drop(columns=['_m', '_k']).reset_index(drop=True)


def main_recall_summary(summary, ranw_k=None):
    """One row per model: the baselines and RaNW with `ranw_k` reference graphs (or, without that run, its 'n/a' rows)."""
    k = summary['num_reference_graphs']
    keep = (k == 'n/a')
    if ranw_k is not None:
        has_k = ((summary['model'] == 'RaNW') & (k == str(ranw_k))).any()
        if has_k:
            keep = (keep & (summary['model'] != 'RaNW')) | ((summary['model'] == 'RaNW') & (k == str(ranw_k)))
    return summary[keep].reset_index(drop=True)


# runs of RaNW with different reference counts K: {output_root}/context_swap/ranw/refs_{K}/raw_results.csv

def _tuned_reference_count(run_dir):
    """(K, batch_size) of the run in `run_dir`, from its saved configs; None if unknown."""
    import json
    paths = sorted(glob.glob(os.path.join(run_dir, 'configs', 'seed*.json')))
    if not paths:
        return None
    with open(paths[0]) as f:
        cfg = json.load(f)
    if 'kernel_tau' not in cfg.get('model_hparams', {}):
        return None  # not a RaNW run
    k = str(cfg.get('tuned_hparams', {}).get('num_reference_graphs', cfg['model_hparams'].get('num_reference_graphs', '')))
    batch_size = int(cfg.get('common_training_budget', {}).get('batch_size', 0))
    if k == 'all':
        return (batch_size, batch_size) if batch_size else None
    return (int(k), batch_size) if k.isdigit() else None


def load_reference_count_results(output_root):
    """(raw DataFrame with an integer column `K`, notes) over all reference counts of RaNW."""
    ranw = os.path.join(_root(output_root), MODEL_DIR_NAMES['RaNW'])
    frames, notes = [], []
    for path in sorted(glob.glob(os.path.join(ranw, 'refs_*', 'raw_results.csv'))):
        tag = os.path.basename(os.path.dirname(path))[len('refs_'):]
        run_dir = os.path.dirname(path)
        if not tag.isdigit():
            notes.append(f'skipped {os.path.basename(run_dir)} (not a numeric reference count)')
            continue
        if _tuned_reference_count(run_dir) is None:
            notes.append(f'skipped {os.path.basename(run_dir)} (not a Nadaraya-Watson run)')
            continue
        df = pd.read_csv(path, dtype={'num_reference_graphs': str}, keep_default_na=False)
        if df.empty or not _is_current(df):
            continue
        df['K'] = int(tag)
        frames.append(df)
    have = {int(f['K'].iloc[0]) for f in frames}
    main_path = main_result_path(output_root, 'RaNW')
    tuned = _tuned_reference_count(ranw)
    if os.path.exists(main_path) and tuned is not None and tuned[0] not in have:
        df = pd.read_csv(main_path, dtype={'num_reference_graphs': str}, keep_default_na=False)
        if not df.empty and _is_current(df):
            df['K'] = tuned[0]
            frames.append(df)
            notes.append(f'K = {tuned[0]}: the tuned main run (ranw/), no refs_{tuned[0]}/ directory')
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return raw, notes


def reference_count_summary(raw):
    """mean / std over seeds per K of the main metrics."""
    g = raw.groupby('K', sort=True)
    out = g[METRICS + [c for c in DIAGNOSTICS if c in raw.columns]].agg(['mean', 'std'])
    out.columns = ['_'.join(c) for c in out.columns]
    out['n_seeds'] = g['seed'].nunique() if 'seed' in raw.columns else g.size()
    return out.reset_index()
