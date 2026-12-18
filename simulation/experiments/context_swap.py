"""Context-swap experiment of one model: for each seed, trains on the Seen contexts and evaluates every test core in its six
contexts, Seen (ER, BA, WS) and Unseen (Tree, RGG, SBM).

Main metrics, per setting:
  Interpretation AUC     per-graph ROC-AUC of the edge scores against the core edges, averaged over graphs
  Consistent Recall@k    fraction of the core edges that are among the top-k edges in every context of the setting
                         (metrics/consistent_recall.py), averaged over test cores

Diagnostics: Recall@k, the AUC pooled over all edges, accuracy, and Context Sensitivity.

Output, in {output_root}/context_swap/{model_dir}/ (RaNW: ranw/refs_{K}/):
    raw_results.csv              one row per seed
    summary.csv                  mean / std over seeds
    attribution_raw_test.pkl     edge scores of the test graphs, per seed
    configs/seed{seed}.json
    checkpoints/seed{seed}.pt    best-validation weights
"""

import inspect
import json
import logging
import os
import pickle
import time

import numpy as np
import pandas as pd

from simulation.config import SimConfig, resolve_device
from simulation.data import load_or_build_dataset
from simulation.data.context_swap import FAMILY_NAMES, SEEN_FAMILIES, UNSEEN_FAMILIES
from simulation.model_names import MODEL_DIR_NAMES
from simulation.models import MODEL_REGISTRY, build_adapter
from simulation.sanity_checks import (check_consistent_recall_toy_cases, check_edge_score_alignment_via_evaluate,
                                      check_reproducibility, run_data_checks)
from simulation.metrics.consistent_recall import consistent_recall_at_k
from simulation.metrics.context_sensitivity import (EPS, canonical_record, context_sensitivity,
                                                    core_score_matrices, score_range)
from simulation.metrics.interpretation import accuracy, interpretation_auc, interpretation_auc_pooled

logging.basicConfig(format='%(message)s', level=logging.INFO)

SETTINGS = {'seen': SEEN_FAMILIES, 'unseen': UNSEEN_FAMILIES}

# metrics shown on the console
SHOWN_METRICS = ['seen_interpretation_auc', 'seen_recall_at_k', 'unseen_interpretation_auc', 'unseen_recall_at_k']
MAIN_METRICS = ['seen_interpretation_auc', 'unseen_interpretation_auc',
                'seen_consistent_recall_at_k', 'unseen_consistent_recall_at_k']
DIAGNOSTICS = (['seen_recall_at_k', 'unseen_recall_at_k']
               + [f'recall_at_k_{n.lower()}' for n in FAMILY_NAMES]
               + ['seen_interpretation_auc_pooled', 'unseen_interpretation_auc_pooled',
                  'seen_accuracy', 'unseen_accuracy',
                  'seen_context_sensitivity_raw', 'unseen_context_sensitivity_raw',
                  'seen_context_sensitivity', 'unseen_context_sensitivity',
                  'attribution_min', 'attribution_max', 'attribution_range'])
# column that identifies the metric schema of a results file
SCHEMA_COLUMN = 'seen_consistent_recall_at_k'


def model_output_dir(cfg, model_name):
    cfg = cfg.for_model(model_name)  # RaNW: resolves K
    d = os.path.join(cfg.output_root, 'context_swap', MODEL_DIR_NAMES[model_name])
    if model_name == 'RaNW' and cfg.reference_given():
        return os.path.join(d, cfg.reference_tag())
    return d


def _adapter_build_args(adapter, input_dim, output_dim):
    """The arguments `fit` used; the signature of `_build_args` differs between the adapters."""
    n = len(inspect.signature(adapter._build_args).parameters)
    if n == 0:
        return adapter._build_args()
    if n == 1:
        return adapter._build_args(output_dim)
    return adapter._build_args(input_dim, output_dim)


def _save_run_hparams(out_dir, seed, adapter, cfg, input_dim, output_dim):
    """Saves the hyperparameters of the run."""
    args = _adapter_build_args(adapter, input_dim, output_dim)
    record = {
        'common_training_budget': {'epochs': cfg.epochs, 'batch_size': cfg.batch_size, 'seed': seed},
        'use_original_hparams': cfg.use_original_hparams,
        'tuned_hparams': getattr(adapter, 'hparam_overrides', None),  # tuned values applied on top of the defaults
        'model_hparams': {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, type(None)))},
    }
    os.makedirs(os.path.join(out_dir, 'configs'), exist_ok=True)
    path = os.path.join(out_dir, 'configs', f'seed{seed}.json')
    with open(path, 'w') as f:
        json.dump(record, f, indent=2)
    return path


def evaluate_context_swap(results, eps=EPS, rel_tol=1e-6):
    """(metrics dict, per-graph records) of one trained model. `results` holds all six contexts of every test core."""
    records = [canonical_record(r) for r in results]
    for r, rec in zip(results, records):  # one score per physical edge
        n_phys, n_entries = len(rec['scores']), np.asarray(r['edge_score']).size
        if n_entries not in (n_phys, 2 * n_phys):
            raise RuntimeError(f'pair {rec["pair_id"]}: {n_entries} edge-score entries for {n_phys} physical edges')

    # Consistent Recall@k and Recall@k
    m = consistent_recall_at_k(records, SETTINGS, family_names=FAMILY_NAMES)

    # Context Sensitivity, with one min-max range over all six contexts
    lo, hi = score_range(records)
    matrices = core_score_matrices(records)
    m.update({'attribution_min': lo, 'attribution_max': hi, 'attribution_range': hi - lo})
    for name, fams in SETTINGS.items():
        recs = [rec for rec in records if rec['context_id'] in fams]
        res = [r for r in results if r['context_id'] in fams]
        raw = context_sensitivity(matrices, rows=fams)['cs']
        pooled = context_sensitivity(matrices, lo, hi, rows=fams)['cs']
        if not np.isclose(pooled, raw / (hi - lo + eps), rtol=rel_tol, atol=1e-12):
            raise RuntimeError(f'{name}: pooled-normalized CS {pooled} != raw CS / pooled range '
                               f'{raw / (hi - lo + eps)} -- normalization or CS computation is wrong')
        m[f'{name}_interpretation_auc'] = interpretation_auc(recs)
        m[f'{name}_interpretation_auc_pooled'] = interpretation_auc_pooled(res)
        m[f'{name}_context_sensitivity_raw'] = raw
        m[f'{name}_context_sensitivity'] = pooled
        m[f'{name}_accuracy'] = accuracy(res)
    return m, records


def run_one_seed(cfg, model_name, seed, dataset, device, out_dir):
    """(row, records) of one training seed, or (None, None) if the model could not be trained."""
    logging.info(f'=== {model_name} | seed={seed} | {cfg.reference_tag() if model_name == "RaNW" and cfg.reference_given() else ""} ===')
    t0 = time.time()
    adapter = build_adapter(model_name, cfg)
    try:
        adapter.fit(dataset['train'], dataset['val'], dataset['input_dim'], dataset['output_dim'], device, seed)
    except Exception as e:
        logging.warning(f'[SKIP] {model_name} | seed={seed}: fit() raised {type(e).__name__}: {e}')
        return None, None
    elapsed = time.time() - t0

    hparam_path = _save_run_hparams(out_dir, seed, adapter, cfg, dataset['input_dim'], dataset['output_dim'])
    if cfg.save_checkpoints:
        try:
            ckpt_path = adapter.save_checkpoint(os.path.join(out_dir, 'checkpoints', f'seed{seed}.pt'), seed)
            logging.info(f'saved checkpoint {ckpt_path}')
        except Exception as e:  # noqa: BLE001 -- keep the finished run
            logging.warning(f'[WARN] {model_name} | seed={seed}: checkpoint not saved ({type(e).__name__}: {e})')
    check_edge_score_alignment_via_evaluate(model_name, adapter, dataset['test'][:12], log=logging.info)
    eval_batch_size = 1 if model_name == 'Toping' else cfg.batch_size
    results = adapter.evaluate_graphs(dataset['test'], batch_size=eval_batch_size)
    metrics, records = evaluate_context_swap(results)

    logging.info(' | '.join(f'{k}={metrics[k]:.4f}' for k in SHOWN_METRICS)
                 + f'  ({elapsed:.1f}s, hparams -> {hparam_path})')
    row = {'seed': seed, 'model': model_name,
           'num_reference_graphs': (cfg.reference_label() if model_name == 'RaNW' and cfg.reference_given() else 'n/a')}
    row.update({k: metrics[k] for k in MAIN_METRICS + DIAGNOSTICS})
    row['elapsed_sec'] = elapsed
    return row, records


def summarize(raw_df):
    """mean / std (over seeds, ddof=1; NaN with one seed) of every metric column."""
    cols = MAIN_METRICS + DIAGNOSTICS
    out = raw_df[cols].agg(['mean', 'std']).T
    summary = pd.DataFrame([{**{f'{c}_mean': out.loc[c, 'mean'] for c in cols},
                             **{f'{c}_std': out.loc[c, 'std'] for c in cols}}])
    summary.insert(0, 'n_seeds', raw_df['seed'].nunique())
    summary.insert(0, 'num_reference_graphs', raw_df['num_reference_graphs'].iloc[0])
    summary.insert(0, 'model', raw_df['model'].iloc[0])
    return summary


def _move_aside_legacy(out_dir):
    """Renames result files of an older metric schema to *_legacy_cs.*."""
    raw_path = os.path.join(out_dir, 'raw_results.csv')
    if not os.path.exists(raw_path) or SCHEMA_COLUMN in pd.read_csv(raw_path, nrows=1).columns:
        return
    for name, ext in (('raw_results', 'csv'), ('summary', 'csv'), ('attribution_raw_test', 'pkl')):
        src = os.path.join(out_dir, f'{name}.{ext}')
        if os.path.exists(src):
            dst = os.path.join(out_dir, f'{name}_legacy_cs.{ext}')
            if os.path.exists(dst):
                dst = os.path.join(out_dir, f'{name}_legacy_cs_{int(time.time())}.{ext}')
            os.replace(src, dst)
            logging.warning(f'moved legacy (Context Sensitivity era) {src} -> {dst}')


def _merge_raw_rows(raw_path, new_df):
    """Replaces the rows of re-run seeds in an existing raw_results.csv."""
    if os.path.exists(raw_path):
        old = pd.read_csv(raw_path)
        new_df = pd.concat([old[~old['seed'].isin(set(new_df['seed']))], new_df], ignore_index=True)
    return new_df.sort_values('seed').reset_index(drop=True)


def _merge_attributions(pkl_path, model_name, new_by_seed):
    data = {'model': model_name, 'seeds': {}}
    if os.path.exists(pkl_path):
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
    data['seeds'].update(new_by_seed)
    with open(pkl_path, 'wb') as f:
        pickle.dump(data, f)


def run_context_swap_experiment(cfg: SimConfig, model_name, seeds=None, use_cache=True, check_repro=False):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f'model {model_name!r} is not in MODEL_REGISTRY ({list(MODEL_REGISTRY)}) -- '
                         f'if it should be available, its adapter failed to import (see the warning at startup)')
    if model_name != 'RaNW' and cfg.reference_given():
        raise ValueError('--num_reference_graphs only applies to RaNW (--model ranw)')
    cfg = cfg.for_model(model_name)  # RaNW: resolves K
    k_ref = cfg.reference_count()  # validates K
    # K = batch size means 'all'
    if k_ref is not None and k_ref > cfg.batch_size:
        raise ValueError(f'--num_reference_graphs {k_ref} exceeds the batch size {cfg.batch_size} '
                         f'(a target has at most {cfg.batch_size - 1} other graphs in its batch); '
                         f'use K <= {cfg.batch_size} or raise --batch_size')
    check_consistent_recall_toy_cases(log=logging.info)

    seeds = seeds if seeds is not None else cfg.seed_list()
    out_dir = model_output_dir(cfg, model_name)
    os.makedirs(out_dir, exist_ok=True)
    _move_aside_legacy(out_dir)

    dataset = load_or_build_dataset(cfg, use_cache=use_cache, log=logging.info)
    run_data_checks(dataset, cfg, log=logging.info)
    if check_repro:
        check_reproducibility(cfg, log=logging.info)

    device = resolve_device(cfg)
    rows, records_by_seed, failures = [], {}, []
    for seed in seeds:
        row, records = run_one_seed(cfg, model_name, seed, dataset, device, out_dir)
        if row is None:
            failures.append({'seed': seed, 'model': model_name})
        else:
            rows.append(row)
            records_by_seed[seed] = records

    if failures:
        pd.DataFrame(failures).to_csv(os.path.join(out_dir, 'failures.csv'), index=False)
        logging.warning(f'{len(failures)} seed(s) failed and were skipped -- see {out_dir}/failures.csv')
    if not rows:
        logging.warning('no seed finished successfully -- nothing saved')
        return {'raw_df': pd.DataFrame(), 'summary_df': pd.DataFrame(), 'failures': failures, 'out_dir': out_dir}

    raw_path = os.path.join(out_dir, 'raw_results.csv')
    raw_df = _merge_raw_rows(raw_path, pd.DataFrame(rows))
    raw_df.to_csv(raw_path, index=False)
    _merge_attributions(os.path.join(out_dir, 'attribution_raw_test.pkl'), model_name, records_by_seed)
    summary_df = summarize(raw_df)
    summary_df.to_csv(os.path.join(out_dir, 'summary.csv'), index=False)
    logging.info(f'wrote raw_results.csv, summary.csv, attribution_raw_test.pkl in {out_dir}')
    return {'raw_df': raw_df, 'summary_df': summary_df, 'failures': failures, 'out_dir': out_dir}
