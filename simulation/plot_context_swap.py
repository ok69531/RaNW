"""Figures and tables of the context-swap simulation, from the results saved by simulation.main.

    python -m simulation.plot_context_swap
    python -m simulation.plot_context_swap --only main        # or: graph

Output, in {output_root}/context_swap/ (models without results are skipped):
    context_swap_summary.csv                      mean / std over seeds
    context_swap_table.{tex,md}                   interpretation AUC and Consistent Recall@k, Seen and Unseen
    figures/seen_unseen_performance.{png,pdf}
    reference_count_summary.csv                   RaNW against its number of reference graphs K
    figures/reference_count.{png,pdf}
    figures/graph_example.{png,pdf}               one test core in its six contexts
"""

import argparse
import logging
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from simulation.config import add_cli_args, from_args
from simulation.model_names import MODEL_DISPLAY_NAMES
from simulation.results_io import (load_main_results, main_summary, load_reference_count_results,
                                   reference_count_summary)

logging.basicConfig(format='%(message)s', level=logging.INFO)

_TABLE_NOTE = ('Mean \u00b1 std over training seeds. AUC: Interpretation AUC. CR@k: Consistent Recall@k, the fraction '
               'of ground-truth rationale edges that stay in the top-k edges (k = number of ground-truth edges) in every '
               'context of the setting (Seen: ER/BA/WS, Unseen: Tree/RGG/SBM). RaNW is the Nadaraya-Watson '
               'XGNN.')


def _fmt(mean, std, d=3):
    if not np.isfinite(mean):
        return 'n/a'
    return f'{mean:.{d}f} \u00b1 {std:.{d}f}' if np.isfinite(std) else f'{mean:.{d}f}'


def write_tables(summary, root):
    header = ['Model', 'Seen AUC', 'Seen CR@k', 'Unseen AUC', 'Unseen CR@k']
    cols = ['seen_interpretation_auc', 'seen_consistent_recall_at_k',
            'unseen_interpretation_auc', 'unseen_consistent_recall_at_k']
    rows = [[MODEL_DISPLAY_NAMES[r['model']]] + [_fmt(r[f'{c}_mean'], r[f'{c}_std']) for c in cols]
            for _, r in summary.iterrows()]

    md = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] * len(header)) + '|']
    md += ['| ' + ' | '.join(r) + ' |' for r in rows]
    with open(os.path.join(root, 'context_swap_table.md'), 'w') as f:
        f.write('\n'.join(md) + '\n\n' + _TABLE_NOTE + '\n')

    tex = ['\\begin{tabular}{lcccc}', '\\toprule',
           ' & '.join(['Model', '\\multicolumn{2}{c}{Seen}', '\\multicolumn{2}{c}{Unseen}']) + ' \\\\',
           '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}',
           ' & '.join([''] + ['AUC', 'CR@k'] * 2) + ' \\\\', '\\midrule']
    tex += [' & '.join(c.replace('\u00b1', '$\\pm$') for c in r) + ' \\\\' for r in rows]
    tex += ['\\bottomrule', '\\end{tabular}', '% ' + _TABLE_NOTE]
    with open(os.path.join(root, 'context_swap_table.tex'), 'w') as f:
        f.write('\n'.join(tex) + '\n')
    logging.info(f'wrote {root}/context_swap_table.{{md,tex}}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_args(parser)
    parser.add_argument('--ranw_refs', type=int, default=None,
                        help='main figure/table: draw RaNW trained with this many reference graphs (ranw/refs_K/, or the main '
                             'run ranw/ of the earlier layout if it was tuned with K). Default: the tuned K of RaNW '
                             '(tuning/results/ranw/best_hparams.json; all = the batch size if not tuned); 0 = the main run '
                             'whatever its K')
    parser.add_argument('--only', choices=['main', 'refs', 'graph'], default=None)
    parser.add_argument('--class_id', type=int, default=0, help='core class of the example graph (0=House, 1=Cycle, 2=Crane)')
    parser.add_argument('--graph_id', type=int, default=0, help="which of that class's test cores (0-indexed)")
    parser.add_argument('--dataset_path', default=None, help='use this cached dataset file (default: the cached one in {output_root}/datasets, else build)')
    args, _unknown = parser.parse_known_args()
    cfg = from_args(args)
    root = os.path.join(cfg.output_root, 'context_swap')
    fig_dir = os.path.join(root, 'figures')
    os.makedirs(root, exist_ok=True)

    from simulation.plots.context_swap import (plot_seen_unseen_performance, plot_graph_example,
                                               plot_reference_count, select_pair)

    if args.only in (None, 'main'):
        ranw_k = cfg.for_model('RaNW').reference_count() if args.ranw_refs is None else (args.ranw_refs or None)
        ranw_notes = []
        raw, missing, outdated = load_main_results(cfg.output_root, ranw_k=ranw_k, notes=ranw_notes)
        for note in ranw_notes:
            (logging.warning if note.startswith('WARNING') else logging.info)(note)
        if missing:
            logging.info('Missing results: ' + ', '.join(MODEL_DISPLAY_NAMES[m] for m in missing))
        if outdated:
            logging.warning('Outdated results (earlier Context-Sensitivity-era schema; rerun with the current code, '
                            'not plotted): ' + ', '.join(MODEL_DISPLAY_NAMES[m] for m in outdated))
        if raw.empty:
            logging.warning('no model results found -- skipping the main figure/table '
                            '(run `python -m simulation.main --model <name>` first)')
        else:
            summary = main_summary(raw)
            summary.to_csv(os.path.join(root, 'context_swap_summary.csv'), index=False)
            raw.to_csv(os.path.join(root, 'context_swap_all_models_raw.csv'), index=False)
            logging.info(f'wrote {root}/context_swap_summary.csv, context_swap_all_models_raw.csv')
            write_tables(summary, root)
            plot_seen_unseen_performance(summary, fig_dir)

    if args.only in (None, 'refs'):
        ref_raw, notes = load_reference_count_results(cfg.output_root)
        for note in notes:
            logging.info(f'reference count: {note}')
        if ref_raw.empty:
            logging.info('no reference-count results of RaNW (ranw/refs_K/) -- skipping the reference-count figure '
                         '(run `python -m simulation.main --model ranw --num_reference_graphs K` for K = 2, 4, ..., 64, 128)')
        else:
            ref_summary = reference_count_summary(ref_raw)
            ref_summary.to_csv(os.path.join(root, 'reference_count_summary.csv'), index=False)
            logging.info(f'wrote {root}/reference_count_summary.csv (K = {", ".join(str(k) for k in ref_summary["K"])})')
            plot_reference_count(ref_summary, fig_dir, max_label=cfg.batch_size - 1)  # K = batch size means B - 1 references

    if args.only in (None, 'graph'):
        from simulation.data import load_or_build_dataset
        dataset = load_or_build_dataset(cfg, path=args.dataset_path, reuse_single_cached=True, log=logging.info)
        pair_id = select_pair(dataset, args.class_id, args.graph_id)
        logging.info(f'example: class_id={args.class_id} graph_id={args.graph_id} -> pair_id={pair_id}')
        plot_graph_example(dataset, pair_id, fig_dir)


if __name__ == '__main__':
    main()
