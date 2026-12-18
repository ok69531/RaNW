"""Figures of the context-swap simulation (see simulation/plot_context_swap.py).

  seen_unseen_performance   (a) interpretation AUC | (b) Recall@k, Seen and Unseen, grouped bars per model
  reference_count           (a) interpretation AUC | (b) Recall@k of RaNW against the number K of reference graphs
  graph_example             one test core in its six contexts
"""

import logging
import os

import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from simulation.data.context_swap import FAMILY_FULL_NAMES, SEEN_FAMILIES, UNSEEN_FAMILIES
from simulation.data.motifs import NUM_CORE_NODES
from simulation.model_names import MODEL_DISPLAY_NAMES, MODEL_PLOT_ORDER
from simulation.plots import MODEL_COLORS, TICK_FONT_SIZE, LABEL_FONT_SIZE, TITLE_FONT_SIZE, data_to_networkx, full_layout

CORE_COLOR = '#C0272D'
CONTEXT_EDGE_COLOR = '#5E5E5E'
CONTEXT_NODE_COLOR = '#8C8C8C'
CONTEXT_NODE_EDGE_COLOR = '#3E3E3E'


def _save(fig, out_dir, stem):
    os.makedirs(out_dir, exist_ok=True)
    png, pdf = (os.path.join(out_dir, f'{stem}.{ext}') for ext in ('png', 'pdf'))
    fig.savefig(png, bbox_inches='tight', dpi=300)
    fig.savefig(pdf, bbox_inches='tight')
    plt.close(fig)
    logging.info(f'wrote {png}, {pdf}')
    return png, pdf


def _style(ax, ylabel, title, caption_y):
    """`title` is the caption below the panel at `caption_y` (axes coordinates)."""
    ax.set_ylabel(ylabel, fontsize=LABEL_FONT_SIZE)
    ax.text(0.5, caption_y, title, transform=ax.transAxes, ha='center', va='top', fontsize=TITLE_FONT_SIZE)
    ax.tick_params(axis='y', labelsize=TICK_FONT_SIZE)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.yaxis.grid(True, linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)


def plot_seen_unseen_performance(summary, out_dir, stem='seen_unseen_performance'):
    """`summary`: results_io.main_summary output (one row per model)."""
    models = [m for m in MODEL_PLOT_ORDER if m in set(summary['model'])]
    if not models:
        raise ValueError('no results to plot')
    s = summary.set_index('model')
    panels = [('interpretation_auc', '(a) Interpretation AUC', 'Interpretation AUC', 1.0),
              ('recall_at_k', '(b) Recall@k', 'Recall@k', 1.0)]
    n = len(models)
    bar_w = (1.0 - 0.3) / n
    x = np.arange(2)  # Seen, Unseen

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for ax, (metric, title, ylabel, top) in zip(axes, panels):
        for j, model in enumerate(models):
            means = [s.loc[model, f'{st}_{metric}_mean'] for st in ('seen', 'unseen')]
            stds = np.nan_to_num([s.loc[model, f'{st}_{metric}_std'] for st in ('seen', 'unseen')], nan=0.0)
            ax.bar(x + (j - (n - 1) / 2) * bar_w, means, width=bar_w * 0.92, yerr=stds, capsize=2.5,
                   error_kw={'elinewidth': 1.0, 'ecolor': '#333333'}, color=MODEL_COLORS[model], edgecolor='white',
                   linewidth=0.6, label=MODEL_DISPLAY_NAMES[model])
        ax.set_xticks(x)
        ax.set_xticklabels(['Seen', 'Unseen'], fontsize=LABEL_FONT_SIZE)
        _style(ax, ylabel, title, caption_y=-0.12)
        ax.set_ylim(0, top)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=n, frameon=False,
               fontsize=LABEL_FONT_SIZE - 2, columnspacing=1.0, handlelength=1.4)
    return _save(fig, out_dir, stem)


SEEN_COLOR = MODEL_COLORS['RaNW']
UNSEEN_COLOR = '#7A1B24'


def plot_reference_count(summary, out_dir, stem='reference_count', max_label=None):
    """`summary`: results_io.reference_count_summary output (one row per K). `max_label`: a larger K is labeled `max_label`, since
    K = batch size means B - 1 references."""
    if summary.empty:
        raise ValueError('no reference-count results to plot')
    summary = summary.sort_values('K').reset_index(drop=True)
    xs = np.arange(len(summary))
    panels = [('interpretation_auc', '(a) Interpretation AUC', 'Interpretation AUC'),
              ('recall_at_k', '(b) Recall@k', 'Recall@k')]
    styles = [('seen', 'Seen', SEEN_COLOR, '-', 'o'), ('unseen', 'Unseen', UNSEEN_COLOR, '--', 's')]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (metric, title, ylabel) in zip(axes, panels):
        lows, highs = [], []
        for st, label, color, ls, marker in styles:
            mean = summary[f'{st}_{metric}_mean'].to_numpy(dtype=float)
            std = np.nan_to_num(summary[f'{st}_{metric}_std'].to_numpy(dtype=float), nan=0.0)
            ax.errorbar(xs, mean, yerr=std, color=color, linestyle=ls, marker=marker, markersize=7, linewidth=2.2,
                        capsize=3.5, elinewidth=1.8, capthick=1.8, label=label)
            lows.append((mean - std).min())
            highs.append((mean + std).max())
        lo = max(0.0, np.floor(min(lows) * 10) / 10)
        ax.set_ylim(lo, 1.02)  # error bars beyond 1 are clipped
        ax.set_xticks(xs)
        ax.set_xticklabels([str(int(k) if max_label is None else min(int(k), max_label)) for k in summary['K']], fontsize=TICK_FONT_SIZE)
        ax.set_xlim(-0.4, len(xs) - 0.6)
        ax.set_xlabel('Number of Reference Graphs', fontsize=LABEL_FONT_SIZE)
        _style(ax, ylabel, title, caption_y=-0.27)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False,
               fontsize=LABEL_FONT_SIZE, columnspacing=2.0, handlelength=2.2)
    return _save(fig, out_dir, stem)


def _draw_graph(ax, data):
    G = data_to_networkx(data)
    pos = full_layout(G)
    core_edges = [(u, v) for u, v, d in G.edges(data=True) if d['is_core']]
    ctx_edges = [(u, v) for u, v, d in G.edges(data=True) if not d['is_core']]
    ctx_nodes = [n for n in G.nodes() if n >= NUM_CORE_NODES]
    core_nodes = [n for n in G.nodes() if n < NUM_CORE_NODES]
    nx.draw_networkx_edges(G, pos, edgelist=ctx_edges, ax=ax, edge_color=CONTEXT_EDGE_COLOR, width=2.0)
    nx.draw_networkx_nodes(G, pos, nodelist=ctx_nodes, ax=ax, node_color=CONTEXT_NODE_COLOR,
                           edgecolors=CONTEXT_NODE_EDGE_COLOR, linewidths=1.2, node_size=150)
    nx.draw_networkx_edges(G, pos, edgelist=core_edges, ax=ax, edge_color=CORE_COLOR, width=4.5)
    nx.draw_networkx_nodes(G, pos, nodelist=core_nodes, ax=ax, node_color=CORE_COLOR, edgecolors='#7A1217',
                           linewidths=1.5, node_size=260)
    ax.margins(0.08)
    ax.axis('off')


def select_pair(dataset, class_id, graph_id):
    """The `graph_id`-th test core of class `class_id`."""
    candidates = sorted(pid for pid, c in dataset['test_pair_class'].items() if c == class_id)
    if not 0 <= graph_id < len(candidates):
        raise ValueError(f'graph_id={graph_id} out of range for class_id={class_id} (valid: 0..{len(candidates) - 1})')
    return candidates[graph_id]


def plot_graph_example(dataset, pair_id, out_dir, stem='graph_example'):
    """One test core in its six contexts: Seen on the top row, Unseen below."""
    graphs = dataset['test_pairs'][pair_id]
    fig, axes = plt.subplots(2, 3, figsize=(14, 9.5))
    for row, fams in enumerate((SEEN_FAMILIES, UNSEEN_FAMILIES)):
        for col, f in enumerate(fams):
            ax = axes[row, col]
            _draw_graph(ax, graphs[f])
            ax.set_title(FAMILY_FULL_NAMES[f], fontsize=20, fontweight='bold', pad=6)
        axes[row, 0].text(-0.02, 0.5, 'Seen' if row == 0 else 'Unseen', transform=axes[row, 0].transAxes,
                          fontsize=22, fontweight='bold', rotation=90, ha='right', va='center')
    fig.tight_layout()
    return _save(fig, out_dir, stem)
