"""Grouped bars of Recall@k, Pairwise CR@k and Triple CR@k per model, for Seen and Unseen contexts
(see simulation/evaluate_recall_consistency.py).
"""

import logging
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from simulation.model_names import MODEL_DISPLAY_NAMES, MODEL_PLOT_ORDER
from simulation.plots import TICK_FONT_SIZE, LABEL_FONT_SIZE, TITLE_FONT_SIZE

# one hue, light -> dark with the strictness of the criterion
CRITERIA = [('recall_at_k', 'Recall@k', '#A6CEE3'),
            ('pairwise_consistent_recall_at_k', 'Pairwise CR@k', '#3A86C8'),
            ('triple_consistent_recall_at_k', 'Triple CR@k', '#12417A')]


def plot_recall_consistency(summary, out_dir, stem='recall_consistency_diagnostic'):
    """`summary`: results_io.main_recall_summary output (one row per model)."""
    models = [m for m in MODEL_PLOT_ORDER if m in set(summary['model'])]
    if not models:
        raise ValueError('no results to plot')
    s = summary.set_index('model')
    n = len(CRITERIA)
    bar_w = 0.8 / n
    x = np.arange(len(models))

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2), sharey=True)
    for ax, (setting, title) in zip(axes, (('seen', '(a) Seen'), ('unseen', '(b) Unseen'))):
        for j, (metric, label, color) in enumerate(CRITERIA):
            means = [s.loc[m, f'{setting}_{metric}_mean'] for m in models]
            stds = np.nan_to_num([s.loc[m, f'{setting}_{metric}_std'] for m in models], nan=0.0)
            ax.bar(x + (j - (n - 1) / 2) * bar_w, means, width=bar_w * 0.92, yerr=stds, capsize=2.5,
                   error_kw={'elinewidth': 1.0, 'ecolor': '#333333'}, color=color, edgecolor='white',
                   linewidth=0.6, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_DISPLAY_NAMES[m] for m in models], fontsize=LABEL_FONT_SIZE - 1)
        ax.text(0.5, -0.12, title, transform=ax.transAxes, ha='center', va='top', fontsize=TITLE_FONT_SIZE)
        ax.set_ylim(0, 1.0)
        ax.tick_params(axis='y', labelsize=TICK_FONT_SIZE)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        ax.yaxis.grid(True, linewidth=0.5, alpha=0.4)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Recall of the true rationale edges', fontsize=LABEL_FONT_SIZE)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=n, frameon=False,
               fontsize=LABEL_FONT_SIZE - 1)
    os.makedirs(out_dir, exist_ok=True)
    png, pdf = (os.path.join(out_dir, f'{stem}.{ext}') for ext in ('png', 'pdf'))
    fig.savefig(png, bbox_inches='tight', dpi=300)
    fig.savefig(pdf, bbox_inches='tight')
    plt.close(fig)
    logging.info(f'wrote {png}, {pdf}')
    return png, pdf
