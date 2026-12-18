"""Figures of simulation/reference_visualization.py, in the style of visualization/draw_synthetic.py: a target graph and its most
similar reference graphs, with the top-k edges by importance in black.
"""

import logging
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from visualization import draw_synthetic

# caption box
CAPTION_BOX = dict(facecolor='#E6E6E6', edgecolor='none', boxstyle='square,pad=0.35')
PANEL_W, PANEL_H = 5.4, 3.7  # panel size in inches; the captions hang below it
NAME_FONT, INFO_FONT = 24, 24
# style of visualization/draw_synthetic.py, enlarged
STYLE = {**draw_synthetic.STYLE, 'node_size': 420, 'edge_width': 4.2, 'selected_width': 8.4}


def _caption(ax, name, info_lines):
    """Caption below the panel, with offsets in points."""
    def put(text, y_pt, **kw):
        ax.annotate(text, xy=(0.5, 0.0), xycoords='axes fraction', xytext=(0, -y_pt), textcoords='offset points', ha='center', va='top', **kw)
    put(name, 14, fontsize=NAME_FONT, fontweight='bold', bbox=CAPTION_BOX)
    for i, line in enumerate(info_lines):
        put(line, 63 + 43 * i, fontsize=INFO_FONT)


def _draw(ax, panel):
    """panel: {'data', 'edges' (list of (u, v)), 'name', 'info' (caption lines)}."""
    graph, pos = panel['layout']
    draw_synthetic.draw_panel(ax, graph, pos, panel['edges'], STYLE)
    _caption(ax, panel['name'], panel['info'])


def _save(fig, out_dir, stem, dpi):
    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, f'{stem}.png')
    fig.savefig(png, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    logging.info(f'wrote {png}')
    return png


def figure_rows(rows, out_dir, stem, dpi=300):
    """One figure with len(rows) x len(row) panels."""
    n_rows, n_cols = len(rows), max(len(r) for r in rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(PANEL_W * n_cols, PANEL_H * n_rows),
                             squeeze=False)
    for r, row in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r][c]
            if c < len(row):
                _draw(ax, row[c])
            else:
                ax.axis('off')
    # no padding: the captions hang below the axes
    fig.subplots_adjust(left=0.0, right=0.998, top=0.995, bottom=0.0, wspace=0.0, hspace=0.42 if n_rows > 1 else 0.0)
    return _save(fig, out_dir, stem, dpi)
