"""t-SNE of the graph embeddings of the context-swap simulation, for RaNW-MLP (MLP head) and RaNW (Nadaraya-Watson head).

The embedding is z = Pool(f_theta(G; M)), the input of the prediction head, computed from the saved checkpoints in evaluation
mode (M = alpha) for the test graphs. Color = class, marker = context family. Each model has its own t-SNE, fitted once on all
its test graphs, so positions are comparable within a figure but not between the two models.

    python simulation/plot_tsne.py [--seeds 0 1] [--split test]

Output, in simulation/output/context_swap/tsne/ (HEAD = mlp or ranw):
    {HEAD}_seed{S}_{all,seen,unseen}.png    the same coordinates, all / Seen / Unseen contexts
    legend_{all,seen,unseen}.png            the legend alone
"""

# %%
import argparse
import glob
import json
import logging
import os
import sys
import warnings

warnings.filterwarnings('ignore', message='A NumPy version')


# settings
SEEDS = None  # None = every seed with a checkpoint for both models
RANW_REFS = 64  # reference count K of the RaNW run
SPLIT = 'test'               # 'test' (all six contexts), 'val' or 'train' (Seen contexts only)
PERPLEXITY = 30.0
TSNE_SEED = 42
DATASET_PATH = None  # None = the cached dataset
DISPLAY_NAMES = {'mlp': 'MLP Head', 'ranw': 'NW Head'}  # names in the log
FILE_NAMES = {'mlp': 'mlp', 'ranw': 'ranw'}  # names in the file names

CLASS_COLORS = ['#3F6FB5', '#D6B840', '#D7263D']                  # House, Cycle, Crane
POINT_SIZE = 80              # scatter marker area (points^2)
PANEL_WIDTH = 4.5            # figure size in inches: width and height
FIG_HEIGHT = 3.6
CAPTION_FONT = 13  # panel captions (oracle_analysis.py)
LEGEND_FONT = 12.5
GRID_X, GRID_Y = 3, 3  # grid lines per panel
FAMILY_MARKERS = {'ER': 'o', 'BA': 's', 'WS': '^', 'Tree': 'X', 'RGG': 'D', 'SBM': '*'}
MARKER_SCALE = {'*': 2.0}  # equalizes the visual size of the markers


# paths and imports
def find_repo_root():
    """The folder with model/ and simulation/, searched upwards from this file (or the working directory of a notebook)."""
    start = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    folder = start
    while True:
        for candidate in (folder, os.path.join(folder, 'RaNW')):
            if os.path.exists(os.path.join(candidate, 'model', 'mlp_model.py')):
                return candidate
        parent = os.path.dirname(folder)
        if parent == folder:
            raise FileNotFoundError(f'repository root (with model/mlp_model.py) not found above {start}')
        folder = parent


REPO_ROOT = find_repo_root()
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

IN_NOTEBOOK = 'ipykernel' in sys.modules  # VS Code interactive window / Jupyter: show the figures inline

import matplotlib  # noqa: E402
if not IN_NOTEBOOK:
    matplotlib.use('Agg')  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from model.ranw_model import XGNNNW, make_reference_loader  # noqa: E402
from model.mlp_model import XGNNMLP  # noqa: E402

OUTPUT_ROOT = os.path.join(REPO_ROOT, 'simulation', 'output')
RESULT_ROOT = os.path.join(OUTPUT_ROOT, 'context_swap')
SEEN_FAMILIES = ['ER', 'BA', 'WS']
UNSEEN_FAMILIES = ['Tree', 'RGG', 'SBM']


# data and saved models
def load_dataset(path=None):
    if path is None:
        found = sorted(glob.glob(os.path.join(OUTPUT_ROOT, 'datasets', 'context_swap_seed0_*.pt')))
        if len(found) != 1:
            raise FileNotFoundError(f'expected exactly one cached dataset in {OUTPUT_ROOT}/datasets, found {found}; '
                                    'set DATASET_PATH (or --dataset_path) to the one the models were trained on')
        path = found[0]
    logging.info(f'dataset: {path}')
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:  # older torch without `weights_only`
        return torch.load(path, map_location='cpu')


def run_dirs(ranw_refs):
    return {'mlp': os.path.join(RESULT_ROOT, 'ranw_mlp'),
            'ranw': os.path.join(RESULT_ROOT, 'ranw', f'refs_{ranw_refs}')}


def available_seeds(run_dir):
    seeds = set()
    for path in glob.glob(os.path.join(run_dir, 'checkpoints', 'seed*.pt')):
        seed = int(os.path.basename(path)[len('seed'):-len('.pt')])
        if os.path.exists(os.path.join(run_dir, 'configs', f'seed{seed}.json')):
            seeds.add(seed)
    return seeds


def restore_model(kind, run_dir, seed, input_dim, output_dim, device):
    """The saved best-validation model: hyperparameters from configs/seed{S}.json, weights from checkpoints/seed{S}.pt."""
    with open(os.path.join(run_dir, 'configs', f'seed{seed}.json')) as f:
        args = argparse.Namespace(**json.load(f)['model_hparams'])
    ckpt = torch.load(os.path.join(run_dir, 'checkpoints', f'seed{seed}.pt'), map_location='cpu')
    model = (XGNNMLP if kind == 'mlp' else XGNNNW)(input_dim, output_dim, args)
    model.load_state_dict(ckpt['state_dicts']['model'], strict=True)
    return model.to(device).eval(), args


@torch.no_grad()
def embed(model, graphs, batch_size, device):
    """(N, D) head inputs z of `graphs` in evaluation mode."""
    model.eval()
    # XGNNMLP.embed only uses the encoder and the edge importance, which XGNNNW shares; XGNNNW.embed would also apply f_psi
    out = [XGNNMLP.embed(model, batch.to(device), training=False)[1].cpu()
           for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False)]
    return torch.cat(out).numpy()


@torch.no_grad()
def accuracy(kind, model, args, graphs, train, seed, batch_size, device):
    """Accuracy of the restored model, compared with the saved result."""
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)

    def predict():
        correct = 0
        for batch in loader:
            batch = batch.to(device)
            _, p_hat, _, _ = model.forward_pass(batch, training=False)
            correct += int((p_hat.argmax(dim=1) == batch.y.view(-1)).sum())
        return correct / len(graphs)

    if kind == 'ranw':  # the NW head needs its reference graphs
        with model.reference_graphs(make_reference_loader(train, args, seed), device):
            return predict()
    return predict()


def check_against_saved(kind, run_dir, model, args, dataset, seed, device):
    path = os.path.join(run_dir, 'raw_results.csv')
    if not os.path.exists(path):
        logging.warning(f'  {path} not found: the restored model is not checked')
        return
    saved = pd.read_csv(path).set_index('seed')
    if seed not in saved.index:
        logging.warning(f'  seed {seed} not in {path}: the restored model is not checked')
        return
    for column, is_seen in (('seen_accuracy', 1), ('unseen_accuracy', 0)):
        graphs = [g for g in dataset['test'] if int(g.is_seen) == is_seen]
        mine = accuracy(kind, model, args, graphs, dataset['train'], seed, args.batch_size, device)
        theirs = float(saved.loc[seed, column])
        message = f'  {DISPLAY_NAMES[kind]} seed {seed} {column}: restored {mine:.4f}, saved {theirs:.4f}'
        (logging.info if abs(mine - theirs) <= 0.01 else logging.warning)(message)


# t-SNE and figures
def tsne_2d(x, perplexity, random_state):
    perplexity = min(perplexity, (len(x) - 1) / 3.0)
    return TSNE(n_components=2, perplexity=perplexity, init='pca', learning_rate='auto',
                random_state=random_state).fit_transform(x)


def scatter(ax, coords, y, family, families):
    """One panel; the points are drawn in a fixed random order."""
    keep = np.flatnonzero(np.isin(family, families))
    order = np.random.default_rng(0).permutation(keep)
    for chunk in np.array_split(order, max(1, len(order) // 40)):
        for name in families:
            idx = chunk[family[chunk] == name]
            if idx.size:
                ax.scatter(coords[idx, 0], coords[idx, 1], marker=FAMILY_MARKERS[name], s=POINT_SIZE * MARKER_SCALE.get(FAMILY_MARKERS[name], 1.0), alpha=0.85,
                           c=[CLASS_COLORS[c] for c in y[idx]], edgecolors='white', linewidths=0.3)


def add_legend(fig, class_names, families):
    """One row: color patches = classes, grey markers = contexts."""
    classes = [Patch(color=CLASS_COLORS[i], label=name.capitalize()) for i, name in enumerate(class_names)]
    gap = [Line2D([], [], linestyle='', label=' ')]  # separates the two groups
    shapes = [Line2D([], [], linestyle='', marker=FAMILY_MARKERS[name], markersize=10 * MARKER_SCALE.get(FAMILY_MARKERS[name], 1.0) ** 0.5,
                     color='#666666', label=name)
              for name in families]
    handles = classes + gap + shapes
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.955), ncol=len(handles), frameon=False,
               fontsize=LEGEND_FONT, handlelength=1.3, handletextpad=0.4, columnspacing=0.9)


def save(fig, out_dir, stem, formats=('png', 'pdf')):
    os.makedirs(out_dir, exist_ok=True)
    for ext in formats:
        fig.savefig(os.path.join(out_dir, f'{stem}.{ext}'), dpi=300, bbox_inches='tight')
    logging.info(f'  wrote {os.path.join(out_dir, stem)}' + ' / '.join(f'.{ext}' for ext in formats))
    if IN_NOTEBOOK:
        plt.show()
    plt.close(fig)


def plot_models(coords, y, family, class_names, families, out_dir, stem):
    """One PNG per head with the graphs of the contexts `families`, without a legend (save_legends)."""
    for kind in coords:
        fig, ax = plt.subplots(figsize=(PANEL_WIDTH, FIG_HEIGHT))
        scatter(ax, coords[kind], y, family, families)
        ax.margins(0.05)
        # background grid without ticks: t-SNE coordinates have no meaning
        ax.set_xticks(np.linspace(*ax.get_xlim(), GRID_X + 2)[1:-1])
        ax.set_yticks(np.linspace(*ax.get_ylim(), GRID_Y + 2)[1:-1])
        ax.tick_params(length=0, labelleft=False, labelbottom=False)
        ax.grid(True, linewidth=0.8, alpha=0.4)
        ax.set_axisbelow(True)
        fig.tight_layout()
        save(fig, out_dir, f'{FILE_NAMES[kind]}_{stem}', formats=('png',))


def save_legends(class_names, families, out_dir, suffix=''):
    """The legend alone: legend_all.png, legend_seen.png and legend_unseen.png."""
    groups = {'all': families}
    if set(UNSEEN_FAMILIES) <= set(families):
        groups.update(seen=SEEN_FAMILIES, unseen=UNSEEN_FAMILIES)
    for group, members in groups.items():
        fig = plt.figure(figsize=(PANEL_WIDTH, FIG_HEIGHT))
        add_legend(fig, class_names, members)
        save(fig, out_dir, f'legend_{group}{suffix}', formats=('png',))


# main
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--ranw_refs', type=int, default=RANW_REFS)
    parser.add_argument('--split', choices=['train', 'val', 'test'], default=SPLIT)
    parser.add_argument('--perplexity', type=float, default=PERPLEXITY)
    parser.add_argument('--tsne_seed', type=int, default=TSNE_SEED)
    parser.add_argument('--dataset_path', default=DATASET_PATH)
    parser.add_argument('--out_dir', default=os.path.join(RESULT_ROOT, 'tsne'))
    parser.add_argument('--no_check', action='store_true', help='skip the comparison with the saved accuracies')
    args, _unknown = parser.parse_known_args()  # a Jupyter kernel passes its own arguments
    return args


def main():
    logging.basicConfig(format='%(message)s', level=logging.INFO, force=True)
    cli = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataset = load_dataset(cli.dataset_path)
    graphs = dataset[cli.split]
    class_names = dataset['core_classes']
    y = np.array([int(g.y) for g in graphs])
    family = np.array([dataset['family_names'][int(g.context_family_id)] for g in graphs])
    families = [f for f in dataset['family_names'] if f in set(family)]
    logging.info(f'{cli.split} split: {len(graphs)} graphs, contexts {families}, device {device}')

    dirs = run_dirs(cli.ranw_refs)
    both = sorted(available_seeds(dirs['mlp']) & available_seeds(dirs['ranw']))
    seeds = both if cli.seeds is None else cli.seeds
    missing = [s for s in seeds if s not in both]
    if not seeds or missing:
        raise FileNotFoundError(f'no checkpoint + config for seeds {missing or "(any)"} in both {dirs["mlp"]} and '
                                f'{dirs["ranw"]} (available: {both})')

    suffix = ('' if cli.split == 'test' else f'_{cli.split}') + ('' if cli.ranw_refs == 64 else f'_refs{cli.ranw_refs}')
    save_legends(class_names, families, cli.out_dir, suffix)
    for seed in seeds:
        logging.info(f'--- seed {seed}')
        coords = {}
        for kind, run_dir in dirs.items():
            model, args = restore_model(kind, run_dir, seed, dataset['input_dim'], dataset['output_dim'], device)
            if not cli.no_check:
                check_against_saved(kind, run_dir, model, args, dataset, seed, device)
            vectors = embed(model, graphs, args.batch_size, device)
            logging.info(f'  {DISPLAY_NAMES[kind]}: embeddings {vectors.shape} -> t-SNE')
            coords[kind] = tsne_2d(vectors, cli.perplexity, cli.tsne_seed)
        plot_models(coords, y, family, class_names, families, cli.out_dir, f'seed{seed}_all{suffix}')
        if cli.split == 'test':  # only the test split has both kinds of context
            for group, members in (('seen', SEEN_FAMILIES), ('unseen', UNSEEN_FAMILIES)):
                plot_models(coords, y, family, class_names, members, cli.out_dir, f'seed{seed}_{group}{suffix}')


if __name__ == '__main__':
    main()
