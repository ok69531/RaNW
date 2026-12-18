"""Odds of the true class by background and rationale class, for four saved models:

    End-to-end MLP   simulation/output/context_swap/ranw_mlp/
    End-to-end NW    simulation/output/context_swap/ranw/refs_{K}/
    Frozen MLP       simulation/unsupervised/output/best_runs/mlp/     (frozen GAE encoder)
    Frozen NW        simulation/unsupervised/output/best_runs/ranw/    (frozen GAE encoder)

For every Seen test graph G_i the probability p_iy of its true class is computed with the model's own prediction head; the NW
heads use the evaluation references of their run (`make_reference_loader`). The background only groups the results.

    odds_i = p_iy / (1 - p_iy),   LogOdds_i = log p_iy - log(1 - p_iy)

For every (class c, background b) cell the mean LogOdds O_cb, odds, probability, accuracy, interpretation AUC and Recall@k are
reported, and as a summary (SD = population standard deviation)

    D_class   = 1/3 sum_b SD_c(O_cb)     spread of the classes within a background
    D_context = 1/3 sum_c SD_b(O_cb)     change of a class across backgrounds

Every metric is computed per seed and reported as mean +- std over the seeds that all four models have. The results are
printed; files are written only with --figure / --figure_odds.

    python simulation/analyze_odds.py [--seeds 0 1 2] [--ranw_refs 64] [--per_seed] [--device cpu] [--figure PATH] [--figure_odds PATH]
"""

import argparse
import json
import os
import sys
import warnings

# the repository root must be on sys.path, but not this folder (its modules would hide others)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, '..'))
sys.path[:] = [_REPO_ROOT] + [p for p in sys.path if os.path.abspath(p or '.') not in (_THIS_DIR, _REPO_ROOT)]

import simulation  # noqa: F401, E402  (graph_tool before torch, see simulation/main.py)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from simulation import plot_tsne as base  # noqa: E402  (load_dataset, SEEN_FAMILIES)
from simulation.metrics.consistent_recall import topk_core_edge_ids  # noqa: E402
from simulation.ranw_restore import build_model_args, embed_graphs, read_state_dict  # noqa: E402
from simulation.ranw_restore import restore_model as restore_e2e_ranw  # noqa: E402
from simulation.unsupervised import plot_tsne_frozen as frozen  # noqa: E402  (restore_model of the frozen runs)

from model.mlp_model import XGNNMLP  # noqa: E402
from model.ranw_model import make_reference_loader  # noqa: E402

warnings.filterwarnings('ignore', message='A NumPy version')

# settings
RANW_REFS = 64  # reference count K of the end-to-end NW run
SD_DDOF = 0  # population SD (0) or sample SD (1)
LOGODDS_CLIP = 700.0  # cap of the exponent
SIM_OUT = os.path.join(_REPO_ROOT, 'simulation', 'output', 'context_swap')
FROZEN_OUT = os.path.join(_REPO_ROOT, 'simulation', 'unsupervised', 'output', 'best_runs')

# key -> (label, head, run directory); the order of the summary table
MODELS = {
    'e2e_mlp': ('E2E MLP', 'mlp', os.path.join(SIM_OUT, 'ranw_mlp')),
    'e2e_ranw': ('E2E NW', 'ranw', os.path.join(SIM_OUT, 'ranw', f'refs_{RANW_REFS}')),
    'frz_mlp': ('Frozen MLP', 'mlp', os.path.join(FROZEN_OUT, 'mlp')),
    'frz_ranw': ('Frozen NW', 'ranw', os.path.join(FROZEN_OUT, 'ranw')),
}
TITLES = {'e2e_mlp': 'End-to-end MLP', 'e2e_ranw': 'End-to-end NW', 'frz_mlp': 'Frozen encoder MLP', 'frz_ranw': 'Frozen encoder NW'}

# (key, title, format, per-cell field): the 3 x 3 tables printed for every model
TABLES = [('logodds', 'Mean Log-Odds', '{:.3f}'), ('odds', 'Mean Odds', '{:.3f}'),
          ('prob', 'Mean True-Class Prediction Probability', '{:.3f}'), ('acc', 'Classification Accuracy', '{:.3f}'),
          ('auc', 'Interpretation AUC', '{:.3f}'), ('recall', 'Recall@k', '{:.3f}')]


def seeds_with_files(run_dir):
    """Seeds that have both checkpoints/seed{S}.pt and configs/seed{S}.json in `run_dir`."""
    found = set()
    ckpt_dir = os.path.join(run_dir, 'checkpoints')
    if os.path.isdir(ckpt_dir):
        for name in os.listdir(ckpt_dir):
            if name.startswith('seed') and name.endswith('.pt') and name[4:-3].isdigit():
                seed = int(name[4:-3])
                if os.path.exists(os.path.join(run_dir, 'configs', f'seed{seed}.json')):
                    found.add(seed)
    return found


# restoring the saved models
def restore_e2e_mlp(seed, run_dir, input_dim, output_dim, device):
    """The saved RaNW-MLP of `seed`."""
    with open(os.path.join(run_dir, 'configs', f'seed{seed}.json')) as f:
        args = build_model_args(json.load(f)['model_hparams'])
    state, _ = read_state_dict(os.path.join(run_dir, 'checkpoints', f'seed{seed}.pt'))
    model = XGNNMLP(input_dim, output_dim, args)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), args


def restore(key, seed, dataset, device):
    """(model in eval mode, args) of one of the four models for `seed`; raises if a file is missing."""
    _, head, run_dir = MODELS[key]
    input_dim, output_dim = dataset['input_dim'], dataset['output_dim']
    if key == 'e2e_mlp':
        return restore_e2e_mlp(seed, run_dir, input_dim, output_dim, device)
    if key == 'e2e_ranw':
        model, args, _detail = restore_e2e_ranw(seed, os.path.join(run_dir, 'checkpoints'), os.path.join(run_dir, 'configs'),
                                              input_dim, output_dim, device)
        return model, args
    return frozen.restore_model(head, run_dir, seed, input_dim, output_dim, device)


# predictions
@torch.no_grad()
def predict_log_probs(key, model, args, seed, graphs, dataset, device, notes):
    """(N, C) log class probabilities from the model's own head and the edge-score records of the graphs. `notes` collects
    (ok, text) verification lines."""
    head = MODELS[key][1]
    z_or_u, records = embed_graphs(model, graphs, device, args.batch_size)  # XGNNMLP.embed: z; XGNNNW.embed: u = f_psi(z)
    model.eval()
    if head == 'mlp':
        log_p = F.log_softmax(model.classifier(z_or_u), dim=-1)
    else:
        # the evaluation references of the run
        loader = make_reference_loader(dataset['train'], args, seed)
        used = loader.dataset
        ok = used is dataset['train'] or getattr(used, 'dataset', None) is dataset['train']
        notes.append((ok, f'{MODELS[key][0]} seed {seed}: reference graphs are a subset of the training split ({len(loader.dataset)} graphs)'))
        with model.reference_graphs(loader, device):
            u_ref, y_ref = model._eval_refs
            log_p = model.kernel.log_probs(z_or_u, u_ref, y_ref, model.num_classes)
            # comparison with the model's own forward pass
            n = min(64, len(graphs))
            p_model = torch.cat([model.forward_pass(b.to(device), training=False)[1].cpu()
                                 for b in DataLoader(graphs[:n], batch_size=args.batch_size, shuffle=False)])
            diff = float((p_model.double() - log_p[:n].double().exp().cpu()).abs().max())
            notes.append((diff <= 1e-4, f'{MODELS[key][0]} seed {seed}: log-probs vs forward_pass p_hat, max |diff| = {diff:.1e}'))
    return log_p.double().cpu().numpy(), records


def true_class_log_odds(log_p, y):
    """(log p_iy, log(1 - p_iy), LogOdds_i) from the log-probabilities."""
    n, c = log_p.shape
    lp_true = log_p[np.arange(n), y]
    others = np.where(np.arange(c)[None, :] == y[:, None], -np.inf, log_p)
    log_1mp = torch.logsumexp(torch.from_numpy(others), dim=1).numpy()   # log(sum_{c != y} p_ic) = log(1 - p_iy)
    return lp_true, log_1mp, lp_true - log_1mp


# metrics
def per_graph_metrics(log_p, records, y):
    lp_true, _, logodds = true_class_log_odds(log_p, y)
    k_hit = []
    aucs = []
    for rec in records:
        top, k = topk_core_edge_ids(rec)  # Recall@k
        k_hit.append(len(top) / k)
        is_core = rec['is_core']
        aucs.append(roc_auc_score(is_core, rec['scores']) if 0 < is_core.sum() < len(is_core) else np.nan)  # interpretation_auc
    return {'logodds': logodds, 'odds': np.exp(np.minimum(logodds, LOGODDS_CLIP)), 'prob': np.exp(lp_true),
            'acc': (log_p.argmax(axis=1) == y).astype(float), 'auc': np.array(aucs), 'recall': np.array(k_hit)}


def cell_tables(metrics, y, bg, num_classes, num_bg):
    """Dict field -> (num_bg, num_classes) array of the cell means (rows = background, columns = rationale class)."""
    out = {k: np.full((num_bg, num_classes), np.nan) for k in list(metrics) + ['n']}
    for b in range(num_bg):
        for c in range(num_classes):
            m = (y == c) & (bg == b)
            out['n'][b, c] = m.sum()
            if m.any():
                for k, v in metrics.items():
                    out[k][b, c] = np.nanmean(v[m]) if np.isfinite(v[m]).any() else np.nan
    return out


def summarize(cells, metrics):
    o = cells['logodds']                                           # O_cb, rows b, columns c
    return {'logodds': float(np.mean(metrics['logodds'])),
            'D_class': float(np.mean(np.std(o, axis=1, ddof=SD_DDOF))),      # SD over c, then mean over b
            'D_context': float(np.mean(np.std(o, axis=0, ddof=SD_DDOF))),    # SD over b, then mean over c
            'acc': float(np.mean(metrics['acc'])), 'auc': float(np.nanmean(metrics['auc'])), 'recall': float(np.mean(metrics['recall']))}


def check_saved(key, seed, summary, notes):
    """Compares the restored model with the saved Seen accuracy / AUC / Recall@k of its run."""
    label, _, run_dir = MODELS[key]
    path = os.path.join(run_dir, 'raw_results.csv')
    if not os.path.exists(path):
        notes.append((False, f'{label} seed {seed}: {path} not found, not compared with the saved results'))
        return
    saved = pd.read_csv(path).set_index('seed')
    if seed not in saved.index:
        notes.append((False, f'{label} seed {seed}: no row in {path}, not compared with the saved results'))
        return
    row = saved.loc[seed]
    d_acc = abs(summary['acc'] - float(row['seen_accuracy']))
    d_auc = abs(summary['auc'] - float(row['seen_interpretation_auc']))
    d_rec = abs(summary['recall'] - float(row['seen_recall_at_k']))
    ok = d_acc <= 0.01 and d_auc <= 1e-2 and d_rec <= 1e-2  # tolerance for another device
    notes.append((ok, f'{label} seed {seed}: vs saved raw_results.csv  |dAcc| {d_acc:.4f}  |dAUC| {d_auc:.4f}  |dRecall@k| {d_rec:.4f}'))


# printing
def mean_std(values):
    v = np.asarray(values, dtype=float)
    return np.nanmean(v, axis=0), (np.nanstd(v, axis=0, ddof=1) if len(v) > 1 else np.full(v.shape[1:], np.nan))


def fmt(mean, std, spec):
    if not np.isfinite(mean):
        return 'n/a'
    return spec.format(mean) + (' ± ' + spec.format(std) if np.isfinite(std) else '')


def print_table(title, mean, std, row_names, col_names, spec, n_seeds):
    print(f'\n=== {title} (mean ± std over {n_seeds} seeds) ===' if std is not None else f'\n=== {title} ===')
    rows = [[fmt(mean[i, j], std[i, j], spec) if std is not None else spec.format(mean[i, j]) for j in range(len(col_names))]
            for i in range(len(row_names))]
    width = max(18, 2 + max(len(c) for cells in rows for c in cells))
    print(f'{"Background":<12}' + ''.join(f'{c:>{width}}' for c in col_names))
    for r, cells in zip(row_names, rows):
        print(f'{r:<12}' + ''.join(f'{c:>{width}}' for c in cells))


def compact(x):
    """Short cell text of an odds: 0.35, 22.4, 167, 62.5k."""
    if x >= 1e4:
        return f'{x / 1e3:.1f}k'
    return f'{x:.2f}' if x < 10 else (f'{x:.1f}' if x < 100 else f'{x:.0f}')


def save_heatmap(path, tables, row_names, col_names, odds=False):
    """2 x 2 heatmaps (one per model) of the mean log-odds, or of the odds with `odds`, with a shared color scale centered at p = 0.5.
    `tables`: key -> (mean, std), each (num_bg, num_classes)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    ink, ink2 = '#0b0b0b', '#52514e'
    cmap = LinearSegmentedColormap.from_list('logodds', ['#ec4647', '#efefef', '#257de0'])
    values = np.concatenate([m.ravel() for m, _ in tables.values()])
    values = np.log10(values) if odds else values
    lo, hi = min(-1.0, np.floor(np.nanmin(values))), max(1.0, np.ceil(np.nanmax(values)))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=lo, vmax=hi)
    with plt.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 7.5,
                         'pdf.fonttype': 42, 'text.color': ink}):
        fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.5), layout='constrained')
        for ax, key in zip(axes.ravel(), ['e2e_mlp', 'e2e_ranw', 'frz_mlp', 'frz_ranw']):
            mean, std = tables[key]
            im = ax.pcolormesh(np.log10(mean) if odds else mean, cmap=cmap, norm=norm, edgecolors='white', linewidth=1.5)
            ax.invert_yaxis()
            for (i, j), m in np.ndenumerate(mean):
                ax.text(j + 0.5, i + 0.40, compact(m) if odds else f'{m:.2f}'.replace('-', '−'), ha='center', va='center', fontsize=8.5, fontweight='bold')
                ax.text(j + 0.5, i + 0.72, '± ' + (compact(std[i, j]) if odds else f'{std[i, j]:.2f}'), ha='center', va='center', fontsize=6.5)
            ax.set_xticks(np.arange(len(col_names)) + 0.5, col_names)
            ax.set_yticks(np.arange(len(row_names)) + 0.5, row_names)
            ax.xaxis.tick_top()
            ax.tick_params(length=0, pad=2, labelcolor=ink2)
            ax.spines[:].set_visible(False)
            ax.set_title(TITLES[key], fontsize=8, fontweight='bold', pad=4)
        bar = fig.colorbar(im, ax=axes, location='bottom', fraction=0.035, pad=0.02, aspect=45)
        ticks = list(range(int(lo), int(hi) + 1)) if odds else [lo, 0, hi]
        bar.set_ticks(ticks, labels=[f'$10^{{{t}}}$' if odds and t else '1' if odds else f'{t:.0f}'.replace('-', '−') for t in ticks])
        bar.ax.minorticks_off()
        bar.ax.tick_params(length=0, pad=2, labelsize=6.5, labelcolor=ink2)
        bar.outline.set_visible(False)
        bar.set_label('Mean odds of the true class (log color scale)' if odds else 'Mean log-odds of the true class', fontsize=7, color=ink2, labelpad=1)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        for ext in ('pdf', 'png'):
            fig.savefig(f'{path}.{ext}', dpi=300, facecolor='white')
            print(f'figure: {os.path.abspath(path)}.{ext}')
        plt.close(fig)


# main
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', default=None, help='default: every seed that all four models have')
    parser.add_argument('--ranw_refs', type=int, default=RANW_REFS, help='end-to-end NW run: ranw/refs_{K}')
    parser.add_argument('--dataset_path', default=None, help='default: the cached dataset of simulation/output/datasets')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--per_seed', action='store_true', help='also print the summary of every seed')
    parser.add_argument('--figure', default=None, metavar='PATH', help='also save the mean ± std log-odds heatmaps as PATH.pdf and PATH.png')
    parser.add_argument('--figure_odds', default=None, metavar='PATH', help='the same heatmaps for the mean odds (no log)')
    args, _unknown = parser.parse_known_args()
    return args


def main():
    cli = parse_args()
    MODELS['e2e_ranw'] = (MODELS['e2e_ranw'][0], 'ranw', os.path.join(SIM_OUT, 'ranw', f'refs_{cli.ranw_refs}'))
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if cli.device == 'auto' else cli.device)

    # the Seen test graphs
    dataset = base.load_dataset(cli.dataset_path)
    class_names = [str(n).capitalize() for n in dataset['core_classes']]
    families = list(dataset['family_names'])
    seen = [g for g in dataset['test'] if int(g.is_seen) == 1]
    y = np.array([int(g.y) for g in seen])
    bg_names = list(base.SEEN_FAMILIES)
    bg = np.array([bg_names.index(families[int(g.context_family_id)]) for g in seen])
    keys = [(int(g.pair_id), int(g.context_id)) for g in seen]
    notes = []                                                       # (ok, text) verification lines
    notes.append((len(set(keys)) == len(keys), f'{len(seen)} Seen test graphs, all (pair_id, context_id) distinct'))
    notes.append((all(int(g.context_id) == int(g.context_family_id) for g in seen),
                  'context_id == context_family_id for every Seen test graph'))
    notes.append((set(bg_names) == {families[int(g.context_family_id)] for g in seen},
                  f'backgrounds of the Seen test graphs = {bg_names} (dataset family_names {families})'))
    notes.append((int(y.min()) == 0 and int(y.max()) == len(class_names) - 1,
                  f'label y -> rationale class: ' + ', '.join(f'{i}={n}' for i, n in enumerate(class_names))))
    notes.append((len({int(g.pair_id) for g in seen} & {int(g.pair_id) for g in dataset['train']}) == 0,
                  'no Seen test pair_id appears in the training split (the references are training graphs)'))
    print(f'device {device} | test graphs {len(seen)} (Seen: {", ".join(bg_names)}) | classes {", ".join(class_names)}')

    # seeds
    available = {k: seeds_with_files(MODELS[k][2]) for k in MODELS}
    for k in MODELS:
        print(f'{MODELS[k][0]:<11} checkpoints+configs for seeds {sorted(available[k])}  ({MODELS[k][2]})')
    common = sorted(set.intersection(*available.values()))
    if cli.seeds is not None:
        missing = [s for s in cli.seeds if s not in common]
        if missing:
            print(f'requested seeds {missing} are not available for all four models and are skipped (nothing is retrained)')
        common = [s for s in cli.seeds if s in common]
    if not common:
        print('no seed has a checkpoint and a config for all four models: nothing to analyse (nothing is retrained)')
        return

    # restore, predict, metrics
    results = {k: {} for k in MODELS}
    for seed in common:
        for key in MODELS:
            label, head, run_dir = MODELS[key]
            try:
                model, args = restore(key, seed, dataset, device)
                log_p, records = predict_log_probs(key, model, args, seed, seen, dataset, device, notes)
            except Exception as e:  # noqa: BLE001 -- the seed is left out for all models
                print(f'[skip] {label} seed {seed}: {type(e).__name__}: {e}')
                continue
            if [(r['pair_id'], r['context_id']) for r in records] != keys:
                print(f'[skip] {label} seed {seed}: the evaluated graphs are not the Seen test graphs in the common order')
                continue
            metrics = per_graph_metrics(log_p, records, y)
            cells = cell_tables(metrics, y, bg, len(class_names), len(bg_names))
            summary = summarize(cells, metrics)
            check_saved(key, seed, summary, notes)
            results[key][seed] = {'cells': cells, 'summary': summary}
    seeds = [s for s in common if all(s in results[k] for k in MODELS)]
    if not seeds:
        print('no seed could be evaluated for all four models')
        return
    notes.append((True, f'the four models are compared on the same {len(seen)} test graphs and {len(seeds)} common seeds: {seeds}'))
    n_seeds = len(seeds)

    # tables per model
    for key in MODELS:
        stacked = {f: np.stack([results[key][s]['cells'][f] for s in seeds]) for f in results[key][seeds[0]]['cells']}
        for field, title, spec in TABLES:
            mean, std = mean_std(stacked[field])
            print_table(f'{TITLES[key]}: {title}', mean, std, bg_names, class_names, spec, n_seeds)
        print_table(f'{TITLES[key]}: Number of Samples', stacked['n'][0], None, bg_names, class_names, '{:.0f}', n_seeds)

    # summary
    print(f'\n=== Summary (mean ± std over {n_seeds} seeds; Seen test graphs; SD ddof = {SD_DDOF}) ===')
    cols = [('logodds', 'Mean LogOdds'), ('D_class', 'D_class'), ('D_context', 'D_context'), ('acc', 'Acc'), ('auc', 'AUC'), ('recall', 'Recall@k')]
    print(f'{"Model":<12}' + ''.join(f'{name:>18}' for _, name in cols))
    for key in MODELS:
        cells = []
        for field, _ in cols:
            vals = np.array([[results[key][s]['summary'][field]] for s in seeds])
            m, sd = mean_std(vals)
            cells.append(fmt(float(m[0]), float(sd[0]), '{:.3f}'))
        print(f'{MODELS[key][0]:<12}' + ''.join(f'{c:>18}' for c in cells))
    if cli.per_seed:
        print('\n=== Summary per seed ===')
        print(f'{"Model":<12}{"seed":>5}' + ''.join(f'{name:>14}' for _, name in cols))
        for key in MODELS:
            for s in seeds:
                print(f'{MODELS[key][0]:<12}{s:>5}' + ''.join(f'{results[key][s]["summary"][f]:>14.3f}' for f, _ in cols))

    for path, field in [(cli.figure, 'logodds'), (cli.figure_odds, 'odds')]:
        if path:
            print()
            save_heatmap(path, {k: mean_std(np.stack([results[k][s]['cells'][field] for s in seeds])) for k in MODELS},
                         bg_names, class_names, odds=field == 'odds')

    # verification
    bad = [text for ok, text in notes if not ok]
    print(f'\n=== Verification: {len(notes) - len(bad)} of {len(notes)} checks passed ===')
    for ok, text in notes:
        if not ok or cli.per_seed:
            print(f'[{"ok" if ok else "WARN"}] {text}')
    print('Note: odds depend on the calibration of the prediction head (softmax vs smoothed kernel estimator); a high odds alone '
          'does not show class separation of the embedding or rationale identification. Read it with Acc, AUC and Recall@k.')


if __name__ == '__main__':
    main()
