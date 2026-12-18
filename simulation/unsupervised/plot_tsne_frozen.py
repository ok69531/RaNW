"""Trains RaNW-MLP and RaNW on the frozen GAE encoder with their tuned hyperparameters (tuning.py) and draws the t-SNE figures of
simulation/plot_tsne.py for them. A seed that is already trained is only redrawn.

    python -m simulation.unsupervised.plot_tsne_frozen [--seeds 0 1] [--retrain]

Output, in simulation/unsupervised/output/:
    best_runs/{ranw,mlp}/   checkpoints/seed{S}.pt, configs/seed{S}.json, training_logs/, raw_results.csv, summary.csv
    tsne/                   {mlp,ranw}_seed{S}_{all,seen,unseen}.png, legend_{all,seen,unseen}.png
                            seed{S}_embeddings.pt    z of both models and u = f_psi(z) of RaNW, with metadata
"""

# %%
import argparse
import json
import logging
import os
import sys
import time

# the repository root must be on sys.path, but not this folder (its model.py would hide the package `model`)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
sys.path[:] = [_REPO_ROOT] + [p for p in sys.path if os.path.abspath(p or '.') not in (_THIS_DIR, _REPO_ROOT)]

import simulation  # noqa: F401, E402  (graph_tool before torch, see simulation/main.py)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from simulation import plot_tsne as base  # noqa: E402  (the figures)
from simulation.config import SimConfig  # noqa: E402
from simulation.experiments.context_swap import _merge_raw_rows, evaluate_context_swap, summarize  # noqa: E402
from simulation.unsupervised.tuning import build_model, make_adapter, sha256, train_combination  # noqa: E402

SEEDS = list(range(10))
OUTPUT = os.path.join(_THIS_DIR, 'output')
KINDS = {'mlp': 'mlp', 'ranw': 'ranw'}  # name in plot_tsne.py -> name in tuning.py, in drawing order


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--tuning_dir', default=os.path.join(OUTPUT, 'tuning'))
    parser.add_argument('--run_dir', default=os.path.join(OUTPUT, 'best_runs'))
    parser.add_argument('--out_dir', default=os.path.join(OUTPUT, 'tsne'))
    parser.add_argument('--retrain', action='store_true', help='train the seeds again even if they are stored')
    args, _unknown = parser.parse_known_args()  # a Jupyter kernel passes its own arguments
    return args


def selected_settings(tuning_dir, kind):
    """The tuned model arguments, the width of f_phi and the encoder checkpoint."""
    with open(os.path.join(tuning_dir, kind, 'best_config.json')) as f:
        best = json.load(f)
    hparams = best['model_args']
    return {'model_hparams': hparams,
            'selector_hidden_dim': best['searched'].get('selector_hidden_dim', hparams['hidden_dim']),
            'encoder': best['encoder']}


def is_stored(run_dir, seed):
    results = os.path.join(run_dir, 'raw_results.csv')
    return (os.path.exists(os.path.join(run_dir, 'checkpoints', f'seed{seed}.pt'))
            and os.path.exists(os.path.join(run_dir, 'configs', f'seed{seed}.json'))
            and os.path.exists(results) and seed in set(pd.read_csv(results)['seed']))


def train_seed(kind, settings, seed, dataset, run_dir, device):
    """Trains one model with one seed and saves it with its test metrics."""
    for sub in ('checkpoints', 'configs', 'training_logs'):
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    hparams = settings['model_hparams']
    run_args = argparse.Namespace(seed=seed, encoder=os.path.join(_REPO_ROOT, settings['encoder']['path']))
    start = time.time()
    out = train_combination(kind, hparams, {'hidden_dim': settings['selector_hidden_dim']}, dataset, run_args, device,
                            os.path.join(run_dir, 'training_logs', f'seed{seed}.csv'))
    adapter = make_adapter(kind, SimConfig(batch_size=hparams['batch_size']), out['model'], out['reference_loader'], device)
    metrics, _ = evaluate_context_swap(adapter.evaluate_graphs(dataset['test'], batch_size=hparams['batch_size']))

    torch.save({'model': kind, 'seed': seed, 'state_dicts': {'model': {k: v.cpu() for k, v in out['model'].state_dict().items()}}},
               os.path.join(run_dir, 'checkpoints', f'seed{seed}.pt'))
    with open(os.path.join(run_dir, 'configs', f'seed{seed}.json'), 'w') as f:
        json.dump({**settings, 'best_epoch': out['best_epoch'], 'validation': out['metrics'], 'freeze_check': out['check']}, f, indent=2)
    row = {'seed': seed, 'model': f'{kind} (frozen GAE)',
           'num_reference_graphs': hparams['num_reference_graphs'] if kind == 'ranw' else 'n/a',
           **metrics, 'elapsed_sec': time.time() - start}
    raw_path = os.path.join(run_dir, 'raw_results.csv')
    raw = _merge_raw_rows(raw_path, pd.DataFrame([row]))
    raw.to_csv(raw_path, index=False)
    summarize(raw).to_csv(os.path.join(run_dir, 'summary.csv'), index=False)
    logging.info(f'  trained {kind} seed {seed}: seen AUC {metrics["seen_interpretation_auc"]:.4f} acc {metrics["seen_accuracy"]:.4f} | '
                 f'unseen AUC {metrics["unseen_interpretation_auc"]:.4f} acc {metrics["unseen_accuracy"]:.4f} ({row["elapsed_sec"]:.0f}s)')


def restore_model(kind, run_dir, seed, input_dim, output_dim, device):
    """The saved model of one seed."""
    with open(os.path.join(run_dir, 'configs', f'seed{seed}.json')) as f:
        config = json.load(f)
    model, args = build_model(kind, config['model_hparams'], {'hidden_dim': config['selector_hidden_dim']}, input_dim,
                              output_dim, os.path.join(_REPO_ROOT, config['encoder']['path']), device)
    ckpt = torch.load(os.path.join(run_dir, 'checkpoints', f'seed{seed}.pt'), map_location='cpu')
    model.load_state_dict(ckpt['state_dicts']['model'], strict=True)
    return model.eval(), args


def stale_reason(settings, run_dir, seed):
    """Why the stored run of `seed` does not belong to the current tuning result, or None."""
    with open(os.path.join(run_dir, 'configs', f'seed{seed}.json')) as f:
        stored = json.load(f)
    differs = [k for k in ('model_hparams', 'selector_hidden_dim') if stored[k] != settings[k]]
    if stored['encoder']['sha256'] != settings['encoder']['sha256']:
        differs.append('encoder checkpoint')
    return ', '.join(differs) or None


@torch.no_grad()
def metric_mapped(model, z, device):
    """u = f_psi(z) for the (N, d) array z."""
    model.eval()
    return model.kernel.project(torch.from_numpy(z).to(device)).cpu().numpy()


def main():
    logging.basicConfig(format='%(message)s', level=logging.INFO, force=True)
    cli = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    missing = [k for k in KINDS.values() if not os.path.exists(os.path.join(cli.tuning_dir, k, 'best_config.json'))]
    if missing:
        logging.info(f'no tuning result for {missing} in {cli.tuning_dir}: run simulation.unsupervised.tuning first')
        return
    settings = {k: selected_settings(cli.tuning_dir, k) for k in KINDS.values()}
    for kind, s in settings.items():
        if sha256(os.path.join(_REPO_ROOT, s['encoder']['path'])) != s['encoder']['sha256']:
            logging.info(f'{kind}: the encoder checkpoint changed since the tuning ({s["encoder"]["path"]}): tune again first')
            return

    dataset = base.load_dataset(base.DATASET_PATH)
    graphs = dataset['test']
    class_names = dataset['core_classes']
    y = np.array([int(g.y) for g in graphs])
    family = np.array([dataset['family_names'][int(g.context_family_id)] for g in graphs])
    families = [f for f in dataset['family_names'] if f in set(family)]

    base.save_legends(class_names, families, cli.out_dir)
    for seed in cli.seeds:
        logging.info(f'--- seed {seed}')
        coords, embeddings = {}, {}
        for key, kind in KINDS.items():
            run_dir = os.path.join(cli.run_dir, kind)
            if cli.retrain or not is_stored(run_dir, seed):
                train_seed(kind, settings[kind], seed, dataset, run_dir, device)
            elif stale_reason(settings[kind], run_dir, seed):
                logging.info(f'{kind} seed {seed} is stored with another {stale_reason(settings[kind], run_dir, seed)} than the '
                             f'current tuning result: run with --retrain, or another --run_dir')
                return
            model, args = restore_model(kind, run_dir, seed, dataset['input_dim'], dataset['output_dim'], device)
            base.check_against_saved(key, run_dir, model, args, dataset, seed, device)
            embeddings[key] = base.embed(model, graphs, args.batch_size, device)
            coords[key] = base.tsne_2d(embeddings[key], base.PERPLEXITY, base.TSNE_SEED)
            if kind == 'ranw':
                mapped = metric_mapped(model, embeddings[key], device)

        for group, members in (('all', families), ('seen', base.SEEN_FAMILIES), ('unseen', base.UNSEEN_FAMILIES)):
            base.plot_models(coords, y, family, class_names, members, cli.out_dir, f'seed{seed}_{group}')

        torch.save({'mlp_subgraph_embedding': torch.from_numpy(embeddings['mlp']),
                    'ranw_subgraph_embedding': torch.from_numpy(embeddings['ranw']),
                    'ranw_metric_mapped_embedding': torch.from_numpy(mapped),
                    'y': torch.from_numpy(y), 'context_family': torch.tensor([int(g.context_family_id) for g in graphs]),
                    'pair_id': torch.tensor([int(g.pair_id) for g in graphs]),
                    'is_seen': torch.tensor([int(g.is_seen) for g in graphs]),
                    'graph_index': torch.arange(len(graphs)),  # graph i is dataset['test'][graph_index[i]]
                    'seed': seed, 'class_names': class_names, 'family_names': dataset['family_names']},
                   os.path.join(cli.out_dir, f'seed{seed}_embeddings.pt'))

    for kind in KINDS.values():
        raw = pd.read_csv(os.path.join(cli.run_dir, kind, 'raw_results.csv'))
        logging.info(f'{kind} over {len(raw)} seed(s): ' + ', '.join(
            f'{c} {raw[c].mean():.4f}+-{raw[c].std():.4f}' for c in
            ('seen_interpretation_auc', 'seen_recall_at_k', 'seen_accuracy',
             'unseen_interpretation_auc', 'unseen_recall_at_k', 'unseen_accuracy')))


if __name__ == '__main__':
    main()
