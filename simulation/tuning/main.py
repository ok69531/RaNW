"""Hyperparameter tuning of one model on the context-swap simulation: random search over simulation/tuning/spaces.py, locally
(--backend local, default) or as a wandb sweep (--backend wandb, key in wandb_key.txt).

    python -m simulation.tuning --model gsat --num_trials 30
    python -m simulation.tuning --model gsat --num_trials 30 --backend wandb
    python -m simulation.tuning --model ranw --mode smoke --num_trials 2

A trial is scored by the mean validation interpretation AUC over `--num_runs` seeds (`--metric val_acc`: validation accuracy);
the test graphs are never used. `--epochs` and `--batch_size` are not tuned.

The trials are appended to simulation/tuning/results/{model}/trials.csv, and the best one is kept in best_hparams.json, which
simulation.main uses by default. --mode smoke writes to {output_root}/tuning_smoke/ instead.
"""

import argparse
import csv
import json
import logging
import os
import random
import sys
from dataclasses import replace

# the repository root
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import simulation  # noqa: F401, E402  (graph_tool before torch, see simulation/main.py)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from simulation.config import add_cli_args, from_args, resolve_device
from simulation.data import load_or_build_dataset
from simulation.tuning.hparam_overrides import apply_hparam_overrides, results_dir, MODEL_DIR_NAMES
from simulation.metrics.context_sensitivity import canonical_record
from simulation.metrics.interpretation import accuracy, interpretation_auc
from simulation.model_names import resolve_model, SUPPORTED_MODEL_ALIASES, MODEL_DIR_NAMES
from simulation.models import MODEL_REGISTRY, build_adapter
from simulation.tuning.hparam_overrides import load_best_hparams
from simulation.tuning.spaces import INHERITED_HPARAMS, SEARCH_SPACES

logging.basicConfig(format='', level=logging.INFO)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logging.info(f'Cuda Available: {torch.cuda.is_available()}, {device}')

METRICS = {'val_interp_auc': 'avg val interp auc', 'val_acc': 'avg val acc'}


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_args(parser)
    parser.add_argument('--model', type=str, default=None,
                        help=f'model to tune (one per invocation): {", ".join(SUPPORTED_MODEL_ALIASES)}')
    parser.add_argument('--backend', choices=['wandb', 'local'], default='local')
    parser.add_argument('--num_trials', type=int, default=30, help='random-search trials (wandb: agent count)')
    parser.set_defaults(num_runs=3)  # training runs per trial
    parser.add_argument('--metric', choices=list(METRICS), default='val_interp_auc')
    parser.add_argument('--mode', choices=['full', 'smoke'], default='full',
                        help='smoke: tiny data, 1 seed, 3 epochs, for a pipeline check')
    return parser


parser = get_args()
args, unknown_args = parser.parse_known_args()
if unknown_args:
    logging.info(f'Ignoring unrecognized arguments: {unknown_args}')


def evaluate_trial(cfg, model_name, dataset, overrides, seeds):
    """Trains the model with `overrides` for each seed and scores it on the validation split. Returns the means over the seeds, or None
    if no run succeeded."""
    aucs, accs = [], []
    for seed in seeds:
        adapter = build_adapter(model_name, cfg, tuned=False)  # the trial's values on top of the defaults
        apply_hparam_overrides(adapter, overrides)
        try:
            adapter.fit(dataset['train'], dataset['val'], dataset['input_dim'], dataset['output_dim'], device, seed)
            results = adapter.evaluate_graphs(dataset['val'], batch_size=cfg.batch_size)
        except Exception as e:  # a failed trial does not stop the search
            logging.warning(f'[SKIP] {model_name} seed={seed} {overrides}: {type(e).__name__}: {e}')
            continue
        auc = interpretation_auc([canonical_record(r) for r in results])
        aucs.append(np.nan if auc is None else auc)
        accs.append(accuracy(results))
        logging.info(f'  seed {seed}: val interp auc {aucs[-1]:.4f}, val acc {accs[-1]:.4f}')
    if not accs:
        return None
    return {'val_interp_auc': float(np.nanmean(aucs)), 'val_acc': float(np.mean(accs)), 'n_seeds': len(accs)}


def record_trial(out_dir, cfg, model_name, overrides, scores, metric, seeds, inherited=None):
    """Appends the trial to trials.csv and updates best_hparams.json."""
    os.makedirs(out_dir, exist_ok=True)
    row = {**overrides, **scores}
    path = os.path.join(out_dir, 'trials.csv')
    new_file = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)

    best_path = os.path.join(out_dir, 'best_hparams.json')
    best = json.load(open(best_path)) if os.path.exists(best_path) else None
    if best is None or (scores[metric], scores['val_acc']) > (best['value'], best['val_acc']):
        with open(best_path, 'w') as f:
            json.dump({'model': model_name, 'metric': metric, 'value': scores[metric], 'val_acc': scores['val_acc'],
                       'val_interp_auc': scores['val_interp_auc'], 'hparams': overrides, 'seeds': list(seeds),
                       **({'inherited_from': INHERITED_HPARAMS[model_name][0], 'inherited': inherited} if inherited else {}),
                       'epochs': cfg.epochs, 'batch_size': cfg.batch_size, 'data_seed': cfg.data_seed}, f, indent=2)
        logging.info(f'  new best {metric} = {scores[metric]:.4f} -> {best_path}')


def inherited_hparams(model_name):
    """The values taken from another model's tuned hyperparameters (spaces.INHERITED_HPARAMS)."""
    if model_name not in INHERITED_HPARAMS:
        return {}
    source, names = INHERITED_HPARAMS[model_name]
    tuned = load_best_hparams(source)
    if tuned is None:
        raise RuntimeError(f'{model_name} takes {names} from the tuned hyperparameters of {source}, which has none yet '
                           f'(tune it first: python -m simulation.tuning --model {source.lower()})')
    missing = [n for n in names if n not in tuned]
    if missing:
        raise RuntimeError(f'the tuned hyperparameters of {source} lack {missing}')
    return {n: tuned[n] for n in names}


def sample_trials(space, num_trials, seed):
    """`num_trials` distinct random configurations of `space`."""
    rng = random.Random(seed)
    size = int(np.prod([len(v) for v in space.values()]))
    seen, trials = set(), []
    while len(trials) < min(num_trials, size):
        trial = {k: rng.choice(v) for k, v in space.items()}
        key = tuple(trial.items())
        if key not in seen:
            seen.add(key)
            trials.append(trial)
    return trials


def main():
    if args.model is None:
        raise ValueError('--model is required (one model per run). Supported: ' + ', '.join(SUPPORTED_MODEL_ALIASES))
    model_name = resolve_model(args.model)
    if model_name not in MODEL_REGISTRY:
        raise RuntimeError(f'{model_name} is supported but its adapter could not be imported in this environment')
    if model_name not in SEARCH_SPACES:
        raise ValueError(f'{model_name} is not tuned (it runs with its own defaults); tunable: {", ".join(SEARCH_SPACES)}')
    space = SEARCH_SPACES[model_name]

    cfg = from_args(args)

    seeds = list(range(args.num_runs))
    if args.mode == 'smoke':
        cfg = replace(cfg, num_train_per_class=30, num_val_per_class=10, num_test_core_per_class=5, epochs=3,
                      batch_size=16, context_num_nodes=12)
        seeds = seeds[:1]
        logging.info('=== SMOKE MODE: tiny data, 1 seed, 3 epochs -- for pipeline verification only ===')
    metric = args.metric
    out_dir = (os.path.join(cfg.output_root, 'tuning_smoke', MODEL_DIR_NAMES[model_name]) if args.mode == 'smoke'
               else results_dir(model_name))
    inherited = inherited_hparams(model_name)
    dataset = load_or_build_dataset(cfg, use_cache=(args.mode != 'smoke'), log=logging.info)

    logging.info(f'Model: {model_name} | metric: {metric} (validation) | tuning seeds: {seeds} | '
                 f'epochs={cfg.epochs}, batch_size={cfg.batch_size}')
    logging.info(f'Search space: {space}')
    if inherited:
        logging.info(f'Inherited from {INHERITED_HPARAMS[model_name][0]}\'s tuned hyperparameters (fixed, not searched): {inherited}')
    logging.info(f'Output dir: {out_dir}')

    def run_trial(trial):
        overrides = {**inherited, **trial}  # the inherited values, then the searched ones
        logging.info(f'--- trial {trial}')
        scores = evaluate_trial(cfg, model_name, dataset, overrides, seeds)
        if scores is not None:
            record_trial(out_dir, cfg, model_name, overrides, scores, metric, seeds, inherited)
        return scores

    if args.backend == 'local':
        for overrides in sample_trials(space, args.num_trials, seed=cfg.data_seed):
            run_trial(overrides)
    else:
        import wandb
        wandb.login(key=open('wandb_key.txt', 'r').readline())
        sweep_configuration = {
            'method': 'random',
            'name': 'sweep',
            'metric': {'goal': 'maximize', 'name': METRICS[metric]},
            'parameters': {k: {'values': v} for k, v in space.items()},
        }
        sweep_id = wandb.sweep(sweep_configuration, project=f'xgnn-sim-{MODEL_DIR_NAMES[model_name]}')

        def wandb_trial():
            wandb.init()
            scores = run_trial({k: wandb.config[k] for k in space})
            if scores is not None:
                wandb.log({METRICS['val_interp_auc']: scores['val_interp_auc'], METRICS['val_acc']: scores['val_acc']})

        wandb.agent(sweep_id=sweep_id, function=wandb_trial, count=args.num_trials)

    best_path = os.path.join(out_dir, 'best_hparams.json')
    if os.path.exists(best_path):
        best = json.load(open(best_path))
        logging.info(f'Best {metric}: {best["value"]:.4f} (val acc {best["val_acc"]:.4f}) with {best["hparams"]}')
        if args.mode != 'smoke':
            logging.info(f'simulation.main --model {args.model} now uses these hyperparameters by default')


if __name__ == '__main__':
    main()
