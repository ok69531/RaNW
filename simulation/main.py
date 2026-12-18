"""Context-swap simulation: trains and evaluates one model with the seeds range(--num_runs).

    python -m simulation.main --model ranw
    python -m simulation.main --model ranw --num_reference_graphs 32
    python -m simulation.main --model gsat --num_runs 3
    python -m simulation.main --model gsat --mode smoke                 # tiny data, 1 seed, 3 epochs

Models: cal, calplus, ciga, dir, gmt, gsat, icl, toping, ranw, ranwmlp. Every model is trained on the same cached dataset with
its tuned hyperparameters (simulation/tuning/results/{model}/best_hparams.json) or, without them, its own defaults. The results
are saved in {output_root}/context_swap/{model}/ (RaNW: ranw/refs_{K}/); simulation.plot_context_swap draws the figures and
tables.
"""

import argparse
import logging
import os
import sys
from dataclasses import replace

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# imports graph_tool before torch
import simulation  # noqa: F401, E402

import torch  # noqa: E402

from simulation.config import SimConfig, add_cli_args, from_args
from simulation.models import MODEL_REGISTRY
from simulation.model_names import resolve_model, SUPPORTED_MODEL_ALIASES
from simulation.tuning.hparam_overrides import best_hparams_path, load_best_hparams
from simulation.experiments.context_swap import run_context_swap_experiment, model_output_dir

logging.basicConfig(format='', level=logging.INFO)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logging.info(f'Cuda Available: {torch.cuda.is_available()}, {device}')


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_args(parser)
    for action in parser._actions:
        if action.dest == 'num_runs':
            action.help = 'training runs, seeds range(num_runs)'
        elif action.dest == 'num_reference_graphs':
            action.help = "K, number of reference graphs (RaNW only): an integer, or all (= the batch size: every other graph of the batch). Default: RaNW's tuned value; given, it overrides the tuned value and the run is saved under ranw/refs_K/ (every RaNW run is; K = the tuned value if not given)"
    parser.add_argument('--model', type=str, default=None,
                        help=f'model to run (one per invocation): {", ".join(SUPPORTED_MODEL_ALIASES)}')
    parser.add_argument('--mode', choices=['full', 'smoke'], default='full',
                        help='smoke: tiny data + 1 seed + few epochs, for an end-to-end pipeline check')
    parser.add_argument('--check_repro', action='store_true',
                        help='also verify the dataset builds identically twice from the same data_seed')
    return parser


parser = get_args()
args, unknown_args = parser.parse_known_args()
if unknown_args:
    logging.info(f'Ignoring unrecognized arguments: {unknown_args}')


def _apply_smoke_overrides(cfg: SimConfig) -> SimConfig:
    return replace(cfg, num_train_per_class=30, num_val_per_class=10, num_test_core_per_class=5,
                   epochs=3, batch_size=16, context_num_nodes=12)


def main():
    if args.model is None:
        raise ValueError('--model is required (one model per run). Supported: ' + ', '.join(SUPPORTED_MODEL_ALIASES)
                         + '\nexample: python -m simulation.main --model gsat')
    model_name = resolve_model(args.model)
    if model_name not in MODEL_REGISTRY:
        raise RuntimeError(f'{model_name} is supported but its adapter could not be imported in this '
                           f'environment (see the "adapter unavailable" warning above)')

    cfg = from_args(args)
    if args.mode == 'smoke':
        cfg = _apply_smoke_overrides(cfg)
        logging.info('=== SMOKE MODE: tiny data, 1 seed, 3 epochs -- for pipeline verification only ===')
    cfg = cfg.for_model(model_name)  # RaNW: resolves K
    seeds = [cfg.seed_list()[0]] if args.mode == 'smoke' else cfg.seed_list()

    logging.info(f'Model: {model_name} (--model {args.model})')
    logging.info(f'Training seeds: {seeds} | data seed: {cfg.data_seed} | rho: {cfg.rho}')
    if model_name == 'RaNW':
        origin = ('given: overrides the tuned value' if args.num_reference_graphs.strip().lower() != 'auto'
                  else 'the tuned value, else the default (all = the batch size)')
        logging.info(f'Reference graphs K: {cfg.reference_label()} ({origin}; saved under ranw/{cfg.reference_tag()}/)')
    logging.info(f'Common training budget (same for every model): epochs={cfg.epochs}, batch_size={cfg.batch_size}')
    logging.info(f'Model-specific hyperparameters: from {model_name}\'s own config loader')
    tuned = load_best_hparams(model_name, cfg)
    logging.info(f'Tuned hyperparameters ({best_hparams_path(model_name)}): '
                 f'{tuned if tuned is not None else "none -- the defaults are used"}')
    logging.info(f'Output dir: {model_output_dir(cfg, model_name)}')
    logging.info('')

    out = run_context_swap_experiment(cfg, model_name, seeds=seeds, use_cache=(args.mode != 'smoke'),
                                      check_repro=(args.check_repro or args.mode == 'smoke'))

    logging.info('')
    logging.info(f'=== {model_name}: done ===')
    if not out['summary_df'].empty:
        s = out['summary_df'].iloc[0]
        for setting in ('seen', 'unseen'):
            logging.info(f'{setting:6s} Interpretation AUC {s[f"{setting}_interpretation_auc_mean"]:.4f} '
                         f'({s[f"{setting}_interpretation_auc_std"]:.4f}) | Recall@k '
                         f'{s[f"{setting}_recall_at_k_mean"]:.4f} ({s[f"{setting}_recall_at_k_std"]:.4f})')
    if out['failures']:
        logging.warning(f'{len(out["failures"])} seed(s) were skipped -- see {out["out_dir"]}/failures.csv')
    logging.info('Next: run the other models, then `python -m simulation.plot_context_swap`.')


if __name__ == '__main__':
    main()
