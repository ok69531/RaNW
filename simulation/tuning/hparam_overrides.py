"""Applies hyperparameters from outside the adapters: the candidates of the tuning script and the tuned values in
simulation/tuning/results/{model}/best_hparams.json.

The values are set on the arguments that the adapter's `_build_args` returns, under the names of the model's own argument file.
An unknown name raises an error.
"""

import functools
import json
import logging
import os

from simulation.model_names import MODEL_DIR_NAMES

RESULTS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
_warned = set()


def results_dir(model_name):
    """Directory of trials.csv and best_hparams.json of a model."""
    return os.path.join(RESULTS_ROOT, MODEL_DIR_NAMES[model_name])


def best_hparams_path(model_name):
    return os.path.join(results_dir(model_name), 'best_hparams.json')


def apply_hparam_overrides(adapter, overrides):
    """Makes `adapter._build_args` return its arguments with `overrides` ({name: value}) set on top."""
    if not overrides:
        return adapter
    build_args = adapter._build_args

    @functools.wraps(build_args)  # keeps the signature, which experiments/context_swap.py inspects
    def build_args_with_overrides(*a, **k):
        args = build_args(*a, **k)
        for name, value in overrides.items():
            if not hasattr(args, name):
                raise AttributeError(f'{adapter.name}: no hyperparameter {name!r} in its arguments '
                                     f'(known: {sorted(vars(args))})')
            setattr(args, name, value)
        return args

    adapter._build_args = build_args_with_overrides
    adapter.hparam_overrides = dict(overrides)
    return adapter


def load_best_hparams(model_name, cfg=None):
    """The tuned hyperparameters of `model_name`, or None. With `cfg`, warns once if its epochs / batch_size differ from those of the
    tuning."""
    path = best_hparams_path(model_name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        record = json.load(f)
    if record.get('model') != model_name:
        raise ValueError(f'{path} holds the hyperparameters of {record.get("model")!r}, not {model_name!r}')
    if cfg is not None and path not in _warned:
        _warned.add(path)
        for key in ('epochs', 'batch_size'):
            if key in record and record[key] != getattr(cfg, key):
                logging.warning(f'{path} was tuned with {key}={record[key]} but this run uses {key}={getattr(cfg, key)}')
    return record['hparams']
