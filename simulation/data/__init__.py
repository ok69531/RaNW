"""Builds the dataset of the context-swap simulation and caches it on disk."""

import glob
import hashlib
import json
import logging
import os
from dataclasses import fields

import torch

from simulation.data.context_swap import build_context_swap_dataset

# increase when the data generation changes, so that older cache files are not reused
DATASET_GENERATOR_VERSION = 1

# SimConfig fields that do not affect the data
_NON_DATA_FIELDS = {'use_original_hparams', 'hidden_dim', 'num_layers', 'batch_size', 'epochs',
                    'num_runs', 'device', 'output_root', 'num_reference_graphs', 'save_checkpoints'}


def dataset_cache_path(cfg):
    """The file name contains data_seed and a hash of every data-generation field and the generator version."""
    payload = {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.name not in _NON_DATA_FIELDS}
    payload['exclude_self_reference'] = True  # constant entry of the cache key
    payload['_version'] = DATASET_GENERATOR_VERSION
    digest = hashlib.md5(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:8]
    return os.path.join(cfg.output_root, 'datasets', f'context_swap_seed{cfg.data_seed}_{digest}.pt')


def load_or_build_dataset(cfg, use_cache=True, log=None, path=None, reuse_single_cached=False):
    """Loads the cached dataset, or builds and caches it. `path`: read this file. `reuse_single_cached`: if the exact file is missing
    but a single context_swap_seed{s}_*.pt exists, use it."""
    log = log or logging.getLogger(__name__).info
    if path is not None:
        if not os.path.exists(path):
            raise FileNotFoundError(f'dataset file not found: {path}')
        log(f'loading cached dataset: {path}')
        return torch.load(path, weights_only=False)

    path = dataset_cache_path(cfg)
    if use_cache and not os.path.exists(path) and reuse_single_cached:
        found = glob.glob(os.path.join(os.path.dirname(path), f'context_swap_seed{cfg.data_seed}_*.pt'))
        if len(found) == 1:
            log(f'exact cache file not found; using the only cached dataset: {found[0]}')
            path = found[0]
    if use_cache and os.path.exists(path):
        log(f'loading cached dataset: {path}')
        return torch.load(path, weights_only=False)

    dataset = build_context_swap_dataset(cfg)
    if use_cache:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(dataset, path)
        log(f'cached dataset to {path}')
    return dataset
