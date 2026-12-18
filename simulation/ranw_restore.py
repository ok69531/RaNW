"""Restores saved RaNW models of simulation/output/context_swap/ranw/refs_{K}/ and recomputes their embeddings and kernel."""

import json
import logging
import os
import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from simulation.metrics.context_sensitivity import canonical_record
from simulation.models._pathutil import load_baseline_defaults
from model.ranw_model import XGNNNW, make_reference_loader
from module.ranw_argument import load_ranw_args

# tolerances of the checks against the saved results (the models ran on another machine, possibly a GPU)
SCORE_TOL = 1e-3
AUC_TOL = 1e-3
KERNEL_TOL = 1e-4


# kernel
def kernel_matrix(u_t, u_r, tau, chunk=256):
    """(N_t, N_r) float64 matrix of k_psi = exp(-||u_i - u_j||^2 / (2 tau^2)), evaluated in chunks."""
    u_t, u_r = u_t.detach().double(), u_r.detach().double()
    rows = []
    for ts in range(0, u_t.size(0), chunk):
        cols = []
        for rs in range(0, u_r.size(0), chunk):
            sq = (u_t[ts:ts + chunk].unsqueeze(1) - u_r[rs:rs + chunk].unsqueeze(0)).pow(2).sum(-1)
            cols.append(torch.exp(-sq / (2 * tau ** 2)))
        rows.append(torch.cat(cols, dim=1))
    return torch.cat(rows, dim=0).cpu().numpy()


def nw_probabilities(kernel, y_ref, num_classes, smoothing):
    """The smoothed NW class probabilities (sum_j k 1[y_j = c] + eps / C) / (sum_j k + eps) from a kernel matrix."""
    onehot = np.eye(num_classes)[np.asarray(y_ref)]
    return (kernel @ onehot + smoothing / num_classes) / (kernel.sum(axis=1, keepdims=True) + smoothing)


# restoring the saved models
class RestoreError(Exception):
    def __init__(self, status, detail):
        super().__init__(f'{status}: {detail}')
        self.status, self.detail = status, detail


def checkpoint_path(ckpt_dir, seed, pattern='seed{seed}.pt'):
    return os.path.join(ckpt_dir, pattern.format(seed=seed))


def read_state_dict(path):
    obj = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(obj, dict):
        # the files written by simulation.main: {'model', 'seed', 'state_dicts': {'model': state_dict}}
        if isinstance(obj.get('state_dicts'), dict) and set(obj['state_dicts']) == {'model'}:
            return obj['state_dicts']['model'], obj
        for key in ('state_dict', 'model_state_dict', 'best_state', 'model'):
            if isinstance(obj.get(key), dict):
                return obj[key], obj
        if obj and all(torch.is_tensor(v) for v in obj.values()):
            return obj, {}
    raise ValueError(f'{path}: neither a state_dict nor a dict with a state_dict entry')


def build_model_args(hparams):
    """The arguments of the saved run: the defaults of module/ranw_argument.py, then every saved value of `model_hparams`."""
    model_args = load_baseline_defaults(load_ranw_args)
    for k, v in hparams.items():
        setattr(model_args, k, v)
    return model_args


def restore_model(seed, ckpt_dir, cfg_dir, input_dim, output_dim, device, checkpoint_pattern='seed{seed}.pt'):
    """(model in eval mode, model_args, detail) of `seed`, from configs/seed{S}.json and checkpoints/seed{S}.pt. Raises RestoreError."""
    cfg_path = os.path.join(cfg_dir, f'seed{seed}.json')
    if not os.path.exists(cfg_path):
        raise RestoreError('missing_config', cfg_path)
    ckpt_path = checkpoint_path(ckpt_dir, seed, checkpoint_pattern)
    if not os.path.exists(ckpt_path):
        raise RestoreError('missing_checkpoint', ckpt_path)

    with open(cfg_path) as f:
        record = json.load(f)
    hparams = record['model_hparams']
    model_args = build_model_args(hparams)

    try:
        state, ckpt = read_state_dict(ckpt_path)
        model = XGNNNW(input_dim, output_dim, model_args)
        model.load_state_dict(state, strict=True)
    except Exception as e:  # noqa: BLE001
        raise RestoreError('incompatible_checkpoint', f'{ckpt_path}: {type(e).__name__}: {e}')

    # hyperparameters stored in the checkpoint must agree with the config
    saved = ckpt.get('model_hparams') if isinstance(ckpt, dict) else None
    if isinstance(saved, dict):
        diff = {k: (saved[k], hparams[k]) for k in saved if k in hparams and saved[k] != hparams[k]}
        if diff:
            raise RestoreError('hparam_mismatch', f'checkpoint vs configs/seed{seed}.json: {diff}')

    model = model.to(device)
    model.eval()
    return model, model_args, f'{ckpt_path} <- {cfg_path}'


def ref_loader_indices(train, model_args, seed):
    """Indices (into `train`) of the evaluation references of the run (`make_reference_loader`)."""
    loader = make_reference_loader(train, model_args, seed)
    return np.array(loader.dataset.indices if isinstance(loader.dataset, Subset) else range(len(train)))


# embeddings
@torch.no_grad()
def embed_graphs(model, graphs, device, batch_size):
    """(u (N, D), records): the kernel embeddings with the deterministic mask alpha and the edge-score records of the graphs."""
    model.eval()
    us, records = [], []
    offset = 0
    for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        alpha, u = model.embed(batch, training=False)
        us.append(u)
        alpha = alpha.detach().cpu().numpy().reshape(-1)
        edge_graph = batch.batch[batch.edge_index[0]].cpu().numpy()
        for g in range(batch.num_graphs):
            data = graphs[offset + g]
            score = alpha[edge_graph == g]
            if score.size != data.edge_index.size(1):
                raise RuntimeError(f'graph {offset + g}: {score.size} scores for {data.edge_index.size(1)} edge entries')
            records.append(canonical_record({
                'edge_score': score, 'is_core_edge': data.is_core_edge.numpy(), 'core_edge_id': data.core_edge_id.numpy(),
                'canonical_edge_id': data.canonical_edge_id.numpy(), 'pair_id': int(data.pair_id.item()),
                'context_id': int(data.context_id.item()), 'num_core_edges': int(data.num_core_edges.item())}))
        offset += batch.num_graphs
    return torch.cat(us, dim=0), records


# sanity checks
class Checks:
    """Collects (seed, check, status, value, tolerance, detail) rows and logs them."""

    def __init__(self):
        self.rows = []

    def add(self, seed, name, ok, value=np.nan, tol=np.nan, detail=''):
        status = 'pass' if ok else 'FAIL'
        self.rows.append({'seed': seed, 'check': name, 'status': status, 'value': value, 'tolerance': tol, 'detail': detail})
        logging.info(f'  [{status}] seed {seed} | {name}' + (f' = {value:.3g} (tol {tol:.3g})' if np.isfinite(value) else '')
                     + (f' {detail}' if detail else ''))
        return ok

    def skip(self, seed, name, detail):
        self.rows.append({'seed': seed, 'check': name, 'status': 'skipped', 'value': np.nan, 'tolerance': np.nan, 'detail': detail})
        logging.info(f'  [skipped] seed {seed} | {name}: {detail}')

    def failed(self, seed, names=None):
        return [r['check'] for r in self.rows if r['seed'] == seed and r['status'] == 'FAIL' and (names is None or r['check'] in names)]


def check_embeddings(seed, model, targets, device, checks, batch_size):
    """Determinism, batch independence and the masked-subgraph construction of the embeddings."""
    sample = targets[:12]
    u1, _ = embed_graphs(model, sample, device, batch_size)
    u2, _ = embed_graphs(model, sample, device, batch_size)
    # not stricter: on a GPU two identical passes differ by float noise
    checks.add(seed, 'embedding_deterministic', float((u1 - u2).abs().max()) <= 1e-5, float((u1 - u2).abs().max()), 1e-5,
               'two eval passes (no Binary-Concrete sampling; GPU float noise allowed)')
    u_single, _ = embed_graphs(model, sample, device, 1)
    diff = float((u1 - u_single).abs().max())
    checks.add(seed, 'embedding_independent_of_batch', diff <= 1e-4, diff, 1e-4, 'batch of 12 vs one graph at a time')

    # rebuild u step by step, and the embedding of the full graph for comparison
    batch = next(iter(DataLoader(sample, batch_size=len(sample), shuffle=False))).to(device)
    with torch.no_grad():
        emb = model.encoder.get_emb(batch)
        alpha = torch.sigmoid(model._edge_log_logits(emb, batch))
        u_manual = model.kernel.project(model.encoder.pool_graph(model.encoder.get_emb(batch, edge_atten=alpha), batch.batch))
        u_full = model.kernel.project(model.encoder.pool_graph(emb, batch.batch))
    diff = float((u_manual - u1).abs().max())
    checks.add(seed, 'embedding_is_masked_subgraph', diff <= 1e-5, diff, 1e-5, 'u == f_psi(pool(GNN(G, M=alpha)))')
    gap = float((u_full - u1).abs().mean())
    checks.add(seed, 'masked_embedding_differs_from_full_graph', gap > 1e-6, gap, detail='mean |u_masked - u_full_graph|')
    checks.add(seed, 'model_in_eval_mode', not model.training and not model.encoder.training and not model.kernel.training)
    a = alpha.detach().cpu().numpy()
    checks.add(seed, 'alpha_in_unit_interval', bool(((a >= 0) & (a <= 1)).all()), float(a.min()), detail=f'max {a.max():.3f}')


def check_kernel(seed, model, u_t, u_r, y_r, kernel, pool_loader, targets, device, checks, num_classes, batch_size):
    """The kernel matrix against the model's own GaussianKernelNW.log_probs and forward_pass."""
    smoothing = float(model.kernel.smoothing)
    with torch.no_grad():
        log_m = model.kernel.log_probs(u_t, u_r, torch.as_tensor(y_r, device=device), num_classes).cpu().numpy()
    mine = np.log(nw_probabilities(kernel, y_r, num_classes, smoothing))
    diff = float(np.abs(log_m - mine).max())
    checks.add(seed, 'kernel_matches_model_log_probs', diff <= KERNEL_TOL, diff, KERNEL_TOL, 'log m_c(z_i): kernel matrix vs GaussianKernelNW.log_probs')

    n = min(64, len(targets))
    p_model = []
    with model.reference_graphs(pool_loader, device):
        for batch in DataLoader(targets[:n], batch_size=batch_size, shuffle=False):
            _, p_hat, _, _ = model.forward_pass(batch.to(device), training=False)
            p_model.append(p_hat.cpu().numpy())
    p_model = np.concatenate(p_model)
    p_mine = nw_probabilities(kernel[:n], y_r, num_classes, smoothing)
    diff = float(np.abs(p_model - p_mine).max())
    checks.add(seed, 'kernel_matches_model_forward_pass', diff <= KERNEL_TOL, diff, KERNEL_TOL,
               f'class probabilities of forward_pass(training=False) with this pool, first {n} targets')


def check_saved_results(seed, refs_dir, target_records, probs_eval, targets, checks):
    """Compares the restored model with the saved results of its seed on the Seen test graphs. `target_records`: embed_graphs records;
    `probs_eval`: class probabilities with the evaluation references, or None. Returns the names of the checks."""
    names = []
    pkl = os.path.join(refs_dir, 'attribution_raw_test.pkl')
    if os.path.exists(pkl):
        with open(pkl, 'rb') as f:
            saved = pickle.load(f)['seeds'].get(seed)
        if saved is None:
            checks.skip(seed, 'edge_scores_match_saved', f'seed {seed} not in {pkl}')
        else:
            by_key = {(r['pair_id'], r['context_id']): r['scores'] for r in saved}
            diffs = [np.abs(by_key[(r['pair_id'], r['context_id'])] - r['scores']).max() for r in target_records
                     if (r['pair_id'], r['context_id']) in by_key]
            checks.add(seed, 'edge_scores_match_saved', len(diffs) == len(target_records) and max(diffs) <= SCORE_TOL,
                       float(max(diffs)) if diffs else np.nan, SCORE_TOL,
                       f'{len(diffs)}/{len(target_records)} Seen test graphs found in attribution_raw_test.pkl')
            names.append('edge_scores_match_saved')
    else:
        checks.skip(seed, 'edge_scores_match_saved', f'{pkl} not found')

    raw = os.path.join(refs_dir, 'raw_results.csv')
    if os.path.exists(raw) and (pd.read_csv(raw)['seed'] == seed).any():
        row = pd.read_csv(raw).set_index('seed').loc[seed]
        aucs = [roc_auc_score(r['is_core'], r['scores']) for r in target_records if 0 < r['is_core'].sum() < len(r['is_core'])]
        d_auc = abs(float(np.mean(aucs)) - float(row['seen_interpretation_auc']))
        checks.add(seed, 'seen_interpretation_auc_matches_saved', d_auc <= AUC_TOL, d_auc, AUC_TOL, 'raw_results.csv')
        names.append('seen_interpretation_auc_matches_saved')
        if probs_eval is not None:
            acc = float((probs_eval.argmax(1) == np.array([int(g.y.item()) for g in targets])).mean())
            d_acc = abs(acc - float(row['seen_accuracy']))
            tol = 2.0 / len(targets)
            checks.add(seed, 'seen_accuracy_matches_saved', d_acc <= tol, d_acc, tol,
                       f'eval reference subset (make_reference_loader), mine {acc:.4f} vs saved {float(row["seen_accuracy"]):.4f}')
            names.append('seen_accuracy_matches_saved')
    else:
        checks.skip(seed, 'seen_metrics_match_saved', f'{raw} has no row for seed {seed}')
    return names
