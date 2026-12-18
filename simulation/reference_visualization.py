"""Draws test graphs next to the reference graphs that the NW head of RaNW finds most similar, from saved checkpoints.

For a test graph G_i and every reference G_j the kernel k_psi(z_i, z_j) of the model is evaluated on the embeddings of the
selected subgraphs (mask = alpha). The 3 references with the highest kernel value are drawn; labels, motifs and contexts are
not used for the retrieval. The reference set is the evaluation reference subset of the run (`--pool eval`, default) or all
training graphs (`--pool train`).

The thick black edges are the model's top-k edges by importance, k = the number of ground-truth core edges of the graph, with
the ranking of Recall@k (metrics/consistent_recall.py).

The test cores are visited in a random order (`--pick_seed`), and a target is drawn only if its Recall@k is at least
`--min_recall` (default 1.0) and its references come from at least `--min_ref_contexts` (default 2) contexts, until
`--num_targets` are drawn per motif and setting. The numbers of screened targets are stored in run_config.json. `--pair_ids`
names the cores explicitly; `--context` / `--unseen_context` fix the contexts, which rotate otherwise.

    python -m simulation.reference_visualization
    python -m simulation.reference_visualization --num_targets 12 --pick_seed 1 --seed 3
    python -m simulation.reference_visualization --motifs house --pair_ids 1080 1100 --context BA --unseen_context SBM
    python -m simulation.reference_visualization --pool train

Output, in simulation/output/context_swap/reference_visualization/:
    {seen,unseen}/{motif}_pair{pair_id}_{context}_seed{S}.png    Target | Top-1 | Top-2 | Top-3
    metadata.csv, sanity_checks.csv, run_config.json, README.md
"""

import argparse
import hashlib
import json
import logging
import os
import sys
from copy import deepcopy

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# imports graph_tool before torch
import simulation  # noqa: F401, E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

import visualization  # noqa: F401, E402  (imports graph_tool before torch in its own package too)
from visualization import draw_synthetic  # noqa: E402

from simulation.config import add_cli_args, from_args, resolve_device  # noqa: E402
from simulation.data import load_or_build_dataset  # noqa: E402
from simulation.data.context_swap import FAMILY_NAMES, SEEN_FAMILIES, UNSEEN_FAMILIES  # noqa: E402
from simulation.data.motifs import CORE_CLASSES, core_canonical_edges  # noqa: E402
from simulation.metrics.consistent_recall import tie_break_keys, topk_core_edge_ids  # noqa: E402
from simulation.ranw_restore import (Checks, KERNEL_TOL, RestoreError, check_embeddings, check_kernel, check_saved_results,  # noqa: E402
                                   embed_graphs, kernel_matrix, nw_probabilities, ref_loader_indices, restore_model)

logging.basicConfig(format='%(message)s', level=logging.INFO)

MOTIF_NAMES = [m.capitalize() for m in CORE_CLASSES]  # House, Cycle, Crane (index = label y = core_type)
RANK_NAMES = {1: 'Top-1 reference', 2: 'Top-2 reference', 3: 'Top-3 reference'}


# retrieval
def sqdist_matrix(u_t, u_r, chunk=256):
    """(N_t, N_r) float64 squared Euclidean distances ||u_i - u_j||^2 (chunked)."""
    u_t, u_r = u_t.detach().double(), u_r.detach().double()
    rows = []
    for ts in range(0, u_t.size(0), chunk):
        rows.append(torch.cat([(u_t[ts:ts + chunk].unsqueeze(1) - u_r[rs:rs + chunk].unsqueeze(0)).pow(2).sum(-1)
                               for rs in range(0, u_r.size(0), chunk)], dim=1))
    return torch.cat(rows, dim=0).cpu().numpy()


def retrieve(sqdist_row, pool_idx, n):
    """Positions of the n most similar references of one target. Ranking by ascending d^2 is the kernel order without underflow;
    ties go to the lower training index."""
    return np.lexsort((np.asarray(pool_idx), np.asarray(sqdist_row, dtype=float)))[:n]


def topk_edge_order(rec):
    """Physical edges of a graph, most important first, with the ranking of Recall@k (consistent_recall.topk_core_edge_ids)."""
    return np.lexsort((tie_break_keys(rec), -np.asarray(rec['scores'], dtype=float)))


def format_sim(s):
    """Kernel value for a caption: 3 decimals, scientific notation below 0.001."""
    return f'{s:.3f}' if s >= 1e-3 else f'{s:.1e}'


def select_top_edges(rec):
    """(canonical ids of the top-k physical edges, k) with k = the number of ground-truth core edges of the graph."""
    k = int(rec['is_core'].sum())
    return topk_edge_order(rec)[:k], k


def physical_edge_endpoints(data):
    """The first E columns of edge_index are the canonical edges (u < v), the last E their reverse copies."""
    e = data.edge_index.size(1) // 2
    ei = data.edge_index.numpy()
    return [(int(ei[0, c]), int(ei[1, c])) for c in range(e)]


def verify_edge_mapping(data, rec):
    """Checks the correspondence of edge scores, edge index and ground truth in one graph. Returns a dict of booleans."""
    ei = data.edge_index.numpy()
    e = len(rec['scores'])
    cid = data.canonical_edge_id.numpy()
    core = data.is_core_edge.numpy() > 0.5
    ends = physical_edge_endpoints(data)
    flagged = {tuple(sorted(ends[c])) for c in range(e) if rec['is_core'][c]}
    return {
        'two_copies_per_physical_edge': ei.shape[1] == 2 * e,
        'canonical_id_is_column_index': bool((cid[:e] == np.arange(e)).all() and (cid[e:] == np.arange(e)).all()),
        'second_half_is_reverse': bool((ei[:, e:] == ei[::-1, :e]).all()),
        'is_core_flag_matches': bool((rec['is_core'] == core[:e]).all() and (core[:e] == core[e:]).all()),
        'core_edges_are_the_class_motif': flagged == {tuple(sorted(x)) for x in core_canonical_edges(int(data.y.item()))},
        'k_equals_num_core_edges': int(rec['is_core'].sum()) == int(data.num_core_edges.item()),
    }


def target_recall(rec):
    """Share of the top-k edges of a graph that are core edges."""
    top, k = select_top_edges(rec)
    return int(rec['is_core'][top].sum()) / k


def n_ref_contexts(state, t, n):
    """Number of context families among the top references of test target t."""
    idx = state.top_refs(t, n)[0]
    return len({int(state.train[i].context_family_id.item()) for i in idx})


def pick_targets(test, motifs, num_targets, pick_seed, families, context=None, pair_ids=None, qualifies=None):
    """Targets of one setting as [{'motif', 'pair_id', 'index', 'family'}], plus the counts {motif: (screened, kept)}.

    The cores are visited in random order (`pick_seed`) or in the order of `pair_ids`; the context rotates through `families`
    unless `context` is given. A target is kept if `qualifies(test_index)` holds, until `num_targets` are kept per motif."""
    if context is not None and context not in families:
        raise ValueError(f'context must be one of {[FAMILY_NAMES[f] for f in families]} for this setting')
    index = {(int(g.pair_id.item()), int(g.context_family_id.item())): i for i, g in enumerate(test)}
    core_of = {int(g.pair_id.item()): int(g.core_type.item()) for g in test}
    if pair_ids:
        for pid in pair_ids:
            if pid not in core_of:
                raise ValueError(f'pair id {pid} is not in the test set')
        order = {m: [pid for pid in pair_ids if core_of[pid] == m] for m in dict.fromkeys(core_of[pid] for pid in pair_ids)}
        limit = len(pair_ids)
    else:
        rng = np.random.default_rng(pick_seed)
        order = {m: [int(x) for x in rng.permutation(sorted(pid for pid, c in core_of.items() if c == m))] for m in motifs}
        limit = num_targets
    out, screening = [], {}
    for m, pids in order.items():
        kept = screened = 0
        for pid in pids:
            if kept >= limit:
                break
            fam = families[screened % len(families)] if context is None else context
            t = index[(pid, fam)]
            screened += 1
            if qualifies is not None and not qualifies(t):
                continue
            out.append({'motif': m, 'pair_id': pid, 'index': t, 'family': fam})
            kept += 1
        screening[m] = (screened, kept)
    return out, screening


def parse_context(value):
    if str(value).lower() == 'rotate':
        return None
    names = [n.lower() for n in FAMILY_NAMES]
    if str(value).lower() in names:
        return names.index(str(value).lower())
    if str(value).isdigit() and int(value) < len(FAMILY_NAMES):
        return int(value)
    raise argparse.ArgumentTypeError(f'context must be one of {FAMILY_NAMES} or 0..{len(FAMILY_NAMES) - 1}')


# one seed
class SeedState:
    """The data the figures need for one restored seed."""

    def __init__(self, seed, model, model_args, data, device, pool):
        self.seed, self.model, self.model_args = seed, model, model_args
        train, test = data['train'], data['test']
        self.train, self.test = train, test
        batch_size = model_args.batch_size
        self.u_train, self.rec_train = embed_graphs(model, train, device, batch_size)
        self.u_test, self.rec_test = embed_graphs(model, test, device, batch_size)
        self.eval_idx = ref_loader_indices(train, model_args, seed)
        self.pool_idx = np.arange(len(train)) if pool == 'train' else self.eval_idx
        self.tau = float(model.kernel.tau)
        self.sqd = sqdist_matrix(self.u_test, self.u_train[torch.as_tensor(self.pool_idx, device=self.u_train.device)])
        self.kernel = np.exp(-self.sqd / (2 * self.tau ** 2))
        self.y_train = np.array([int(g.y.item()) for g in train])

    def top_refs(self, t, n):
        pos = retrieve(self.sqd[t], self.pool_idx, n)
        return [int(self.pool_idx[p]) for p in pos], [float(self.kernel[t, p]) for p in pos], [float(self.sqd[t, p]) for p in pos], pos


def run_checks(seed, state, data, device, checks, pool, args):
    test, train, num_classes = data['test'], data['train'], data['output_dim']
    model, model_args = state.model, state.model_args
    seen = [i for i, g in enumerate(test) if int(g.context_family_id.item()) in SEEN_FAMILIES]
    seen_graphs = [test[i] for i in seen]
    batch_size = model_args.batch_size

    check_embeddings(seed, model, seen_graphs, device, checks, batch_size)
    # the kernel used here, kernel_matrix and GaussianKernelNW must agree
    pool_u = state.u_train[torch.as_tensor(state.pool_idx, device=state.u_train.device)]
    k_ref = kernel_matrix(state.u_test, pool_u, state.tau)
    diff = float(np.abs(k_ref - state.kernel).max())
    checks.add(seed, 'kernel_equals_kernel_matrix', diff <= 1e-9, diff, 1e-9, 'exp(-d^2/2tau^2) from sqdist vs ranw_restore.kernel_matrix')
    pool_loader = DataLoader([train[i] for i in state.pool_idx], batch_size=batch_size, shuffle=False)
    check_kernel(seed, model, state.u_test[torch.as_tensor(seen, device=state.u_test.device)], pool_u, state.y_train[state.pool_idx],
                 state.kernel[seen], pool_loader, seen_graphs, device, checks, num_classes, batch_size)

    probs_eval = nw_probabilities(kernel_matrix(state.u_test[torch.as_tensor(seen, device=state.u_test.device)],
                                                state.u_train[torch.as_tensor(state.eval_idx, device=state.u_train.device)], state.tau),
                                  state.y_train[state.eval_idx], num_classes, float(model.kernel.smoothing))
    saved_checks = [] if args.skip_saved_check else check_saved_results(seed, args.refs_dir, [state.rec_test[i] for i in seen],
                                                                        probs_eval, seen_graphs, checks)

    # the references are training graphs and the subset used in the evaluation
    train_pairs = {int(g.pair_id.item()) for g in train}
    test_pairs = {int(g.pair_id.item()) for g in test}
    checks.add(seed, 'pool_is_training_graphs_only',
               bool(state.pool_idx.min() >= 0 and state.pool_idx.max() < len(train) and len(set(state.pool_idx)) == len(state.pool_idx)
                    and not (train_pairs & test_pairs)),
               float(len(state.pool_idx)), detail=f'{len(state.pool_idx)} of {len(train)} training graphs; train/test pair ids disjoint')
    if pool == 'eval':
        checks.add(seed, 'pool_is_the_evaluation_reference_subset', bool((np.sort(state.pool_idx) == np.sort(state.eval_idx)).all()),
                   float(len(state.eval_idx)), detail='make_reference_loader(train, args, seed)')
    return saved_checks


def check_retrieval(seed, state, drawn, n, checks):
    """The drawn references are the most similar ones of the pool according to an independent computation."""
    ok_rank, ok_sorted, ok_ref = True, True, True
    for t in drawn:
        idx, sims, _, pos = state.top_refs(t, n)
        other = np.argsort(-state.kernel[t], kind='stable')[:n]
        full = state.kernel[t]
        # equal sets unless the kernel is flat at the cutoff
        ok_rank &= bool(set(pos) == set(other) or np.isclose(full[pos].min(), full[other].min(), rtol=0, atol=0))
        ok_sorted &= bool(all(sims[i] >= sims[i + 1] for i in range(len(sims) - 1)) and sims[-1] >= np.delete(full, pos).max())
        ok_ref &= all(0 <= i < len(state.train) for i in idx)
    checks.add(seed, 'topn_are_the_most_similar_of_the_whole_pool', ok_rank, detail=f'{len(drawn)} drawn targets, independent argsort of the kernel row')
    checks.add(seed, 'displayed_similarity_order_matches_rank', ok_sorted, detail='sim(rank 1) >= sim(rank 2) >= ... >= every non-selected reference')
    checks.add(seed, 'retrieved_ids_are_training_indices', ok_ref)


def check_no_metadata_in_retrieval(seed, state, drawn, device, checks):
    """The embeddings must not change when the label and metadata fields of the graphs are scrambled."""
    bs = state.model_args.batch_size
    scrambled = []
    for t in drawn:
        g = deepcopy(state.test[t])
        g.y = torch.tensor([(int(g.y.item()) + 1) % 3])
        g.core_type = torch.tensor([(int(g.core_type.item()) + 1) % 3])
        g.context_family_id = torch.tensor([(int(g.context_family_id.item()) + 3) % 6])
        g.is_core_edge = 1.0 - g.is_core_edge
        g.core_edge_id = torch.zeros_like(g.core_edge_id)
        scrambled.append(g)
    # same batch composition, so that float noise is excluded
    u_orig, _ = embed_graphs(state.model, [deepcopy(state.test[t]) for t in drawn], device, bs)
    u_scr, _ = embed_graphs(state.model, scrambled, device, bs)
    diff = float((u_orig - u_scr).abs().max())
    checks.add(seed, 'retrieval_independent_of_labels_and_metadata', diff == 0.0, diff, 0.0, 'label, motif, context, is_core_edge scrambled')


# figure panels
def make_panel(name, info, data, rec, layout, checks, seed, tag):
    top, k = select_top_edges(rec)
    ends = physical_edge_endpoints(data)
    edges = [ends[int(c)] for c in top]
    ok = verify_edge_mapping(data, rec)
    checks.add(seed, f'edge_mapping[{tag}]', all(ok.values()), detail=','.join(k_ for k_, v in ok.items() if not v))
    n_unique = len({tuple(sorted(e)) for e in edges})
    checks.add(seed, f'thick_edges_equal_k[{tag}]', n_unique == k == len(edges) == int(data.num_core_edges.item()), float(n_unique),
               detail=f'k = {k} ground-truth core edges, {n_unique} distinct physical edges drawn thick')
    in_graph = set(tuple(sorted(e)) for e in layout[0].edges())
    checks.add(seed, f'thick_edges_exist_in_drawn_graph[{tag}]', all(tuple(sorted(e)) in in_graph for e in edges))
    # same ranking as Recall@k
    core_in_top = {int(rec['core_id'][int(c)]) for c in top if rec['is_core'][int(c)]}
    checks.add(seed, f'same_topk_as_recall_at_k[{tag}]', core_in_top == topk_core_edge_ids(rec)[0],
               detail=f'{len(core_in_top)} of {k} thick edges are ground-truth core edges')
    order = topk_edge_order(rec)
    cut_tie = k < len(order) and bool(np.isclose(rec['scores'][order[k - 1]], rec['scores'][order[k]], rtol=0, atol=0))
    return {'data': data, 'layout': layout, 'edges': edges, 'name': name, 'info': info, 'k': k, 'top_ids': [int(c) for c in top],
            'n_core_in_top': len(core_in_top), 'cutoff_tie': cut_tie}


def build_case(state, t, n, checks, seed, label):
    """Panels of one target and its Top-n references: ([target panel, ref panels...], metadata rows)."""
    g, rec = state.test[t], state.rec_test[t]
    motif, ctx = MOTIF_NAMES[int(g.core_type.item())], FAMILY_NAMES[int(g.context_family_id.item())]
    setting = 'Seen' if int(g.context_family_id.item()) in SEEN_FAMILIES else 'Unseen'
    idx, sims, sqds, pos = state.top_refs(t, n)
    layout = draw_synthetic.layout(g)
    panels = [make_panel('Target', [f'ground truth: {motif}', f'context: {ctx} ({setting})'], g, rec, layout, checks, seed, f'{label}/target')]
    meta = []
    top_ids = list(panels[0]['top_ids'])
    meta.append(_meta_row(label, seed, 'target', 0, 'test', t, g, rec, panels[0], np.nan, np.nan))
    for r, (ti, s, d, p) in enumerate(zip(idx, sims, sqds, pos), start=1):
        rg, rrec = state.train[ti], state.rec_train[ti]
        rm, rc = MOTIF_NAMES[int(rg.core_type.item())], FAMILY_NAMES[int(rg.context_family_id.item())]
        rl = draw_synthetic.layout(rg)
        panels.append(make_panel(RANK_NAMES[r], [f'sim = {format_sim(s)}', f'{rm} · {rc}'], rg, rrec, rl, checks, seed, f'{label}/ref{r}'))
        meta.append(_meta_row(label, seed, f'top{r}', r, 'train', ti, rg, rrec, panels[-1], s, d))
    return panels, meta


def _meta_row(label, seed, panel, rank, split, index, g, rec, p, sim, sqd):
    k = p['k']
    ends = [tuple(sorted(e)) for e in p['edges']]
    return {'figure': label, 'seed': seed, 'panel': panel, 'rank': rank, 'split': split, 'index': index,
            'pair_id': int(g.pair_id.item()), 'context': FAMILY_NAMES[int(g.context_family_id.item())],
            'setting': 'Seen' if int(g.context_family_id.item()) in SEEN_FAMILIES else 'Unseen', 'label_y': int(g.y.item()),
            'motif': MOTIF_NAMES[int(g.core_type.item())], 'kernel_similarity': sim, 'sq_distance': sqd,
            'k_gt_core_edges': k, 'n_thick_edges': len(set(ends)), 'n_thick_in_ground_truth': p['n_core_in_top'],
            'recall_at_k': p['n_core_in_top'] / k, 'cutoff_tie': p['cutoff_tie'],
            'thick_edges': ' '.join(f'{u}-{v}' for u, v in ends)}


# command line
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cli_args(p)
    p.add_argument('--seed', type=int, default=0, help='training seed (checkpoint) to visualize')
    p.add_argument('--pool', choices=['eval', 'train'], default='eval',
                   help="reference set: 'eval' = the model's evaluation reference subset (default), 'train' = all training graphs")
    p.add_argument('--top_n', type=int, default=3, help='number of references per target')
    p.add_argument('--motifs', nargs='+', default=['house', 'cycle', 'crane'], choices=CORE_CLASSES, help='motifs to draw')
    p.add_argument('--num_targets', type=int, default=6, help='targets drawn per motif and setting (Seen / Unseen): random order, kept only if the target found the motif (see --min_recall)')
    p.add_argument('--pick_seed', type=int, default=0, help='seed of that random draw (reproducible)')
    p.add_argument('--min_recall', type=float, default=1.0,
                   help='draw a target only if it found the true motif: Recall@k of the target >= this '
                        '(default 1.0 = all k thick edges are ground-truth core edges; 0 = draw every candidate)')
    p.add_argument('--pair_ids', type=int, nargs='+', default=None, help='explicit test cores (pair_id; overrides --motifs / --num_targets; still subject to --min_recall)')
    p.add_argument('--min_ref_contexts', type=int, default=2,
                   help='draw a target only if its Top-n references come from at least this many DIFFERENT contexts (default 2; 1 = no filter). '
                        'Applied after the retrieval, which never uses it')
    p.add_argument('--context', type=parse_context, default=None,
                   help="Seen context: ER | BA | WS, or 'rotate' (default: ER, BA, WS in turn over the candidate cores)")
    p.add_argument('--unseen_context', type=parse_context, default=None,
                   help="Unseen context: Tree | RGG | SBM, or 'rotate' (default: Tree, RGG, SBM in turn)")
    p.add_argument('--dpi', type=int, default=300)
    p.add_argument('--checkpoint_dir', default=None, help='default: {output_root}/context_swap/ranw/refs_{K}/checkpoints')
    p.add_argument('--checkpoint_pattern', default='seed{seed}.pt')
    p.add_argument('--config_dir', default=None, help='saved configs/seed{S}.json (default: ranw/refs_{K}/configs)')
    p.add_argument('--saved_results_dir', default=None, help='ranw/refs_{K}/ with raw_results.csv and attribution_raw_test.pkl (default: that folder)')
    p.add_argument('--skip_saved_check', action='store_true', help='do not compare with the saved results (not recommended)')
    p.add_argument('--allow_mismatch', action='store_true', help='draw even if the restored model does not reproduce the saved results')
    p.add_argument('--dataset_path', default=None, help='a specific cached dataset .pt (default: the simulation cache)')
    p.add_argument('--out_dir', default=None, help='default: {output_root}/context_swap/reference_visualization')
    return p


def write_readme(out_dir, run, ckpt_note):
    text = f"""# Reference rationale visualization (RaNW, NW)

Generated by `python -m simulation.reference_visualization` from the SAVED checkpoint of seed {run['seed']}
(`{ckpt_note}`); nothing was trained and no simulation result was changed.

* **Retrieval.** target = a test graph, references = {run['pool_description']}. Embedding `u = f_psi(pool(GNN(G, M=alpha)))` of the
  rationale (deterministic mask, `model.eval()`), kernel `exp(-||u_i-u_j||^2 / (2 tau_k^2))`, `tau_k = {run['kernel_tau']}`.
  Top-{run['top_n']} = the highest kernel values over the whole reference set -- by the kernel alone. Labels, motif and context are
  printed under the panels after the retrieval and are not used by it (checked: scrambling them does not change `u`).
* **Edges.** Thick black = the k highest-importance edges of that graph (k = its number of ground-truth core edges: House 6, Cycle 5, Crane 6),
  everything else thin gray -- the style of `visualization/` (BA-motif / synthetic). The two directed copies of an undirected edge are
  averaged first and all physical edges (core, context, bridge) compete, as in Recall@k. The thick edges are the MODEL's choice: a thick
  context or bridge edge means the model ranked it among its top k. The ground-truth motif is not drawn separately.
* **Caption.** `sim = ` is the kernel similarity k_psi(z_i, z_j) (an Unseen target can have all similarities near 0: then the order is
  decided by tiny differences and is nearly arbitrary -- compare the values, not only the ranks).
* **Reproduce.** `{run['command']}`

Files: `seen/` and `unseen/` with `{{motif}}_pair{{pair_id}}_{{Ctx}}_seed{{S}}.png` (target + Top-3 references), `metadata.csv`
(every panel: indices, motif, context, similarity, k, thick edges, how many of them are ground truth), `sanity_checks.csv`, `run_config.json`.
"""
    with open(os.path.join(out_dir, 'README.md'), 'w') as f:
        f.write(text)


def main(argv=None):
    args = build_parser().parse_args(argv)
    from simulation.plots.reference_visualization import figure_rows

    cfg = from_args(args).for_model('RaNW')
    tag = cfg.reference_tag()
    args.refs_dir = args.saved_results_dir or os.path.join(cfg.output_root, 'context_swap', 'ranw', tag)
    ckpt_dir = args.checkpoint_dir or os.path.join(args.refs_dir, 'checkpoints')
    cfg_dir = args.config_dir or os.path.join(args.refs_dir, 'configs')
    out_dir = args.out_dir or os.path.join(cfg.output_root, 'context_swap', 'reference_visualization')
    os.makedirs(out_dir, exist_ok=True)
    seed = args.seed

    dataset = load_or_build_dataset(cfg, use_cache=True, log=logging.info, path=args.dataset_path, reuse_single_cached=True)
    data = {'train': dataset['train'], 'test': dataset['test'], 'output_dim': dataset['output_dim']}
    device = resolve_device(cfg)
    logging.info(f'RaNW | K = {cfg.reference_count()} ({tag}) | seed {seed} | pool = {args.pool}\n  checkpoint dir: {ckpt_dir}\n  output: {out_dir}')
    try:
        model, model_args, detail = restore_model(seed, ckpt_dir, cfg_dir, dataset['input_dim'], dataset['output_dim'], device,
                                                  args.checkpoint_pattern)
    except RestoreError as e:
        logging.error(f'cannot restore seed {seed}: {e.status}: {e.detail}  (this script never trains)')
        return 1

    checks = Checks()
    state = SeedState(seed, model, model_args, data, device, args.pool)
    saved_checks = run_checks(seed, state, data, device, checks, args.pool, args)
    failed = checks.failed(seed)
    mismatch = [c for c in failed if c in saved_checks]
    if failed and not (mismatch and args.allow_mismatch):
        pd.DataFrame(checks.rows).to_csv(os.path.join(out_dir, 'sanity_checks.csv'), index=False)
        if mismatch:
            logging.error(f'the restored model does NOT reproduce the saved results of seed {seed} (failed: {mismatch}): wrong or '
                          f'outdated checkpoint? Nothing drawn. (--allow_mismatch draws anyway)')
        else:
            logging.error(f'internal sanity check(s) failed: {failed} (the saved-result checks passed, so the checkpoint is the right one; '
                          f'see sanity_checks.csv for value vs tolerance). Nothing drawn.')
        return 1

    test = data['test']
    settings = (('Seen', SEEN_FAMILIES, args.context), ('Unseen', UNSEEN_FAMILIES, args.unseen_context))
    chosen, screening = {}, {}
    for name, families, ctx in settings:
        chosen[name], screening[name] = pick_targets(test, [CORE_CLASSES.index(m) for m in args.motifs], args.num_targets, args.pick_seed,
                                                     families, ctx, args.pair_ids,
                                                     qualifies=lambda t: (target_recall(state.rec_test[t]) >= args.min_recall - 1e-12
                                                                          and n_ref_contexts(state, t, args.top_n) >= args.min_ref_contexts))
        for m, (n_screened, n_kept) in screening[name].items():
            logging.info(f'{name} {CORE_CLASSES[m]}: {n_kept} of {n_screened} screened targets kept (Recall@k >= {args.min_recall}, Top-{args.top_n} from >= {args.min_ref_contexts} contexts)')
    if not any(chosen.values()):
        logging.error('no target passes --min_recall / --min_ref_contexts: nothing drawn')
        return 1
    all_targets = sorted({tg['index'] for v in chosen.values() for tg in v})
    check_retrieval(seed, state, all_targets, args.top_n, checks)
    check_no_metadata_in_retrieval(seed, state, all_targets, device, checks)

    metadata, written = [], []
    suffix = '' if args.pool == 'eval' else '_pooltrain'
    for name, _, _ in settings:
        for tg in chosen[name]:
            stem = f"{CORE_CLASSES[tg['motif']]}_pair{tg['pair_id']}_{FAMILY_NAMES[tg['family']]}_seed{seed}{suffix}"
            panels, mt = build_case(state, tg['index'], args.top_n, checks, seed, f'{name}/{stem}')
            metadata += mt
            written.append(figure_rows([panels], os.path.join(out_dir, name.lower()), stem, args.dpi))

    pd.DataFrame(metadata).to_csv(os.path.join(out_dir, 'metadata.csv'), index=False)
    pd.DataFrame(checks.rows).to_csv(os.path.join(out_dir, 'sanity_checks.csv'), index=False)
    n_fail = sum(r['status'] == 'FAIL' for r in checks.rows)
    command = 'python -m simulation.reference_visualization ' + ' '.join(argv if argv is not None else sys.argv[1:])
    run = {'seed': seed, 'K': cfg.reference_count(), 'pool': args.pool, 'top_n': args.top_n, 'kernel_tau': state.tau,
           'pool_size': int(len(state.pool_idx)), 'pool_index_md5': hashlib.md5(np.sort(state.pool_idx).astype(np.int64).tobytes()).hexdigest()[:10],
           'n_training_graphs': len(state.train), 'targets': {n: [{'motif': CORE_CLASSES[tg['motif']], 'pair_id': tg['pair_id'], 'test_index': tg['index'], 'context': FAMILY_NAMES[tg['family']]}
                           for tg in v] for n, v in chosen.items()},
           'num_targets_per_motif': args.num_targets, 'pick_seed': args.pick_seed, 'min_recall': args.min_recall, 'min_ref_contexts': args.min_ref_contexts,
           'screening': {n: {CORE_CLASSES[m]: {'screened': a, 'kept': b} for m, (a, b) in sc.items()} for n, sc in screening.items()}, 'checkpoint': detail, 'checks_failed': n_fail, 'command': command.strip(),
           'pool_description': ("the model's evaluation reference subset (training graphs, fixed by the seed: `make_reference_loader`)"
                                if args.pool == 'eval' else 'all training graphs')}
    with open(os.path.join(out_dir, 'run_config.json'), 'w') as f:
        json.dump(run, f, indent=2)
    write_readme(out_dir, run, detail)
    logging.info(f'\n{len(checks.rows)} checks, {n_fail} failed; wrote {len(written)} figures to {out_dir}')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
