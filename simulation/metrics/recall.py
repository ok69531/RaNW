"""Recall@k: the share of the core edges of a test graph that are among its top-k edges, k = the number of core edges.

The edges are ranked by the raw edge scores over all physical edges (core, context and bridge). Ties are broken by a
pseudo-random permutation of the edges that is fixed by (pair_id, context_id); ordering them by edge id would favor the core
edges, which have the smallest ids.

`k` is the rationale size, not the number K of reference graphs of RaNW.
"""

import numpy as np


def tie_break_keys(rec):
    """Tie-break key per physical edge: a permutation of 0..n-1 fixed by (pair_id, context_id)."""
    n = len(rec['scores'])
    seed = np.random.SeedSequence([int(rec['pair_id']), int(rec['context_id']), 20240607])
    return np.random.default_rng(seed).permutation(n)


def topk_core_edge_ids(rec):
    """(set of the core_edge_ids among the top-k physical edges, k), with k the number of core edges of the graph."""
    scores, is_core, core_id = rec['scores'], rec['is_core'], rec['core_id']
    k = int(is_core.sum())
    if k != rec['num_core_edges']:
        raise ValueError(f'pair {rec["pair_id"]}: {k} physical core edges but num_core_edges={rec["num_core_edges"]}')
    # score descending, then the tie-break key
    order = np.lexsort((tie_break_keys(rec), -np.asarray(scores, dtype=float)))
    top = order[:k]
    return {int(c) for c in core_id[top][is_core[top]]}, k



def pair_recalls(recs):
    """[Recall@k of each context graph] of one test core."""
    selected, k = zip(*(topk_core_edge_ids(r) for r in recs))
    if len(set(k)) != 1:
        raise ValueError(f'context variants of one core disagree on k: {k}')
    k = k[0]
    return [len(s) / k for s in selected]


def recall_at_k(records, settings, family_names=None):
    """Recall@k for every setting, e.g. settings = {'seen': [0, 1, 2], 'unseen': [3, 4, 5]}. Returns
    {'<setting>_recall_at_k', 'recall_at_k_<family>'}."""
    by_pair = {}
    for r in records:
        by_pair.setdefault(r['pair_id'], {})[r['context_id']] = r

    out = {}
    per_family = {}
    for name, fams in settings.items():
        recalls = []
        for pid, ctx in by_pair.items():
            missing = [f for f in fams if f not in ctx]
            if missing:
                raise ValueError(f'pair {pid} lacks context families {missing} for the {name} setting')
            rec = pair_recalls([ctx[f] for f in fams])
            recalls.extend(rec)
            for f, rv in zip(fams, rec):
                per_family.setdefault(f, []).append(rv)
        out[f'{name}_recall_at_k'] = float(np.mean(recalls))
    if family_names is not None:
        for f, vals in sorted(per_family.items()):
            out[f'recall_at_k_{family_names[f].lower()}'] = float(np.mean(vals))
    return out
