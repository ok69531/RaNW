"""Context Sensitivity: how much the importance of the same core edge changes when only the context changes.

    s_{i,e} = Std_t [ alpha_{i,e}^{(t)} ]          (test core i, core edge e, t over the 3 contexts of a setting)
    CS      = mean_i [ mean_{e in E_core(i)} s_{i,e} ]

The two directed copies of an edge are averaged first. Normalized CS maps every score through (score - a) / (b - a + eps),
where [a, b] is the range of all test edge scores of one model and seed over the six contexts.
"""

import numpy as np

EPS = 1e-8


def canonical_graph_scores(r):
    """(scores, is_core, core_edge_id) per physical edge: the directed copies with the same canonical_edge_id are averaged.
    core_edge_id is -1 for other edges."""
    cid = np.asarray(r['canonical_edge_id'])
    n = int(cid.max()) + 1
    sums = np.zeros(n)
    counts = np.zeros(n)
    np.add.at(sums, cid, np.asarray(r['edge_score'], dtype=float))
    np.add.at(counts, cid, 1)
    is_core = np.zeros(n, dtype=bool)
    core_id = np.full(n, -1, dtype=int)
    core_mask = np.asarray(r['is_core_edge']) > 0.5
    is_core[cid[core_mask]] = True
    core_id[cid[core_mask]] = np.asarray(r['core_edge_id'])[core_mask]
    return sums / counts, is_core, core_id


def canonical_record(r):
    """A result of `evaluate_graphs` reduced to one score per physical edge."""
    scores, is_core, core_id = canonical_graph_scores(r)
    return {'pair_id': int(r['pair_id']), 'context_id': int(r['context_id']),
            'num_core_edges': int(r['num_core_edges']), 'scores': scores, 'is_core': is_core, 'core_id': core_id}


def score_range(records):
    """(min, max) over all edge scores of all records."""
    lo = min(float(rec['scores'].min()) for rec in records)
    hi = max(float(rec['scores'].max()) for rec in records)
    return lo, hi


def core_score_matrices(records):
    """{pair_id: (num_contexts, num_core_edges) raw scores}; NaN where a cell has no data."""
    by_pair = {}
    for rec in records:
        by_pair.setdefault(rec['pair_id'], []).append(rec)

    matrices = {}
    for pid, graphs in by_pair.items():
        mat = np.full((len(graphs), graphs[0]['num_core_edges']), np.nan)
        for rec in graphs:
            mat[rec['context_id'], rec['core_id'][rec['is_core']]] = rec['scores'][rec['is_core']]
        matrices[pid] = mat
    return matrices


def context_sensitivity(matrices, lo=None, hi=None, rows=None, eps=EPS):
    """{'cs': float, 'per_pair': {pair_id: float}} over the contexts `rows` (default: all). With lo / hi the scores are normalized first."""
    per_pair = {}
    for pid, mat in matrices.items():
        if rows is not None:
            mat = mat[list(rows)]
        if lo is not None:
            mat = (mat - lo) / (hi - lo + eps)
        per_pair[pid] = float(np.nanmean(np.nanstd(mat, axis=0, ddof=0)))
    return {'cs': float(np.mean(list(per_pair.values()))) if per_pair else None, 'per_pair': per_pair}
