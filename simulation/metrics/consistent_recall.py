"""Consistent Recall@k: does a model keep selecting the same ground-truth edges when the context changes?

For a test core with the physical core edges E_C and k = |E_C|, S^c is the set of the top-k edges of the graph with context c,
ranked by the raw edge scores over all physical edges (core, context and bridge).

    Recall@k         |E_C n S^c| / |E_C|                       one context graph
    Pairwise CR@k    |E_C n S^c n S^c'| / |E_C|                averaged over the 3 context pairs
    Triple CR@k      |E_C n S^c1 n S^c2 n S^c3| / |E_C|        all three contexts of a setting

Consistent Recall@k is the Triple CR@k. Core edges are matched across contexts by `core_edge_id`, and the values are averaged
over the test cores.

Ties are broken by a pseudo-random permutation of the edges that is fixed by (pair_id, context_id). Ordering them by edge id
would favor the core edges, which have the smallest ids.

`k` is the rationale size (`rationale_topk`), not the number K of reference graphs of RaNW.
"""

import itertools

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


def pair_consistent_recall(recs, tol=1e-12):
    """(Consistent Recall, [Recall of each context graph]) of one test core."""
    selected, k = zip(*(topk_core_edge_ids(r) for r in recs))
    if len(set(k)) != 1:
        raise ValueError(f'context variants of one core disagree on k: {k}')
    k = k[0]
    recalls = [len(s) / k for s in selected]
    cr = len(set.intersection(*selected)) / k
    if cr > min(recalls) + tol:
        raise RuntimeError(f'Consistent Recall {cr} exceeds the smallest per-context Recall {min(recalls)} '
                           f'(pair {recs[0]["pair_id"]}) -- implementation bug')
    return cr, recalls


def consistent_recall_at_k(records, settings, family_names=None):
    """Consistent Recall@k and Recall@k for every setting, e.g. settings = {'seen': [0, 1, 2], 'unseen': [3, 4, 5]}. Returns
    {'<setting>_consistent_recall_at_k', '<setting>_recall_at_k', 'recall_at_k_<family>'}."""
    by_pair = {}
    for r in records:
        by_pair.setdefault(r['pair_id'], {})[r['context_id']] = r

    out = {}
    per_family = {}
    for name, fams in settings.items():
        crs, recalls = [], []
        for pid, ctx in by_pair.items():
            missing = [f for f in fams if f not in ctx]
            if missing:
                raise ValueError(f'pair {pid} lacks context families {missing} for the {name} setting')
            cr, rec = pair_consistent_recall([ctx[f] for f in fams])
            crs.append(cr)
            recalls.extend(rec)
            for f, rv in zip(fams, rec):
                per_family.setdefault(f, []).append(rv)
        out[f'{name}_consistent_recall_at_k'] = float(np.mean(crs))
        out[f'{name}_recall_at_k'] = float(np.mean(recalls))
    if family_names is not None:
        for f, vals in sorted(per_family.items()):
            out[f'recall_at_k_{family_names[f].lower()}'] = float(np.mean(vals))
    return out


def pair_recall_consistency(recs, tol=1e-12):
    """All three criteria of one test core: {'rationale_topk': k, 'recalls': [...], 'pairwise': {(a, b): ...}, 'triple': ...}.
    Raises if Pairwise <= min Recall or Triple <= Pairwise is violated."""
    selected, ks = zip(*(topk_core_edge_ids(r) for r in recs))
    if len(set(ks)) != 1:
        raise ValueError(f'context variants of one core disagree on rationale_topk: {ks}')
    rationale_topk = ks[0]
    recalls = [len(sel) / rationale_topk for sel in selected]
    pairwise = {(a, b): len(selected[a] & selected[b]) / rationale_topk
                for a, b in itertools.combinations(range(len(recs)), 2)}
    triple = len(set.intersection(*selected)) / rationale_topk
    for (a, b), v in pairwise.items():
        if v > min(recalls[a], recalls[b]) + tol:
            raise RuntimeError(f'Pairwise CR {v} exceeds min(Recall) of its contexts '
                               f'(pair {recs[0]["pair_id"]}, contexts {a},{b}) -- implementation bug')
    if triple > min(pairwise.values()) + tol:
        raise RuntimeError(f'Triple CR {triple} exceeds the smallest Pairwise CR (pair {recs[0]["pair_id"]}) -- implementation bug')
    return {'rationale_topk': rationale_topk, 'recalls': recalls, 'pairwise': pairwise, 'triple': triple}


def recall_consistency_at_k(records, settings, family_names=None, tol=1e-9):
    """Recall@k, Pairwise CR@k and Triple CR@k for every setting, averaged within each test core and then over the cores."""
    by_pair = {}
    for r in records:
        by_pair.setdefault(r['pair_id'], {})[r['context_id']] = r

    out = {'num_test_cores': len(by_pair)}
    per_family = {}
    for name, fams in settings.items():
        recall_i, pairwise_i, triple_i = [], [], []
        per_pair = {}
        for pid, ctx in by_pair.items():
            missing = [f for f in fams if f not in ctx]
            if missing:
                raise ValueError(f'pair {pid} lacks context families {missing} for the {name} setting')
            m = pair_recall_consistency([ctx[f] for f in fams])
            r_mean, pw_mean = float(np.mean(m['recalls'])), float(np.mean(list(m['pairwise'].values())))
            if not (m['triple'] <= pw_mean + tol and pw_mean <= r_mean + tol):
                raise RuntimeError(f'pair {pid} ({name}): Triple {m["triple"]} <= Pairwise {pw_mean} <= Recall {r_mean} violated')
            recall_i.append(r_mean)
            pairwise_i.append(pw_mean)
            triple_i.append(m['triple'])
            for f, rv in zip(fams, m['recalls']):
                per_family.setdefault(f, []).append(rv)
            for (a, b), v in m['pairwise'].items():
                per_pair.setdefault((fams[a], fams[b]), []).append(v)
        out[f'{name}_recall_at_k'] = float(np.mean(recall_i))
        out[f'{name}_pairwise_consistent_recall_at_k'] = float(np.mean(pairwise_i))
        out[f'{name}_triple_consistent_recall_at_k'] = float(np.mean(triple_i))
        if family_names is not None:
            for (fa, fb), vals in per_pair.items():
                out[f'{name}_pairwise_cr_{family_names[fa].lower()}_{family_names[fb].lower()}'] = float(np.mean(vals))
    if family_names is not None:
        for f, vals in sorted(per_family.items()):
            out[f'recall_at_k_{family_names[f].lower()}'] = float(np.mean(vals))
    return out
