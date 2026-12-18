"""Unit tests of simulation/reference_visualization.py that need no checkpoint: the retrieval order, the top-k edge selection
and the mapping between edges and scores.

    python -m simulation.tests.test_reference_visualization      # or: pytest simulation/tests
"""

import networkx as nx
import numpy as np
import torch

from simulation.data.common import assemble_graph_data
from simulation.data.motifs import NUM_CORE_NODES, build_core, core_canonical_edges
from simulation.metrics.consistent_recall import topk_core_edge_ids
from simulation.metrics.context_sensitivity import canonical_record
from simulation.ranw_restore import kernel_matrix
from simulation.reference_visualization import (format_sim, physical_edge_endpoints, retrieve, select_top_edges, sqdist_matrix,
                                                topk_edge_order, verify_edge_mapping)


def _graph(class_id, seed=0, n_context=12):
    """A core and a random context graph joined by one bridge edge."""
    core, anchor = build_core(class_id)
    ctx = nx.gnp_random_graph(n_context, 0.3, seed=seed)
    G = nx.disjoint_union(core, ctx)
    G.add_edge(anchor, NUM_CORE_NODES)
    data = assemble_graph_data(G, class_id, core_canonical_edges(class_id), pair_id=7, context_id=0, node_feat_dim=4,
                               edge_type_map={(anchor, NUM_CORE_NODES): 'bridge'})
    return data


def _record(data, scores):
    return canonical_record({'edge_score': scores, 'is_core_edge': data.is_core_edge.numpy(), 'core_edge_id': data.core_edge_id.numpy(),
                             'canonical_edge_id': data.canonical_edge_id.numpy(), 'pair_id': int(data.pair_id.item()),
                             'context_id': int(data.context_id.item()), 'num_core_edges': int(data.num_core_edges.item())})


def test_retrieve_orders_by_kernel_and_breaks_ties_by_index():
    sq = np.array([4.0, 0.5, 0.5, 9.0, 0.1])
    pool = np.array([10, 30, 20, 40, 50])
    assert list(retrieve(sq, pool, 3)) == [4, 2, 1]  # nearest first; the tie (0.5) goes to the lower training index (20)
    tau = 0.7
    k = np.exp(-sq / (2 * tau ** 2))
    assert (k[retrieve(sq, pool, 5)][:-1] >= k[retrieve(sq, pool, 5)][1:]).all()


def test_retrieval_survives_kernel_underflow():
    sq = np.array([4000.0, 3000.0, 5000.0])  # exp(-d^2 / 2) == 0.0 in float64 for all of them
    assert (np.exp(-sq / 2) == 0).all()
    assert list(retrieve(sq, np.arange(3), 3)) == [1, 0, 2]


def test_sqdist_matches_kernel_matrix():
    u_t, u_r = torch.randn(5, 4), torch.randn(7, 4)
    k = np.exp(-sqdist_matrix(u_t, u_r) / (2 * 0.8 ** 2))
    assert np.allclose(k, kernel_matrix(u_t, u_r, 0.8), atol=1e-12)


def test_top_k_uses_the_graphs_own_k_and_physical_edges():
    for class_id, k_true in ((0, 6), (1, 5), (2, 6)):
        data = _graph(class_id)
        e = data.edge_index.size(1) // 2
        rng = np.random.default_rng(class_id)
        rec = _record(data, rng.random(2 * e))
        top, k = select_top_edges(rec)
        assert k == k_true == int(data.num_core_edges.item())
        assert len(top) == k and len(set(top.tolist())) == k  # k distinct PHYSICAL edges, never the two directed copies
        assert top.max() < e
        # they really are the k largest averaged scores
        assert set(top.tolist()) == set(np.argsort(-rec['scores'])[:k].tolist())
        assert all(verify_edge_mapping(data, rec).values())


def test_directed_copies_are_averaged_before_ranking():
    data = _graph(0)
    e = data.edge_index.size(1) // 2
    scores = np.zeros(2 * e)
    scores[0], scores[e + 0] = 1.0, 0.0   # physical edge 0: mean 0.5
    scores[1], scores[e + 1] = 0.6, 0.6   # physical edge 1: mean 0.6
    rec = _record(data, scores)
    order = topk_edge_order(rec)
    assert order[0] == 1 and order[1] == 0


def test_ties_are_neutral_and_match_recall_at_k():
    data = _graph(1)
    e = data.edge_index.size(1) // 2
    rec = _record(data, np.ones(2 * e))  # a model that scores everything equally
    top, k = select_top_edges(rec)
    assert list(top) == list(topk_edge_order(rec)[:k]) and len(top) == k
    core_in_top = {int(rec['core_id'][c]) for c in top if rec['is_core'][c]}
    assert core_in_top == topk_core_edge_ids(rec)[0]
    # deterministic: the same order every time, and not simply the lowest edge ids (core edges carry the lowest ids)
    assert list(topk_edge_order(rec)) == list(topk_edge_order(rec))
    assert list(top) != list(range(k))


def test_edge_endpoints_follow_canonical_ids():
    data = _graph(2)
    ends = physical_edge_endpoints(data)
    e = data.edge_index.size(1) // 2
    assert len(ends) == e and all(u < v for u, v in ends)
    rec = _record(data, np.random.default_rng(0).random(2 * e))
    assert {ends[c] for c in range(e) if rec['is_core'][c]} == set(core_canonical_edges(2))


def test_format_sim():
    assert format_sim(0.9976) == '0.998'
    assert format_sim(1.17e-4) == '1.2e-04'


if __name__ == '__main__':
    test_retrieve_orders_by_kernel_and_breaks_ties_by_index()
    test_retrieval_survives_kernel_underflow()
    test_sqdist_matches_kernel_matrix()
    test_top_k_uses_the_graphs_own_k_and_physical_edges()
    test_directed_copies_are_averaged_before_ranking()
    test_ties_are_neutral_and_match_recall_at_k()
    test_edge_endpoints_follow_canonical_ids()
    test_format_sim()
    print('ok')
