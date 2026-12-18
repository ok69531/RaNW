"""Data of the context-swap simulation.

Every graph is a core motif (House / Cycle / Crane, data/motifs.py) joined by one bridge edge to a context graph of 25 nodes.
The label is the motif, and the ground-truth rationale is the set of core edges. Node features are constant ones; the context
family is stored as metadata only.

Seen contexts (training):     ER, BA, WS     (average degree ~ 4)
Unseen contexts (test only):  Tree, RGG, SBM

In training and validation the context family is spuriously associated with the class (rho = 0.9 by default):

                 ER     BA     WS
    House (0)    0.90   0.05   0.05
    Cycle (1)    0.05   0.90   0.05
    Crane (2)    0.05   0.05   0.90

Every test core is placed in all six contexts, so the six graphs of a core differ only in their context.

The data depends on data_seed only: every random component of every graph has its own random stream (see _rng).
"""

import itertools

import networkx as nx
import numpy as np

from simulation.data.motifs import build_core, core_canonical_edges, NUM_CORE_NODES, CORE_CLASSES
from simulation.data.common import assemble_graph_data, EDGE_TYPE_TO_ID

FAMILY_NAMES = ['ER', 'BA', 'WS', 'Tree', 'RGG', 'SBM']
FAMILY_FULL_NAMES = ['Erdős–Rényi', 'Barabási–Albert', 'Watts–Strogatz',
                     'Random tree', 'Random geometric', 'Stochastic block model']
SEEN_FAMILIES = [0, 1, 2]      # ER, BA, WS
UNSEEN_FAMILIES = [3, 4, 5]    # Tree, RGG, SBM
SPLIT_IDS = {'train': 0, 'val': 1, 'test': 2}


def matched_family(class_id):
    """The dominant training context of a core class: House -> ER, Cycle -> BA, Crane -> WS."""
    return SEEN_FAMILIES[class_id]


COMP_STATE, COMP_CONTEXT, COMP_SHUFFLE = 1, 2, 3


def _rng(cfg, split, class_id, sample_id, family, component):
    """Independent generator for one component of one graph."""
    return np.random.default_rng(np.random.SeedSequence(
        [int(cfg.data_seed), SPLIT_IDS[split], int(class_id), int(sample_id), int(family), int(component)]))


# context generators
def _relabel(G, start):
    return nx.relabel_nodes(G, {old: start + i for i, old in enumerate(sorted(G.nodes()))})


def rgg_radius(n, avg_degree):
    """Radius of a random geometric graph on the unit square with expected average degree `avg_degree`, boundary effects included: two
    uniform points are within r with probability pi r^2 - (8/3) r^3 + r^4 / 2 (r <= 1). Solved by bisection."""
    target = avg_degree / (n - 1)
    lo, hi = 1e-6, 1.0
    for _ in range(80):
        r = (lo + hi) / 2
        p = np.pi * r ** 2 - 8.0 / 3.0 * r ** 3 + 0.5 * r ** 4
        lo, hi = (r, hi) if p < target else (lo, r)
    return (lo + hi) / 2


def sbm_probs(sizes, avg_degree, in_out_ratio):
    """(p_in, p_out) with p_in = in_out_ratio * p_out and expected average degree `avg_degree`."""
    n = sum(sizes)
    in_pairs = sum(s * (s - 1) for s in sizes) / n           # expected same-block partners per node
    out_pairs = sum(s * (n - s) for s in sizes) / n          # expected other-block partners per node
    p_out = avg_degree / (in_out_ratio * in_pairs + out_pairs)
    return in_out_ratio * p_out, p_out


def generate_context(family, start, cfg, rng):
    """(G, anchor): a context graph with the node ids start..start+n-1; the anchor is its first node. The generators are matched to an
    average degree of ~cfg.context_avg_degree, except the Tree."""
    n, deg = cfg.context_num_nodes, cfg.context_avg_degree
    seed = int(rng.integers(0, 2**31 - 1))
    name = FAMILY_NAMES[family]
    if name == 'ER':
        G = nx.gnm_random_graph(n, int(round(n * deg / 2)), seed=seed)
    elif name == 'BA':
        G = nx.barabasi_albert_graph(n, max(1, round(deg / 2)), seed=seed)
    elif name == 'WS':
        k = max(2, int(round(deg / 2)) * 2)
        G = nx.watts_strogatz_graph(n, k, p=0.1, seed=seed)
    elif name == 'Tree':
        G = nx.from_prufer_sequence([int(x) for x in rng.integers(0, n, size=n - 2)])
    elif name == 'RGG':
        pos = rng.random((n, 2))  # latent coordinates, not part of the data
        r = rgg_radius(n, deg)
        d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_edges_from((int(i), int(j)) for i in range(n) for j in range(i + 1, n) if d[i, j] <= r)
    elif name == 'SBM':
        k = cfg.sbm_num_blocks
        sizes = [n // k + (1 if b < n % k else 0) for b in range(k)]
        p_in, p_out = sbm_probs(sizes, deg, cfg.sbm_in_out_ratio)
        probs = [[p_in if a == b else p_out for b in range(k)] for a in range(k)]
        G = nx.stochastic_block_model(sizes, probs, seed=seed)  # the block labels are not part of the data
        G = nx.Graph(G)
        G.remove_edges_from(nx.selfloop_edges(G))
    else:
        raise ValueError(f'unknown context family {family}')
    return _relabel(G, start), start


# graphs and splits
def build_graph(cfg, split, class_id, sample_id, family, matched):
    """Core `class_id` joined to a new context graph of `family` by the bridge edge."""
    core_G, core_anchor = build_core(class_id)
    ctx_rng = _rng(cfg, split, class_id, sample_id, family, COMP_CONTEXT)
    ctx_G, ctx_anchor = generate_context(family, NUM_CORE_NODES, cfg, ctx_rng)

    full_G = nx.compose(core_G, ctx_G)
    full_G.add_edge(core_anchor, ctx_anchor)
    expected = NUM_CORE_NODES + cfg.context_num_nodes
    if full_G.number_of_nodes() != expected:
        raise ValueError(f'{FAMILY_NAMES[family]} context produced {full_G.number_of_nodes()} nodes, expected {expected}')

    n_edges = ctx_G.number_of_edges()
    data = assemble_graph_data(
        full_G, class_id, core_canonical_edges(class_id), sample_id, family, cfg.node_feat_dim,
        edge_type_map={(min(core_anchor, ctx_anchor), max(core_anchor, ctx_anchor)): 'bridge'},
        extra_attrs={
            'split_id': SPLIT_IDS[split],
            'core_type': int(class_id),
            'context_family_id': int(family),
            'is_seen': int(family in SEEN_FAMILIES),
            'matched_context_id': int(matched),
            'context_num_nodes': int(ctx_G.number_of_nodes()),
            'context_num_edges': int(n_edges),
            'context_avg_degree': float(2.0 * n_edges / ctx_G.number_of_nodes()),
            'data_seed': int(cfg.data_seed),
        })
    data.is_bridge_edge = (data.context_edge_type == EDGE_TYPE_TO_ID['bridge']).float()
    return data


def _sample_family(class_id, rho, rng):
    """The matched family with probability rho, else one of the two other Seen families."""
    m = matched_family(class_id)
    if rng.random() < rho:
        return m
    return int(rng.choice([f for f in SEEN_FAMILIES if f != m]))


def _build_biased_split(cfg, split, per_class, rho, pair_counter):
    """Train / val: independent samples from the rho-biased distribution, each with a new context graph."""
    graphs = []
    for class_id in range(cfg.num_classes):
        for _ in range(per_class):
            sid = next(pair_counter)
            family = _sample_family(class_id, rho, _rng(cfg, split, class_id, sid, 0, COMP_STATE))
            graphs.append(build_graph(cfg, split, class_id, sid, family, matched_family(class_id)))
    order = _rng(cfg, split, 0, 0, 0, COMP_SHUFFLE).permutation(len(graphs))
    return [graphs[i] for i in order]


def _build_test(cfg, per_class, pair_counter):
    """(flat list ordered by pair and family, {pair_id: [6 graphs]}, {pair_id: class_id})."""
    flat, pairs, pair_class = [], {}, {}
    for class_id in range(cfg.num_classes):
        for _ in range(per_class):
            pid = next(pair_counter)
            graphs = [build_graph(cfg, 'test', class_id, pid, f, -1) for f in range(len(FAMILY_NAMES))]
            pairs[pid], pair_class[pid] = graphs, class_id
            flat.extend(graphs)
    return flat, pairs, pair_class


def build_context_swap_dataset(cfg):
    """{'train', 'val', 'test', 'test_pairs', 'test_pair_class', ...}. With val_same_dist_as_train=False, val uses rho = 1/3."""
    if cfg.num_classes != len(CORE_CLASSES):
        raise ValueError(f'num_classes must be {len(CORE_CLASSES)} (House, Cycle, Crane)')
    pair_counter = itertools.count()
    train = _build_biased_split(cfg, 'train', cfg.num_train_per_class, cfg.rho, pair_counter)
    val_rho = cfg.rho if cfg.val_same_dist_as_train else 1.0 / len(SEEN_FAMILIES)
    val = _build_biased_split(cfg, 'val', cfg.num_val_per_class, val_rho, pair_counter)
    test, test_pairs, test_pair_class = _build_test(cfg, cfg.num_test_core_per_class, pair_counter)
    return {
        'train': train, 'val': val, 'test': test,
        'test_pairs': test_pairs, 'test_pair_class': test_pair_class,
        'input_dim': cfg.node_feat_dim, 'output_dim': cfg.num_classes,
        'core_classes': CORE_CLASSES, 'family_names': FAMILY_NAMES, 'rho': cfg.rho, 'data_seed': cfg.data_seed,
    }
