"""Assembles a graph of the context-swap simulation from a core motif, a context graph and one bridge edge."""

import torch
from torch_geometric.data import Data

from simulation.data.motifs import NUM_CORE_NODES

# the bridge is the edge between the core anchor and the context anchor; neither type belongs to the rationale
EDGE_TYPE_NAMES = ['context', 'bridge']
EDGE_TYPE_TO_ID = {name: i for i, name in enumerate(EDGE_TYPE_NAMES)}


def assemble_graph_data(G, class_id, core_edges_canonical, pair_id, context_id, node_feat_dim,
                         edge_type_map=None, node_features=None, extra_attrs=None):
    """PyG Data of a networkx graph `G` whose core is on the nodes 0 .. NUM_CORE_NODES-1.

    edge_type_map: {(u, v) canonical -> one of EDGE_TYPE_NAMES}; default 'context'.
    node_features: (N, node_feat_dim) tensor; default all ones.
    extra_attrs: {name: number}, stored as 1-element tensors.
    """
    num_nodes = G.number_of_nodes()
    assert sorted(G.nodes()) == list(range(num_nodes)), 'graph must have contiguous 0..N-1 node ids'

    canonical_edges = sorted((min(u, v), max(u, v)) for u, v in G.edges())
    core_lookup = {e: i for i, e in enumerate(core_edges_canonical)}
    edge_type_map = edge_type_map or {}

    is_core, core_edge_id, edge_type_ids = [], [], []
    for (u, v) in canonical_edges:
        idx = core_lookup.get((u, v)) if (u < NUM_CORE_NODES and v < NUM_CORE_NODES) else None
        is_core.append(idx is not None)
        core_edge_id.append(idx if idx is not None else -1)
        etype = edge_type_map.get((u, v), 'context')
        edge_type_ids.append(EDGE_TYPE_TO_ID[etype])

    # every undirected edge has two directed copies with identical edge labels
    src = [u for u, v in canonical_edges] + [v for u, v in canonical_edges]
    dst = [v for u, v in canonical_edges] + [u for u, v in canonical_edges]
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    is_core_edge = torch.tensor(is_core + is_core, dtype=torch.float)
    core_edge_id_t = torch.tensor(core_edge_id + core_edge_id, dtype=torch.long)
    edge_type_id_t = torch.tensor(edge_type_ids + edge_type_ids, dtype=torch.long)
    # id of the physical edge, shared by both directed copies
    canonical_id = list(range(len(canonical_edges)))
    canonical_edge_id_t = torch.tensor(canonical_id + canonical_id, dtype=torch.long)

    x = node_features if node_features is not None else torch.ones(num_nodes, node_feat_dim, dtype=torch.float)
    y = torch.tensor([class_id], dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, y=y)
    data.is_core_edge = is_core_edge
    data.core_edge_id = core_edge_id_t
    data.canonical_edge_id = canonical_edge_id_t
    data.context_edge_type = edge_type_id_t
    data.pair_id = torch.tensor([pair_id], dtype=torch.long)
    data.context_id = torch.tensor([context_id], dtype=torch.long)
    data.num_core_edges = torch.tensor([len(core_edges_canonical)], dtype=torch.long)
    for k, v in (extra_attrs or {}).items():
        dtype = torch.long if isinstance(v, int) else torch.float
        setattr(data, k, torch.tensor([v], dtype=dtype))
    return data
