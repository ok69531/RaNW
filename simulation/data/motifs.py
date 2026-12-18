"""Core motifs of the context-swap simulation: y = 0 -> House, y = 1 -> Cycle, y = 2 -> Crane.

The shapes are the 5-node templates of SPMotif (spmotif_gen/synthetic_structsim.py). Node 0 is the anchor of the bridge edge.
"""

from spmotif_gen.synthetic_structsim import house, dircycle, crane

CORE_CLASSES = ['house', 'cycle', 'crane']  # y -> core shape
NUM_CORE_NODES = 5

_CORE_FN = {'cycle': dircycle, 'house': house, 'crane': crane}


def build_core(class_id):
    """(G, anchor_node) of core class CORE_CLASSES[class_id], on the nodes 0..4."""
    if not (0 <= class_id < len(CORE_CLASSES)):
        raise ValueError(f'class_id must be in [0, {len(CORE_CLASSES)}), got {class_id}')
    class_name = CORE_CLASSES[class_id]
    G, _roles = _CORE_FN[class_name](start=0, role_start=0)
    assert sorted(G.nodes()) == list(range(NUM_CORE_NODES)), \
        f'core motif "{class_name}" did not produce the expected {NUM_CORE_NODES}-node 0..N-1 template'
    return G, 0


def core_canonical_edges(class_id):
    """Sorted list of the canonical edges (min(u,v), max(u,v)) of a core class; the position is the `core_edge_id`."""
    G, _anchor = build_core(class_id)
    return sorted((min(u, v), max(u, v)) for u, v in G.edges())
