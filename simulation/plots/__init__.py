"""Shared constants and graph layouts of the simulation figures."""

import numpy as np
import networkx as nx

from simulation.data.motifs import NUM_CORE_NODES

# one color per model in every figure
MODEL_COLORS = {
    'CAL': '#E8833A',     # orange
    'CAL+': '#8C6D46',    # brown / khaki
    'CIGA': '#C2549A',    # magenta
    'DIR': '#3C9D4E',     # green
    'GMT': '#8E6BBF',     # purple
    'GSAT': '#3F6FB5',    # blue
    'ICL': '#D6B840',     # yellow / ochre
    'Toping': '#4EB3C9',  # sky blue / teal
    'RaNW': '#D7263D',    # red
}

TICK_FONT_SIZE = 13
LABEL_FONT_SIZE = 14
TITLE_FONT_SIZE = 16


def data_to_networkx(data):
    """networkx graph with an `is_core` edge attribute, for drawing."""
    G = nx.Graph()
    G.add_nodes_from(range(data.x.shape[0]))
    ei = data.edge_index.numpy()
    is_core = data.is_core_edge.numpy()
    for u, v, c in zip(ei[0], ei[1], is_core):
        if u <= v:
            G.add_edge(int(u), int(v), is_core=bool(c > 0.5))
    return G


def core_layout(num_core_nodes=NUM_CORE_NODES):
    """Regular-polygon layout of the core nodes, identical in every context panel."""
    angles = np.linspace(0, 2 * np.pi, num_core_nodes, endpoint=False) + np.pi / 2
    return {i: (0.35 * np.cos(a), 0.35 * np.sin(a)) for i, a in enumerate(angles)}


def _rigid_align(pos, source_ids, target):
    """Rotates, translates and scales `pos` so that the points `source_ids` best match `target` in the least-squares sense
    (Procrustes); kamada_kawai_layout cannot fix nodes during the layout."""
    P = np.array([pos[i] for i in source_ids])
    Q = np.array([target[i] for i in source_ids])
    P_mean, Q_mean = P.mean(axis=0), Q.mean(axis=0)
    P0, Q0 = P - P_mean, Q - Q_mean

    norm_P = np.linalg.norm(P0)
    scale = np.linalg.norm(Q0) / norm_P if norm_P > 1e-9 else 1.0

    U, _s, Vt = np.linalg.svd(P0.T @ Q0)
    R = U @ Vt
    if np.linalg.det(R) < 0:  # no mirroring
        Vt[-1, :] *= -1
        R = U @ Vt

    return {n: tuple(((np.array(p) - P_mean) @ R) * scale + Q_mean) for n, p in pos.items()}


def full_layout(G, num_core_nodes=NUM_CORE_NODES):
    """Kamada-Kawai layout of the graph, aligned so that the core has the same position in every context panel."""
    pos = nx.kamada_kawai_layout(G)
    target = core_layout(num_core_nodes)
    return _rigid_align(pos, list(range(num_core_nodes)), target)
