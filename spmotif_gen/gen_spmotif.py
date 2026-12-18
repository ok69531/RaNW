# From Discovering Invariant Rationales for Graph Neural Networks

from pathlib import Path
import random
from tqdm import tqdm
try:
    from .BA3_loc import *
except:
    from BA3_loc import *


# label 0/1/2 -> motif; each class's index into CLASS_BASES is its "matching" basis
CLASS_MOTIFS = ['cycle', 'house', 'crane']
CLASS_BASES = ['tree', 'ladder', 'wheel']
_GET_FN = {'cycle': None, 'house': None, 'crane': None}  # filled in below, after get_* are defined

TRAIN_PER_CLASS = 3000  # per class; train:val:test = 3:1:2
VAL_PER_CLASS = 1000

_SMALL_WIDTH_RANGES = {'tree': range(3, 4), 'ladder': range(8, 12), 'wheel': range(15, 20)}


def _gen_one(get_fn, basis_type, width_range):
    width_basis = np.random.choice(width_range)
    G, role_id, _ = get_fn(basis_type=basis_type, nb_shapes=1, width_basis=width_basis,
                            feature_generator=None, m=3, draw=False)
    role_id = np.array(role_id)
    edge_index = np.array(G.edges, dtype=int).T
    ground_truth = find_gd(edge_index, role_id)
    return edge_index, ground_truth, role_id, len(G.nodes), len(G.edges)


def _gen_pool(per_class, tag):
    """Bias-independent pool: for each class, `per_class` graphs on its matching basis and `per_class // 2` on each of the other two
    bases. This covers every `--bias` in [0, 1]; spmotif.py:SPMotif.process() takes the slice of a given bias."""
    pool = {}
    for class_idx, motif_type in enumerate(CLASS_MOTIFS):
        matching_basis = CLASS_BASES[class_idx]
        pool[class_idx] = {}
        for basis_type in CLASS_BASES:
            n = per_class if basis_type == matching_basis else per_class // 2
            entries = []
            e_mean, n_mean = [], []
            for _ in tqdm(range(n), desc=f'{tag} pool: class={motif_type} basis={basis_type}'):
                edge_index, ground_truth, role_id, nn, ne = _gen_one(_GET_FN[motif_type], basis_type, _SMALL_WIDTH_RANGES[basis_type])
                entries.append((edge_index, ground_truth, role_id))
                n_mean.append(nn)
                e_mean.append(ne)
            random.shuffle(entries)
            pool[class_idx][basis_type] = entries
            print(f'[{tag}] class={motif_type} basis={basis_type}: n={n}, avg_nodes={np.mean(n_mean):.2f}, avg_edges={np.mean(e_mean):.2f}')
    return pool


def gen_dataset(data_path):
    np.save(data_path / 'train_pool.npy', _gen_pool(TRAIN_PER_CLASS, 'train'), allow_pickle=True)
    np.save(data_path / 'val_pool.npy', _gen_pool(VAL_PER_CLASS, 'val'), allow_pickle=True)

    # Test Dataset

    edge_index_list = []
    label_list = []
    ground_truth_list = []
    role_id_list = []
    pos_list = []

    e_mean = []
    n_mean = []
    for _ in tqdm(range(2000)):
        base_num = np.random.choice([1,2,3])

        if base_num == 1:
            base = 'tree'
            width_basis=np.random.choice(range(3,6))
        if base_num == 2:
            base = 'ladder'
            width_basis=np.random.choice(range(30,50))
        if base_num == 3:
            base = 'wheel'
            width_basis=np.random.choice(range(60,80))

        G, role_id, name = get_cycle(basis_type=base, nb_shapes=1,
                                        width_basis=width_basis, feature_generator=None, m=3, draw=False)
        role_id = np.array(role_id)
        edge_index = np.array(G.edges, dtype=int).T
        row, col = edge_index
        e_mean.append(len(G.edges))
        n_mean.append(len(G.nodes))
        edge_index_list.append(edge_index)
        label_list.append(0)
        ground_truth = find_gd(edge_index, role_id)
        ground_truth_list.append(ground_truth)
        role_id_list.append(role_id)
        pos = nx.spring_layout(G)
        pos_list.append(pos)
    print(np.mean(n_mean), np.mean(e_mean))
    print(len(ground_truth_list))

    e_mean = []
    n_mean = []
    for _ in tqdm(range(2000)):
        base_num = np.random.choice([1,2,3])

        if base_num == 1:
            base = 'tree'
            width_basis=np.random.choice(range(3,6))
        if base_num == 2:
            base = 'ladder'
            width_basis=np.random.choice(range(30,50))
        if base_num == 3:
            base = 'wheel'
            width_basis=np.random.choice(range(60,80))

        G, role_id, name = get_house(basis_type=base, nb_shapes=1,
                                        width_basis=width_basis, feature_generator=None, m=3, draw=False)
        role_id = np.array(role_id)
        edge_index = np.array(G.edges, dtype=int).T
        row, col = edge_index
        e_mean.append(len(G.edges))
        n_mean.append(len(G.nodes))
        edge_index_list.append(edge_index)
        label_list.append(1)
        ground_truth = find_gd(edge_index, role_id)
        ground_truth_list.append(ground_truth)
        role_id_list.append(role_id)
        pos = nx.spring_layout(G)
        pos_list.append(pos)
    print(np.mean(n_mean), np.mean(e_mean))
    print(len(ground_truth_list))

    e_mean = []
    n_mean = []
    for _ in tqdm(range(2000)):
        base_num = np.random.choice([1,2,3])

        if base_num == 1:
            base = 'tree'
            width_basis=np.random.choice(range(3,6))
        if base_num == 2:
            base = 'ladder'
            width_basis=np.random.choice(range(30,50))
        if base_num == 3:
            base = 'wheel'
            width_basis=np.random.choice(range(60,80))

        G, role_id, name = get_crane(basis_type=base, nb_shapes=1,
                                        width_basis=width_basis, feature_generator=None, m=3, draw=False)
        role_id = np.array(role_id)
        edge_index = np.array(G.edges, dtype=int).T
        row, col = edge_index
        e_mean.append(len(G.edges))
        n_mean.append(len(G.nodes))
        edge_index_list.append(edge_index)
        label_list.append(2)
        ground_truth = find_gd(edge_index, role_id)
        ground_truth_list.append(ground_truth)
        role_id_list.append(role_id)
        pos = nx.spring_layout(G)
        pos_list.append(pos)
    print(np.mean(n_mean), np.mean(e_mean))
    print(len(ground_truth_list))
    np.save(data_path / 'test.npy', np.array(
        (edge_index_list, label_list, ground_truth_list, role_id_list, pos_list), dtype=object))


def get_house(basis_type, nb_shapes=80, width_basis=8, feature_generator=None, m=3, draw=True):
    """Graph with house motifs; see BA3_loc.py for the arguments and return values."""
    list_shapes = [["house"]] * nb_shapes

    if draw:
        plt.figure(figsize=figsize)

    G, role_id, _ = synthetic_structsim.build_graph(
        width_basis, basis_type, list_shapes, start=0, rdm_basis_plugins=True
    )
    G = perturb([G], 0.05, id=role_id)[0]

    if feature_generator is None:
        feature_generator = featgen.ConstFeatureGen(1)
    feature_generator.gen_node_features(G)

    name = basis_type + "_" + str(width_basis) + "_" + str(nb_shapes)

    return G, role_id, name


def get_cycle(basis_type, nb_shapes=80, width_basis=8, feature_generator=None, m=3, draw=True):
    """Graph with cycle motifs; see BA3_loc.py for the arguments and return values."""
    list_shapes = [["dircycle"]] * nb_shapes

    if draw:
        plt.figure(figsize=figsize)

    G, role_id, _ = synthetic_structsim.build_graph(
        width_basis, basis_type, list_shapes, start=0, rdm_basis_plugins=True
    )
    G = perturb([G], 0.05, id=role_id)[0]

    if feature_generator is None:
        feature_generator = featgen.ConstFeatureGen(1)
    feature_generator.gen_node_features(G)

    name = basis_type + "_" + str(width_basis) + "_" + str(nb_shapes)

    return G, role_id, name


def get_crane(basis_type, nb_shapes=80, width_basis=8, feature_generator=None, m=3, draw=True):
    """Graph with crane motifs; see BA3_loc.py for the arguments and return values."""
    list_shapes = [["crane"]] * nb_shapes

    if draw:
        plt.figure(figsize=figsize)

    G, role_id, _ = synthetic_structsim.build_graph(
        width_basis, basis_type, list_shapes, start=0, rdm_basis_plugins=True
    )
    G = perturb([G], 0.05, id=role_id)[0]

    if feature_generator is None:
        feature_generator = featgen.ConstFeatureGen(1)
    feature_generator.gen_node_features(G)

    name = basis_type + "_" + str(width_basis) + "_" + str(nb_shapes)

    return G, role_id, name


_GET_FN.update({'cycle': get_cycle, 'house': get_house, 'crane': get_crane})
