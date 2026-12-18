import pickle

import os
import numpy as np
from tqdm import tqdm

import rdkit.Chem as Chem

import networkx as nx

import torch
from torch.utils.data import random_split
from torch_geometric.utils import dense_to_sparse
from torch_geometric.data import Data, InMemoryDataset, download_url
from torch_geometric.datasets import TUDataset, MNISTSuperpixels

from ogb.graphproppred import PygGraphPropPredDataset

from .utils import set_seed
from .feature_expansion import FeatureExpander
from spmotif_gen.spmotif import SPMotif


class SPMotifSplits:
    """Container with the train / val / test splits of SPMotif (spmotif_gen/)."""

    def __init__(self, train, val, test):
        self.train = train
        self.val = val
        self.test = test
        self.num_features = train.num_features
        self.num_classes = train.num_classes


def get_dataset(root, args):
    dataset_name = args.dataset
    explainable_tud_names = ['MUTAG', 'Mutagenicity']
    tud_names = ['PROTEINS', 'DD', 'NCI1']
    tud_feat_expand_names = ['IMDB-BINARY', 'IMDB-MULTI', 'COLLAB', 'REDDIT-BINARY']
    zinc_names = ['qed', 'hlm', 'rlm', 'mlm', 'drd2']
    syn_names = ['BA-2motif']
    ba_house_grid_names = ['BA-HouseGrid', 'BA-HouseAndGrid', 'BA-HouseOrGrid']
    multilabel_data = ['ogbg-molclintox', 'ogbg-molsider', 'ogbg-moltox21', 'ogbg-moltoxcast']

    if dataset_name in explainable_tud_names:
        multi_label = False
        return ExplainableMUTAGDataset(root, dataset_name), multi_label
    elif dataset_name in tud_names:
        multi_label = False
        return TUDataset(root, dataset_name), multi_label
    elif dataset_name in tud_feat_expand_names:
        multi_label = False
        pre_transform = FeatureExpander().transform
        return TUDataset(root, dataset_name, pre_transform=pre_transform), multi_label
    elif dataset_name in zinc_names:
        multi_label = False
        return ZincDataset(root, dataset_name), multi_label
    elif dataset_name in syn_names:
        multi_label = False
        return BA2MotifDataset(root, dataset_name), multi_label
    elif dataset_name in ba_house_grid_names:
        multi_label = False
        num_graphs = getattr(args, 'num_graphs', 2000)
        width_basis = getattr(args, 'width_basis', 20)
        return BAHouseGridDataset(root, dataset_name, num_graphs=num_graphs, width_basis=width_basis, seed=0), multi_label
    elif dataset_name == 'MNIST':
        multi_label = False
        return MNISTGraphDataset(os.path.join(root, 'MNIST')), multi_label
    elif dataset_name == 'benzene':
        multi_label = False
        return BenzeneDataset(root), multi_label
    elif dataset_name in multilabel_data:
        multi_label = True
        return PygGraphPropPredDataset(dataset_name, root), multi_label
    elif dataset_name == 'spmotif':
        multi_label = False
        set_seed(args.run_seed)
        spmotif_root = os.path.join(root, 'spmotif')
        train = SPMotif(spmotif_root, b=args.bias, mode='train')
        val = SPMotif(spmotif_root, b=args.bias, mode='val')
        test = SPMotif(spmotif_root, b=args.bias, mode='test')
        return SPMotifSplits(train, val, test), multi_label
    else:
        multi_label = False
        return PygGraphPropPredDataset(dataset_name, root), multi_label


def get_split(dataset, args, seed):
    """Train / validation / test split shared by every model:
      * OGB datasets: the official split;
      * spmotif: the pre-generated splits of spmotif_gen/;
      * all others: a random `train_frac` / `val_frac` split seeded with `seed`."""
    if 'ogb' in args.dataset:
        split_idx = dataset.get_idx_split()
        train = dataset[split_idx['train']]
        val = dataset[split_idx['valid']]
        test = dataset[split_idx['test']]
    elif args.dataset == 'spmotif':
        train, val, test = dataset.train, dataset.val, dataset.test
    else:
        num_train = int(len(dataset) * args.train_frac)
        num_val = int(len(dataset) * args.val_frac)
        num_test = len(dataset) - num_train - num_val
        train, val, test = random_split(
            dataset, lengths=[num_train, num_val, num_test],
            generator=torch.Generator().manual_seed(seed))
    return train, val, test


def edge_mask_from_node_mask(node_mask, edge_index):
    """An edge belongs to the rationale iff both of its endpoints do."""
    node_numbers = node_mask.nonzero(as_tuple=True)[0]
    src_in, dst_in = torch.isin(edge_index[0], node_numbers), torch.isin(edge_index[1], node_numbers)
    return (src_in & dst_in).float()


# ---------------------- MUTAG / Mutagenicity ground truth ---------------------- #
def detect_no2_nh2_mask(node_symbols, edge_index):
    """NO2 / NH2 rationale: an N atom bonded to two O's (nitro group) or two H's (amine group), with its O / H neighbors."""
    num_nodes = len(node_symbols)
    neighbors = [[] for _ in range(num_nodes)]
    for u, v in edge_index.t().tolist():
        neighbors[u].append(v)

    node_mask = torch.zeros(num_nodes, dtype=torch.float)
    for node in range(num_nodes):
        if node_symbols[node] != 'N':
            continue
        nbrs = neighbors[node]
        o_count = sum(1 for nb in nbrs if node_symbols[nb] == 'O')
        h_count = sum(1 for nb in nbrs if node_symbols[nb] == 'H')
        if o_count == 2 or h_count == 2:
            node_mask[node] = 1.0
            for nb in nbrs:
                if node_symbols[nb] in ('O', 'H'):
                    node_mask[nb] = 1.0
    return node_mask


class ExplainableMUTAGDataset(InMemoryDataset):
    """MUTAG / Mutagenicity with the NO2 / NH2 ground truth as `node_label` / `edge_label`."""

    NODE_TYPES = {
        'MUTAG': {0: 'C', 1: 'N', 2: 'O', 3: 'F', 4: 'I', 5: 'Cl', 6: 'Br'},
        'Mutagenicity': {0: 'C', 1: 'O', 2: 'Cl', 3: 'H', 4: 'N', 5: 'F', 6: 'Br',
                         7: 'S', 8: 'P', 9: 'I', 10: 'Na', 11: 'K', 12: 'Li', 13: 'Ca'},
    }

    def __init__(self, root, dataset_name, transform=None, pre_transform=None):
        self.root = root
        self.dataset_name = dataset_name
        super(ExplainableMUTAGDataset, self).__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def processed_dir(self):
        return os.path.join(self.root, self.dataset_name, 'processed_explainable')

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ['data.pt']

    def download(self):
        pass

    def process(self):
        base = TUDataset(self.root, self.dataset_name)
        node_dict = self.NODE_TYPES[self.dataset_name]

        data_list = []
        for data in base:
            node_types = data.x.argmax(dim=-1).tolist()
            node_symbols = [node_dict[t] for t in node_types]
            node_mask = detect_no2_nh2_mask(node_symbols, data.edge_index)

            data = data.clone()
            data.node_label = node_mask
            data.edge_label = edge_mask_from_node_mask(node_mask.bool(), data.edge_index)
            data_list.append(data)

        torch.save(self.collate(data_list), self.processed_paths[0])


# ----------------------- Interpretation Data ----------------------- #
def get_mol(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return mol


def preprocess_zinc_data(mol, pairs, dataset_name):
    smiles = pairs[0]
    props = float(pairs[1])
    processed = {}
    processed['smiles'] = smiles
    processed['value'] = props

    if dataset_name == 'qed':
        if props > 0.85: processed['label'] = 1
        else: processed['label'] = 0
    elif dataset_name == 'drd2':
        if props > 0.5: processed['label'] = 1
        else: processed['label'] = 0
    else:
        if props > 2: processed['label'] = 1
        else: processed['label'] = 0

    edge = []
    for bond in mol.GetBonds():
        edge.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
    processed['edges'] = edge

    node = {}
    for atom in mol.GetAtoms():
        node[str(atom.GetIdx())] = atom.GetSymbol()
    processed['features'] = node

    return processed


def read_zinc_data(root, dataset_name):
    path = os.path.join(root, dataset_name, 'raw', dataset_name.lower() + '.txt')

    with open(path, 'r') as f:
        tmp = f.readlines()
    data = [i.split(' ') for i in tmp]

    processed_data = []

    for pairs in data:
        mol = get_mol(pairs[0])

        if mol is not None:
            processed = preprocess_zinc_data(mol, pairs, dataset_name)
            processed_data.append(processed)

    return processed_data


class ZincDataset(InMemoryDataset):
    def __init__(self, root, dataset_name, transform=None, pre_transform=None, empty=False):
        self.root = root
        self.dataset_name = dataset_name

        if self.dataset_name not in ['qed', 'hlm', 'rlm', 'mlm', 'drd2']:
            raise ValueError(f'Invalid dataset: {self.dataset_name}')

        super(ZincDataset, self).__init__(root, transform, pre_transform)

        if not empty:
            if not os.path.exists(self.processed_paths[0]):
                self.preprocess()
            self.data, self.slices = torch.load(self.processed_paths[0])

    def _enumerate_graphs(self):
        self.graphs = read_zinc_data(self.root, self.dataset_name)
        self.graph_count = len(self.graphs)

        labels = set()
        features = set()
        for i in tqdm(range(self.graph_count)):
            data = self.graphs[i]
            labels = labels.union(set([data['label']]))
            features = features.union(set([val for k, v in data['features'].items() for val in v]))
        self.label_map = {v: i for i, v in enumerate(labels)}
        self.feature_map = {v: i for i, v in enumerate(features)}

    def _count_features_and_labels(self):
        self.number_of_features = len(self.feature_map)
        self.number_of_labels = len(self.label_map)

    def _create_target(self):
        target = [g['value'] for g in self.graphs]

    def _transform_edges(self, raw_data):
        edges = [[edge[0], edge[1]] for edge in raw_data['edges']]
        edges = edges + [[edge[1], edge[0]] for edge in raw_data['edges']]
        return torch.t(torch.LongTensor(edges))

    def _transform_features(self, raw_data):
        number_of_nodes = len(raw_data['features'])
        feature_matrix = np.zeros((number_of_nodes, self.number_of_features))
        index1 = [int(n) for n, feats in raw_data['features'].items() for f in feats]
        index2 = [int(self.feature_map[f]) for n, feats in raw_data['features'].items() for f in feats]
        feature_matrix[index1, index2] = 1.
        return torch.FloatTensor(feature_matrix)

    def _data_transform(self, raw_data):
        clean_data = Data(x=self._transform_features(raw_data),
                          edge_index=self._transform_edges(raw_data),
                          y=raw_data['value'],
                          y_cat=raw_data['label'],
                          smmiles=raw_data['smiles'])
        return clean_data

    @property
    def raw_dir(self):
        return os.path.join(self.root, self.dataset_name, 'raw')

    @property
    def processed_dir(self):
        return os.path.join(self.root, self.dataset_name, 'processed')

    @property
    def processed_file_names(self):
        return ['data.pt']

    def preprocess(self):
        os.makedirs(self.processed_dir, exist_ok=True)
        self._enumerate_graphs()
        self._count_features_and_labels()
        self._create_target()

        data_list = [self._data_transform(graph) for graph in self.graphs]
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
        torch.save(self.feature_map, os.path.join(self.processed_dir, 'feature_map'))


# ---------------------------- BA-2Motifs ---------------------------- #
def read_ba2motif_data(root, dataset_name='BA-2motif'):
    with open(os.path.join(root, dataset_name, 'raw', dataset_name + '.pkl'), 'rb') as f:
        adjs, features, labels = pickle.load(f)

    data_list = []
    for i in range(adjs.shape[0]):
        edge_index = dense_to_sparse(torch.from_numpy(adjs[i]))[0]

        # ground truth: the motif (house or cycle) is the last 5 nodes of every graph
        node_label = torch.zeros(adjs[i].shape[0], dtype=torch.float)
        node_label[-5:] = 1.0
        edge_label = edge_mask_from_node_mask(node_label.bool(), edge_index)

        data_list.append(
            Data(x=torch.from_numpy(features[i]).float(),
                 edge_index=edge_index,
                 y=torch.from_numpy(np.where(labels[i])[0]),
                 node_label=node_label,
                 edge_label=edge_label)
        )

    return data_list


class BA2MotifDataset(InMemoryDataset):
    def __init__(self, root, dataset_name, transform=None, pre_transform=None):

        self.root = root
        self.dataset_name = dataset_name
        super(BA2MotifDataset, self).__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_dir(self):
        return os.path.join(self.root, self.dataset_name, 'raw')

    @property
    def processed_dir(self):
        return os.path.join(self.root, self.dataset_name, 'processed')

    @property
    def raw_file_names(self):
        return [f'{self.dataset_name}.pkl']

    @property
    def processed_file_names(self):
        return ['data.pt']

    def process(self):
        data_list = read_ba2motif_data(self.root, self.dataset_name)

        if self.pre_filter is not None:
            data_list = [self.get(idx) for idx in range(len(self))]
            data_list = [data for data in data_list if self.pre_filter(data)]

        if self.pre_transform is not None:
            data_list = [self.get(idx) for idx in range(len(self))]
            data_list = [self.pre_transform(data) for data in data_list]

        torch.save(self.collate(data_list), self.processed_paths[0])


# ---------------- BA-HouseGrid / BA-HouseAndGrid / BA-HouseOrGrid ---------------- #
# Generation procedure ported from TopoEx (https://github.com/unlimitedshaver/TopoEx,
# src/datasets/ba_house_grid.py). Node features are constant; the attached motifs are the ground truth.
#   - BA-HouseGrid    : exactly one motif per graph; label 0 = house, 1 = grid.
#   - BA-HouseAndGrid : nothing, house, grid, or both; label 1 iff both motifs are attached.
#   - BA-HouseOrGrid  : same attachment scheme; label 1 iff at least one motif is attached.

def _ba_graph(width, m, start=0, seed=None):
    G = nx.barabasi_albert_graph(width, m, seed=seed)
    mapping = {old: start + i for i, old in enumerate(sorted(G.nodes()))}
    G = nx.relabel_nodes(G, mapping)
    roles = {n: 0 for n in G.nodes()}
    return G, roles


def _house_motif(start):
    """5-node "house" motif (a square plus a roof)."""
    G = nx.Graph()
    G.add_nodes_from(range(start, start + 5))
    G.add_edges_from([
        (start, start + 1), (start + 1, start + 2),
        (start + 2, start + 3), (start + 3, start),
        (start + 4, start), (start + 4, start + 1),
    ])
    roles = {n: 1 for n in G.nodes()}
    return G, roles


def _grid_motif(start, dim=3):
    """dim x dim grid motif."""
    grid_G = nx.grid_2d_graph(dim, dim)
    grid_G = nx.convert_node_labels_to_integers(grid_G, first_label=start)
    roles = {n: 1 for n in grid_G.nodes()}
    return grid_G, roles


def _attach_motif(base_G, motif_G, attach_node, motif_entry_node):
    G = nx.compose(base_G, motif_G)
    G.add_edge(attach_node, motif_entry_node)
    return G


def _perturb_ba_edges(G, p, rng):
    """Adds random edges equal to p% of the existing edge count (matches
    TopoEx's perturb())."""
    G = G.copy()
    nodes = list(G.nodes())
    n_add = int(G.number_of_edges() * p)

    for _ in range(n_add):
        for _attempt in range(10):
            u, v = rng.choice(nodes, size=2, replace=False)
            u, v = int(u), int(v)
            if not G.has_edge(u, v):
                G.add_edge(u, v)
                break

    return G


def _build_ba_with_motifs(width_basis, motif_specs, m, rng):
    """
    motif_specs: [('house',)] or [('grid', dim)] or a list containing both.
    Attaches motifs to the BA base graph at evenly spaced points. Node ids
    0..width_basis-1 are the base graph; ids after that are the motifs in
    attachment order, so x/edge_index can be built directly with no
    relabeling.

    Returns:
        G          : networkx Graph
        roles      : {node: 0 (base) or 1 (belongs to a motif)} -- the
                     binary mask used for node_label
        occurrences: [{"motif_type": "house"|"grid", "nodes": frozenset(...)}]
                     one entry per attached motif instance, so callers can
                     tell which nodes came from a house vs. a grid (needed by
                     BA-HouseAndGrid/BA-HouseOrGrid to know which subgraph
                     actually contains a house vs. a grid).
    """
    seed = int(rng.integers(0, 1_000_000))
    G, roles = _ba_graph(width_basis, m, start=0, seed=seed)

    base_nodes = sorted(G.nodes())
    n_shapes = len(motif_specs)

    if n_shapes > 0:
        spacing = max(1, len(base_nodes) // n_shapes)
        attach_points = [base_nodes[min(k * spacing, len(base_nodes) - 1)] for k in range(n_shapes)]
    else:
        attach_points = []

    occurrences = []
    next_id = width_basis
    for attach_node, spec in zip(attach_points, motif_specs):
        shape_type = spec[0]

        if shape_type == 'house':
            motif_G, motif_roles = _house_motif(next_id)
        elif shape_type == 'grid':
            dim = spec[1] if len(spec) > 1 else 3
            motif_G, motif_roles = _grid_motif(next_id, dim=dim)
        else:
            raise ValueError(f'Unknown motif type: {shape_type}')

        G = _attach_motif(G, motif_G, attach_node, next_id)
        roles.update(motif_roles)
        occurrences.append({'motif_type': shape_type, 'nodes': frozenset(motif_G.nodes())})
        next_id += motif_G.number_of_nodes()

    # perturb only adds random edges and never changes the node set, so the
    # node sets in occurrences stay valid after perturbing.
    G = _perturb_ba_edges(G, 0.01, rng)
    return G, roles, occurrences


def _make_ba_motif_data(width_basis, motif_specs, label, m, rng, nnf=1):
    G, roles, occurrences = _build_ba_with_motifs(width_basis, motif_specs, m, rng)

    num_nodes = G.number_of_nodes()
    node_order = sorted(G.nodes())
    assert node_order == list(range(num_nodes)), 'node ids must be contiguous 0..N-1.'

    x = torch.ones(num_nodes, nnf, dtype=torch.float)

    edges = list(G.edges())
    if len(edges) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(
            [[u, v] for u, v in edges] + [[v, u] for u, v in edges],
            dtype=torch.long,
        ).t().contiguous()

    node_label = torch.tensor([roles.get(n, 0) for n in node_order], dtype=torch.float)
    node_label = (node_label != 0).float()
    edge_label = edge_mask_from_node_mask(node_label.bool(), edge_index)

    data = Data(
        x=x,
        edge_index=edge_index,
        y=torch.tensor([label], dtype=torch.long),
        node_label=node_label,
        edge_label=edge_label,
    )
    # nodes of every attached motif
    data.true_motif_occurrences = occurrences

    return data


def build_ba_house_grid_dataset(num_graphs, width_basis, m=1, seed=0):
    """One motif per graph, house (label 0) or grid (label 1)."""
    rng = np.random.default_rng(seed)
    data_list = []

    for _ in range(num_graphs):
        is_house = rng.random() < 0.5
        label = 0 if is_house else 1
        motif_specs = [('house',)] if is_house else [('grid', 3)]
        data_list.append(_make_ba_motif_data(width_basis, motif_specs, label, m, rng))

    return data_list


def build_ba_house_and_or_grid_dataset(mode, num_graphs, width_basis, seed=0):
    """Each graph has nothing, a house, a grid, or both. The label is 1 iff both are attached (mode='and') or at least one is
    (mode='or')."""
    rng = np.random.default_rng(seed)
    motif_options = [[], [('house',)], [('grid', 3)], [('house',), ('grid', 3)]]

    if mode == 'and':
        labels = [0, 0, 0, 1]
        probs = [0.5 / 3, 0.5 / 3, 0.5 / 3, 0.5]
    elif mode == 'or':
        labels = [0, 1, 1, 1]
        probs = [0.5, 0.5 / 3, 0.5 / 3, 0.5 / 3]
    else:
        raise ValueError(f"mode must be 'and' or 'or': {mode}")

    data_list = []
    for _ in range(num_graphs):
        idx = int(rng.choice(len(motif_options), p=probs))
        m = int(rng.integers(1, 3))
        data_list.append(_make_ba_motif_data(width_basis, motif_options[idx], labels[idx], m, rng))

    return data_list


class BAHouseGridDataset(InMemoryDataset):
    """BA-HouseGrid / BA-HouseAndGrid / BA-HouseOrGrid, generated on first use. The generation settings are part of the name of
    the processed directory, so a cache of other settings is never reused."""

    NAMES = ('BA-HouseGrid', 'BA-HouseAndGrid', 'BA-HouseOrGrid')

    def __init__(self, root, dataset_name, num_graphs=2000, width_basis=20, m=1, seed=0,
                 transform=None, pre_transform=None):
        if dataset_name not in self.NAMES:
            raise ValueError(f'Unknown dataset_name: {dataset_name}')

        self.dataset_name = dataset_name
        self.num_graphs = num_graphs
        self.width_basis = width_basis
        self.m = m
        self.seed = seed
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_dir(self):
        return os.path.join(self.root, self.dataset_name, 'raw')

    @property
    def processed_dir(self):
        config = f'n{self.num_graphs}_w{self.width_basis}_m{self.m}_s{self.seed}'
        return os.path.join(self.root, self.dataset_name, f'processed_{config}')

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ['data.pt']

    def download(self):
        pass

    def process(self):
        if self.dataset_name == 'BA-HouseGrid':
            data_list = build_ba_house_grid_dataset(self.num_graphs, self.width_basis, m=self.m, seed=self.seed)
        elif self.dataset_name == 'BA-HouseAndGrid':
            data_list = build_ba_house_and_or_grid_dataset('and', self.num_graphs, self.width_basis, seed=self.seed)
        else:  # BA-HouseOrGrid
            data_list = build_ba_house_and_or_grid_dataset('or', self.num_graphs, self.width_basis, seed=self.seed)

        if self.pre_filter is not None:
            data_list = [d for d in data_list if self.pre_filter(d)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(d) for d in data_list]

        torch.save(self.collate(data_list), self.processed_paths[0])


# ---------------------------- MNIST (superpixel graphs) ---------------------------- #
class MNISTGraphDataset(InMemoryDataset):
    """The train and test sets of MNISTSuperpixels merged into one dataset, which `get_split` then splits at random."""

    def __init__(self, root, transform=None, pre_transform=None):
        self.root = root
        super(MNISTGraphDataset, self).__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ['data.pt']

    def download(self):
        pass

    def process(self):
        source_root = os.path.join(self.root, 'superpixels')
        train_dataset = MNISTSuperpixels(source_root, train=True)
        test_dataset = MNISTSuperpixels(source_root, train=False)

        data_list = []
        for data in list(train_dataset) + list(test_dataset):
            data = data.clone()
            # ground truth: superpixels with nonzero intensity, i.e. the digit stroke
            node_label = (data.x.view(-1) > 0).float()
            data.node_label = node_label
            data.edge_label = edge_mask_from_node_mask(node_label.bool(), data.edge_index)
            data_list.append(data)

        torch.save(self.collate(data_list), self.processed_paths[0])


# ---------------------------- Benzene ---------------------------- #
class BenzeneDataset(InMemoryDataset):
    """Benzene-ring classification with ground-truth explanations, from GraphXAI
    (https://github.com/mims-harvard/GraphXAI)."""

    url = 'https://github.com/mims-harvard/GraphXAI/raw/main/graphxai/datasets/real_world/benzene/benzene.npz'

    def __init__(self, root, transform=None, pre_transform=None):
        self.root = root
        super(BenzeneDataset, self).__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_dir(self):
        return os.path.join(self.root, 'benzene', 'raw')

    @property
    def processed_dir(self):
        return os.path.join(self.root, 'benzene', 'processed')

    @property
    def raw_file_names(self):
        return ['benzene.npz']

    @property
    def processed_file_names(self):
        return ['data.pt']

    def download(self):
        download_url(self.url, self.raw_dir)

    def process(self):
        raw = np.load(self.raw_paths[0], allow_pickle=True)
        att, X, y = raw['attr'], raw['X'][0], raw['y']
        labels = [int(y[i][0]) for i in range(y.shape[0])]

        data_list = []
        for i in range(len(X)):
            x = torch.from_numpy(X[i]['nodes']).float()
            edge_attr = torch.from_numpy(X[i]['edges']).float()
            edge_index = torch.stack([
                torch.from_numpy(X[i]['receivers']).long(),
                torch.from_numpy(X[i]['senders']).long(),
            ])
            y_i = torch.tensor([labels[i]], dtype=torch.long)

            node_imp = torch.from_numpy(att[i][0]['nodes']).float()
            node_label = torch.max(node_imp, dim=1)[0]
            edge_masks = [edge_mask_from_node_mask(node_imp[:, j].bool(), edge_index)
                          for j in range(node_imp.shape[1])]
            edge_label = torch.stack(edge_masks).max(dim=0)[0] if edge_masks else torch.zeros(edge_index.size(1))

            data_list.append(Data(x=x, y=y_i, edge_attr=edge_attr, edge_index=edge_index,
                                  edge_label=edge_label, node_label=node_label))

        if self.pre_filter is not None:
            data_list = [d for d in data_list if self.pre_filter(d)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(d) for d in data_list]

        torch.save(self.collate(data_list), self.processed_paths[0])
