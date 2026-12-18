# From Discovering Invariant Rationales for Graph Neural Networks

import os.path as osp
import random

import torch
import numpy as np
from pathlib import Path
from torch_geometric.data import InMemoryDataset, Data

try:
    from .gen_spmotif import gen_dataset, CLASS_MOTIFS, CLASS_BASES
except:
    from gen_spmotif import gen_dataset, CLASS_MOTIFS, CLASS_BASES


class SPMotif(InMemoryDataset):
    """SPMotif dataset. `b` controls how strongly each class is correlated with its matching basis in the train and validation
    splits; the test split does not depend on it.

    `download` generates the bias-independent pools train_pool.npy / val_pool.npy and test.npy once; `process` slices the pool
    for the given `b`.
    """

    splits = ['train', 'val', 'test']
    POOLED_MODES = ('train', 'val')

    def __init__(self, root, b, mode, transform=None, pre_transform=None, pre_filter=None):
        assert mode in self.splits
        self.b = b
        self.mode = mode
        super(SPMotif, self).__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return ['train_pool.npy', 'val_pool.npy', 'test.npy']

    @property
    def processed_file_names(self):
        # the processed files of the pooled splits are keyed by the bias; the test split has a single file
        if self.mode in self.POOLED_MODES:
            return ['SPMotif_{}_b{}.pt'.format(self.mode, self.b)]
        return ['SPMotif_{}.pt'.format(self.mode)]

    def download(self):
        print('[INFO] Generating SPMotif dataset...')
        gen_dataset(Path(self.raw_dir))

    def _build_data(self, edge_index, ground_truth, role_id, y):
        edge_index = torch.from_numpy(edge_index).long()
        node_idx = torch.unique(edge_index)
        assert node_idx.max() == node_idx.size(0) - 1

        x = torch.rand((node_idx.size(0), 4))
        edge_attr = torch.ones(edge_index.size(1), 1)
        y = torch.tensor(y, dtype=torch.long).reshape(-1)

        node_label = torch.tensor(role_id, dtype=torch.float)
        node_label[node_label != 0] = 1
        edge_label = torch.tensor(ground_truth, dtype=torch.float)

        return Data(x=x, y=y, edge_index=edge_index, edge_attr=edge_attr,
                    node_label=node_label, edge_label=edge_label)

    def _pool_entries(self):
        """Slice of `{mode}_pool.npy` for bias b: per class, a fraction b on the matching basis and (1 - b) / 2 on each of the others.
        `round` instead of `int` avoids losing a graph to floating-point truncation (e.g. b = 0.9)."""
        pool = np.load(osp.join(self.raw_dir, '{}_pool.npy'.format(self.mode)), allow_pickle=True).item()
        per_class = len(next(iter(pool[0].values())))  # matching-basis cell size for class 0

        entries = []
        for class_idx, motif_type in enumerate(CLASS_MOTIFS):
            matching_basis = CLASS_BASES[class_idx]
            for basis_type in CLASS_BASES:
                n = round(per_class * self.b) if basis_type == matching_basis else round(per_class * (1 - self.b) / 2)
                for edge_index, ground_truth, role_id in pool[class_idx][basis_type][:n]:
                    entries.append((edge_index, ground_truth, role_id, class_idx))
        random.shuffle(entries)
        return entries

    def _fixed_entries(self):
        edge_index_list, label_list, ground_truth_list, role_id_list, pos = np.load(
            osp.join(self.raw_dir, '{}.npy'.format(self.mode)), allow_pickle=True)
        return [(edge_index, ground_truth, role_id, y)
                for edge_index, y, ground_truth, role_id, p in zip(edge_index_list, label_list, ground_truth_list, role_id_list, pos)]

    def process(self):
        raw_entries = self._pool_entries() if self.mode in self.POOLED_MODES else self._fixed_entries()

        data_list = []
        for edge_index, ground_truth, role_id, y in raw_entries:
            data = self._build_data(edge_index, ground_truth, role_id, y)
            if self.pre_filter is not None and not self.pre_filter(data):
                continue
            if self.pre_transform is not None:
                data = self.pre_transform(data)
            data_list.append(data)

        torch.save(self.collate(data_list), self.processed_paths[0])
