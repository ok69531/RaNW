"""Converts the PyG graph splits of module.load_dataset.get_split into cell complexes, so that TopInG trains on the same
train / validation / test partitions as the other models.
"""

import torch
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data.dataloader import default_collate

from cell_complex import Cochain, Complex, ComplexBatch
from cell_utils import convert_graph_dataset_with_rings

MAX_DIM = 2  # vertices / edges / 2-cells (rings)


class _Collater:
    def __init__(self, max_dim=MAX_DIM):
        self.max_dim = max_dim

    def __call__(self, batch):
        elem = batch[0]
        if isinstance(elem, Complex):
            return ComplexBatch.from_complex_list(batch, max_dim=self.max_dim)
        elif isinstance(elem, torch.Tensor):
            return default_collate(batch)
        raise TypeError('ComplexDataLoader found invalid type: {}'.format(type(elem)))


class ComplexDataLoader(torch.utils.data.DataLoader):
    """DataLoader that collates `Complex` objects into a `ComplexBatch`."""

    def __init__(self, dataset, batch_size=1, shuffle=False, max_dim=MAX_DIM, **kwargs):
        kwargs.pop('collate_fn', None)
        super().__init__(dataset, batch_size=batch_size, shuffle=shuffle,
                         collate_fn=_Collater(max_dim), **kwargs)


class _ComplexListDataset(TorchDataset):
    def __init__(self, complexes):
        self.complexes = complexes

    def __len__(self):
        return len(self.complexes)

    def __getitem__(self, idx):
        return self.complexes[idx]


def to_complex_dataset(graph_list, args, v_label, e_label):
    """List of `Complex` objects with 2-cells for the rings of up to `args.max_ring_size` nodes.
    v_label / e_label: carry the ground-truth `node_label` / `edge_label` through the conversion."""
    # only the OGB datasets use edge features; otherwise no 1-cell features are created
    use_edge_attr = 'ogb' in args.dataset
    complexes, dimension, num_features = convert_graph_dataset_with_rings(
        graph_list,
        max_ring_size=args.max_ring_size,
        include_down_adj=args.include_down_adj,
        init_method=args.init_method,
        init_edges=use_edge_attr,
        init_rings=False,
        n_jobs=args.n_jobs,
        v_label=v_label,
        e_label=e_label,
    )
    return _ComplexListDataset(complexes), dimension, num_features


def get_complex_loaders(train, val, test, args, v_label, e_label):
    """(train_loader, val_loader, test_loader, x_dim, edge_attr_dim) of the converted splits."""
    train_ds, _, _ = to_complex_dataset(train, args, v_label, e_label)
    val_ds, _, _ = to_complex_dataset(val, args, v_label, e_label)
    test_ds, _, _ = to_complex_dataset(test, args, v_label, e_label)

    x_dim = test_ds[0].nodes.x.shape[1]
    edge_attr_dim = 0 if test_ds[0].edges is None or test_ds[0].edges.x is None else test_ds[0].edges.x.shape[1]

    train_loader = ComplexDataLoader(train_ds, batch_size=args.batch_size, shuffle=True, max_dim=MAX_DIM)
    val_loader = ComplexDataLoader(val_ds, batch_size=args.batch_size, shuffle=False, max_dim=MAX_DIM)
    test_loader = ComplexDataLoader(test_ds, batch_size=args.batch_size, shuffle=False, max_dim=MAX_DIM)

    return train_loader, val_loader, test_loader, x_dim, edge_attr_dim
