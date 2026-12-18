"""Common interface of the model adapters. An adapter trains a model with the training functions of its own directory and
returns class probabilities and edge scores per graph.
"""

import os

import numpy as np
import torch
from torch_geometric.loader import DataLoader


class BaseAdapter:
    name = 'base'

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = None

    def fit(self, train_list, val_list, input_dim, output_dim, device, seed):
        """Trains the model and keeps the best-validation checkpoint."""
        raise NotImplementedError

    def predict_proba_and_edge_score(self, batch):
        """(probs (N, num_classes), edge_score (E,) aligned with batch.edge_index) of a PyG Batch on self.device."""
        raise NotImplementedError

    def save_checkpoint(self, path, seed):
        """Saves the weights of the modules in `self._ckpt_modules`: {'model', 'seed', 'state_dicts': {module name: state_dict}}."""
        modules = getattr(self, '_ckpt_modules', None)
        if not modules:
            raise RuntimeError(f'{self.name}: fit() did not register any module to save')
        state_dicts = {name: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for name, m in modules.items()}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({'model': self.name, 'seed': int(seed), 'state_dicts': state_dicts}, path)
        return path

    @torch.no_grad()
    def evaluate_graphs(self, data_list, batch_size=64):
        """One result dict per graph, in the order of `data_list`."""
        loader = DataLoader(data_list, batch_size=batch_size, shuffle=False)
        results = []
        offset = 0
        for batch in loader:
            batch = batch.to(self.device)
            probs, edge_score = self.predict_proba_and_edge_score(batch)
            probs = np.asarray(probs)
            edge_score = np.asarray(edge_score).reshape(-1)
            edge_graph_id = batch.batch[batch.edge_index[0]].detach().cpu().numpy()

            for g in range(batch.num_graphs):
                data = data_list[offset + g]
                mask = edge_graph_id == g
                results.append({
                    'probs': probs[g],
                    'edge_score': edge_score[mask],
                    'is_core_edge': data.is_core_edge.numpy(),
                    'core_edge_id': data.core_edge_id.numpy(),
                    'canonical_edge_id': data.canonical_edge_id.numpy(),
                    'y': int(data.y.item()),
                    'pair_id': int(data.pair_id.item()),
                    'context_id': int(data.context_id.item()),
                    'num_core_edges': int(data.num_core_edges.item()),
                })
            offset += batch.num_graphs
        return results
