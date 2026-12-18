"""Interpretation AUC: ROC-AUC of a model's edge or node importance against the ground-truth rationale
(`edge_label` / `node_label`, attached by module/load_dataset.py).

`score_fn(model, batch)` returns one score per column of `batch.edge_index` (level='edge') or per node (level='node').
"""

import torch
from sklearn.metrics import roc_auc_score

INTERPRETABLE_DATASETS = {
    'MUTAG', 'Mutagenicity', 'BA-2motif', 'spmotif', 'benzene', 'MNIST',
    'BA-HouseGrid', 'BA-HouseAndGrid', 'BA-HouseOrGrid',
}


def has_ground_truth(dataset_name):
    return dataset_name in INTERPRETABLE_DATASETS


@torch.no_grad()
def interpretation_auc(model, data_loader, device, score_fn, level):
    """Returns None if undefined (no labels, or only one class in the pooled ground truth)."""
    model.eval()
    all_scores, all_labels = [], []

    for batch in data_loader:
        batch = batch.to(device)
        label = getattr(batch, f'{level}_label', None)
        if label is None:
            continue
        scores = score_fn(model, batch)
        all_scores.append(scores.detach().cpu().view(-1))
        all_labels.append(label.detach().cpu().view(-1))

    if not all_scores:
        return None

    scores = torch.cat(all_scores).numpy()
    labels = torch.cat(all_labels).numpy()
    if len(set(labels.tolist())) < 2:
        return None
    return roc_auc_score(labels, scores)
