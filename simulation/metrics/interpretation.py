"""Prediction accuracy and interpretation ROC-AUC."""

import numpy as np
from sklearn.metrics import roc_auc_score


def accuracy(results):
    preds = np.array([np.argmax(r['probs']) for r in results])
    labels = np.array([r['y'] for r in results])
    return float((preds == labels).mean())


def interpretation_auc(records):
    """Per-graph ROC-AUC of the edge scores (core edge = positive), averaged over graphs. `records`: canonical_record outputs."""
    aucs = [roc_auc_score(rec['is_core'], rec['scores']) for rec in records if 0 < rec['is_core'].sum() < len(rec['is_core'])]
    return float(np.mean(aucs)) if aucs else None


def interpretation_auc_pooled(results):
    """One ROC-AUC over the directed edges of all graphs pooled together."""
    scores = np.concatenate([r['edge_score'] for r in results])
    labels = np.concatenate([r['is_core_edge'] for r in results])
    if len(set(labels.tolist())) < 2:
        return None
    return float(roc_auc_score(labels, scores))
