"""Interpretation quality on the molecule property datasets (qed, hlm, rlm, mlm, drd2), which have no ground-truth rationale.

The important nodes of a molecule (min-max normalized score above a threshold; for edge scores, the end points of the important
edges) are reduced to their largest connected fragment, and the model's prediction on this fragment is compared with the true
value of the whole molecule.
"""

import os

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data, Batch

ZINC_DATASETS = {'qed', 'hlm', 'rlm', 'mlm', 'drd2'}


def is_zinc_dataset(dataset_name):
    return dataset_name in ZINC_DATASETS


def load_feature_map(dataset):
    """Reads the atom-type map from disk; ZincDataset sets it as an attribute only when it is preprocessed."""
    return torch.load(os.path.join(dataset.processed_dir, 'feature_map'))


def _min_max_normalize(x):
    x_min, x_max = x.min(), x.max()
    if (x_max - x_min).item() == 0:
        return torch.zeros_like(x)
    return (x - x_min) / (x_max - x_min)


def _important_node_indices(model, data, score_fn, level, threshold, to_batch, device):
    single_batch = to_batch([data]).to(device)
    score = score_fn(model, single_batch).detach().cpu().view(-1)
    score = _min_max_normalize(score)

    if level == 'node':
        return (score > threshold).nonzero(as_tuple=True)[0].tolist()

    # the edge order must be the one of score_fn; a custom to_batch that reorders the edges needs level='node'
    edge_index = single_batch.edge_index.cpu()
    important_edges = (score > threshold).nonzero(as_tuple=True)[0]
    if important_edges.numel() == 0:
        return []
    touched = edge_index[:, important_edges]
    return torch.unique(touched.reshape(-1)).tolist()


def _get_neighbors(atom_idx, bonds):
    return {b for bond in bonds if atom_idx in bond for b in bond if b != atom_idx}


def _get_subgraph_smiles(mol, atom_indices):
    """SMILES of the subgraph induced by atom_indices, or None if RDKit cannot process it. Atoms of rings that are only
    partly included lose their aromatic flag."""
    mol = Chem.Mol(mol)  # keep the caller's molecule unchanged
    atom_set = set(atom_indices)
    for ring in mol.GetRingInfo().AtomRings():
        if not atom_set >= set(ring):
            for atom_idx in ring:
                mol.GetAtomWithIdx(atom_idx).SetIsAromatic(False)

    editable = Chem.EditableMol(mol)
    for idx in sorted(set(range(mol.GetNumAtoms())) - atom_set, reverse=True):
        editable.RemoveAtom(idx)

    try:
        smiles = Chem.MolToSmiles(editable.GetMol())
    except Exception:
        return None
    return smiles or None


def _largest_component_smiles(mol, important_atoms):
    """SMILES of the largest connected component of important_atoms that is a valid molecule, or None."""
    bonds = [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()]
    remaining = set(important_atoms)
    best_smiles, best_size = None, 0

    while remaining:
        start = next(iter(remaining))
        cluster = {start}
        frontier = {start}
        remaining.discard(start)
        while frontier:
            new_frontier = set()
            for atom in frontier:
                for nb in _get_neighbors(atom, bonds):
                    if nb in remaining:
                        new_frontier.add(nb)
                        remaining.discard(nb)
            cluster |= new_frontier
            frontier = new_frontier

        if len(cluster) > best_size:
            smiles = _get_subgraph_smiles(mol, sorted(cluster))
            if smiles is not None:
                best_smiles, best_size = smiles, len(cluster)

    return best_smiles


def _build_fragment_data(smiles, y, feature_map, num_features):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() < 2 or mol.GetNumBonds() < 1:
        return None  # too small to be scored

    edges = []
    for bond in mol.GetBonds():
        edges.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
        edges.append([bond.GetEndAtomIdx(), bond.GetBeginAtomIdx()])
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    x = torch.zeros(mol.GetNumAtoms(), num_features)
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in feature_map:
            return None  # atom type not seen in the dataset
        x[atom.GetIdx(), feature_map[symbol]] = 1.

    return Data(x=x, edge_index=edge_index, y=torch.tensor([float(y)], dtype=torch.float))


@torch.no_grad()
def zinc_interpretation_score(model, test_graphs, score_fn, level, predict_fn, feature_map,
                               device, batch_size=128, threshold=0.5, to_batch=None):
    """(mean, std) of |prediction on the rationale fragment - true value| over the molecules with a usable fragment, or
    (None, None). Lower is better.

    to_batch(list[Data]) collates graphs into the batch type of `score_fn` / `predict_fn` (default: PyG `Batch`)."""
    if to_batch is None:
        to_batch = Batch.from_data_list

    model.eval()
    num_features = len(feature_map)
    fragments = []

    for data in test_graphs:
        important = _important_node_indices(model, data, score_fn, level, threshold, to_batch, device)
        if not important:
            continue

        mol = Chem.MolFromSmiles(data.smmiles)
        if mol is None:
            continue

        smiles = _largest_component_smiles(mol, important)
        if smiles is None:
            continue

        frag = _build_fragment_data(smiles, data.y, feature_map, num_features)
        if frag is not None:
            fragments.append(frag)

    if not fragments:
        return None, None

    abs_errors = []
    for i in range(0, len(fragments), batch_size):
        batch = to_batch(fragments[i:i + batch_size]).to(device)
        preds = predict_fn(model, batch).view(-1)
        true = batch.y.view(-1)
        abs_errors.append((preds - true).abs().cpu())

    abs_errors = torch.cat(abs_errors).numpy()
    # NaN marks fragments that the model cannot process
    abs_errors = abs_errors[~np.isnan(abs_errors)]
    if abs_errors.size == 0:
        return None, None
    return float(np.mean(abs_errors)), float(np.std(abs_errors))
