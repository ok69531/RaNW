"""Sanity checks of the context-swap simulation. Every violated check of the data or the metrics raises an error."""

import collections

import numpy as np
import torch

from simulation.metrics.recall import topk_core_edge_ids
from simulation.metrics.context_sensitivity import canonical_record

from simulation.data.common import EDGE_TYPE_TO_ID
from simulation.data.context_swap import FAMILY_NAMES, SEEN_FAMILIES, SPLIT_IDS, matched_family
from simulation.data.motifs import NUM_CORE_NODES, core_canonical_edges


class SimulationConstructionError(RuntimeError):
    """An invariant of the dataset construction is violated."""


def _core_edge_dict(data):
    ei = data.edge_index.numpy()
    core_mask = data.is_core_edge.numpy() > 0.5
    return {int(k): (min(int(u), int(v)), max(int(u), int(v)))
            for u, v, c, k in zip(ei[0], ei[1], core_mask, data.core_edge_id.numpy()) if c}


def check_node_features(dataset, log):
    """Node features are the constant ones vector, so they carry no information on the core, the context or the label."""
    for split in ('train', 'val', 'test'):
        for g in dataset[split]:
            if not torch.equal(g.x, torch.ones_like(g.x)):
                raise SimulationConstructionError(f'{split}: node features are not constant ones')
    log('Check F (all node features are the constant ones vector): PASS')


def check_training_distribution(dataset, cfg, log, sigmas=3.5, floor=0.02):
    """In train and val, the distribution of the context families per class matches rho and (1 - rho) / 2 within `sigmas` binomial
    standard errors (and at least `floor`)."""
    for split in ('train', 'val'):
        rho = cfg.rho if (split == 'train' or cfg.val_same_dist_as_train) else 1.0 / len(SEEN_FAMILIES)
        counts = collections.Counter((int(g.y.item()), int(g.context_family_id.item())) for g in dataset[split])
        for y in range(cfg.num_classes):
            total = sum(counts[(y, f)] for f in range(len(FAMILY_NAMES)))
            parts = []
            for f in SEEN_FAMILIES:
                target = rho if f == matched_family(y) else (1.0 - rho) / (len(SEEN_FAMILIES) - 1)
                emp = counts[(y, f)] / total
                tol = max(floor, sigmas * (target * (1 - target) / total) ** 0.5)
                parts.append(f'{FAMILY_NAMES[f]} {emp:.3f}(target {target:.2f})')
                if abs(emp - target) > tol:
                    raise SimulationConstructionError(
                        f'{split} class {y}: P({FAMILY_NAMES[f]}) = {emp:.3f}, target {target:.3f} (tol {tol:.3f})')
            log(f'  {split} class {y}: ' + ', '.join(parts))
    log(f'Check D (train/val context distribution matches rho={cfg.rho}): PASS')


def check_no_unseen_in_train_val(dataset, log):
    """Tree / RGG / SBM never occur in train or val."""
    for split in ('train', 'val'):
        fams = {int(g.context_family_id.item()) for g in dataset[split]}
        if not fams <= set(SEEN_FAMILIES):
            raise SimulationConstructionError(
                f'{split} contains unseen context families {[FAMILY_NAMES[f] for f in sorted(fams - set(SEEN_FAMILIES))]}')
        if any(int(g.is_seen.item()) != 1 for g in dataset[split]):
            raise SimulationConstructionError(f'{split}: a graph is not flagged seen')
    log('Check U (Tree/RGG/SBM absent from train and val; only ER/BA/WS): PASS')


def check_test_pairing(dataset, cfg, log):
    """Every test core occurs in exactly the six contexts with identical label, core and bridge rule, and every (class, family)
    occurs num_test_core_per_class times."""
    pairs = dataset['test_pairs']
    bridge_id = EDGE_TYPE_TO_ID['bridge']
    for pid, graphs in pairs.items():
        if [int(g.context_family_id.item()) for g in graphs] != list(range(len(FAMILY_NAMES))):
            raise SimulationConstructionError(f'pair {pid}: context families are not exactly {FAMILY_NAMES}')
        ref = graphs[0]
        ref_edges = _core_edge_dict(ref)
        if ref_edges != {i: e for i, e in enumerate(core_canonical_edges(int(ref.y.item())))}:
            raise SimulationConstructionError(f'pair {pid}: core edges differ from the canonical {int(ref.y.item())} core')
        for g, f in zip(graphs, range(len(FAMILY_NAMES))):
            if int(g.y.item()) != int(ref.y.item()) or int(g.pair_id.item()) != pid:
                raise SimulationConstructionError(f'pair {pid}: label / pair_id differs across contexts')
            if _core_edge_dict(g) != ref_edges or not torch.equal(g.x[:NUM_CORE_NODES], ref.x[:NUM_CORE_NODES]):
                raise SimulationConstructionError(f'pair {pid}: core edges / core_edge_id / core features differ across contexts')
            ei, t = g.edge_index.numpy(), g.context_edge_type.numpy()
            bridges = {(min(int(u), int(v)), max(int(u), int(v))) for u, v, ty in zip(ei[0], ei[1], t) if ty == bridge_id}
            if bridges != {(0, NUM_CORE_NODES)}:
                raise SimulationConstructionError(f'pair {pid} {FAMILY_NAMES[f]}: bridge is {bridges}, expected {{(0, {NUM_CORE_NODES})}}')
            if int(g.is_seen.item()) != int(f in SEEN_FAMILIES) or int(g.split_id.item()) != SPLIT_IDS['test']:
                raise SimulationConstructionError(f'pair {pid} {FAMILY_NAMES[f]}: seen flag / split metadata is wrong')
            if int(g.x.shape[0]) != NUM_CORE_NODES + cfg.context_num_nodes:
                raise SimulationConstructionError(f'pair {pid} {FAMILY_NAMES[f]}: wrong node count {int(g.x.shape[0])}')
    counts = collections.Counter((int(g.y.item()), int(g.context_family_id.item())) for g in dataset['test'])
    expected = cfg.num_test_core_per_class
    bad = {k: v for k, v in counts.items() if v != expected}
    if bad or len(counts) != cfg.num_classes * len(FAMILY_NAMES):
        raise SimulationConstructionError(f'test (class, family) counts are not all {expected}: {dict(counts)}')
    seen_n = sum(1 for g in dataset['test'] if int(g.is_seen.item()))
    log(f'Check P ({len(pairs)} test pairs x {len(FAMILY_NAMES)} contexts = {len(dataset["test"])} graphs: same label/core/'
        f'features/bridge, context only differs; every class meets every family {expected}x; '
        f'Seen {seen_n} / Unseen {len(dataset["test"]) - seen_n} graphs): PASS')


def log_context_statistics(dataset, log):
    """Nodes, edges and average degree of each context family."""
    by_fam = collections.defaultdict(list)
    for g in dataset['train'] + dataset['val'] + dataset['test']:
        by_fam[int(g.context_family_id.item())].append((int(g.context_num_edges.item()), float(g.context_avg_degree.item())))
    for f in sorted(by_fam):
        e, d = np.array(by_fam[f]).T
        log(f'  context {FAMILY_NAMES[f]:5s} ({"seen" if f in SEEN_FAMILIES else "unseen"}): '
            f'edges {e.mean():5.1f}, avg degree {d.mean():.2f}')


def run_data_checks(dataset, cfg, log=print):
    log('--- Sanity checks (data) ---')
    check_node_features(dataset, log)
    check_training_distribution(dataset, cfg, log)
    check_no_unseen_in_train_val(dataset, log)
    check_test_pairing(dataset, cfg, log)
    log_context_statistics(dataset, log)
    log('--- Data sanity checks: ALL PASS ---')
    return True


def check_reproducibility(cfg, log=print):
    """Building the dataset twice from the same data_seed gives identical graphs."""
    from simulation.data.context_swap import build_context_swap_dataset
    a, b = build_context_swap_dataset(cfg), build_context_swap_dataset(cfg)
    for split in ('train', 'val', 'test'):
        if len(a[split]) != len(b[split]):
            raise SimulationConstructionError(f'reproducibility: {split} sizes differ between two builds')
        for ga, gb in zip(a[split], b[split]):
            if not all(torch.equal(getattr(ga, k), getattr(gb, k))
                       for k in ('x', 'edge_index', 'y', 'pair_id', 'context_id', 'context_family_id', 'is_core_edge')):
                raise SimulationConstructionError(f'reproducibility: {split} graphs differ between two builds '
                                                  f'with data_seed={cfg.data_seed}')
    log(f'Check R (two builds with data_seed={cfg.data_seed} are identical): PASS')


def check_edge_score_alignment_via_evaluate(model_name, adapter, sample_data, log):
    """`adapter.evaluate_graphs` returns one score per canonical edge id, and every core edge is present."""
    results = adapter.evaluate_graphs(sample_data, batch_size=1)
    ok_shape = True
    ok_mapping = True
    for r in results:
        if r['edge_score'].shape[0] != r['canonical_edge_id'].shape[0]:
            ok_shape = False
            log(f'  [FAIL] {model_name}: edge_score has {r["edge_score"].shape[0]} entries, '
                f'canonical_edge_id has {r["canonical_edge_id"].shape[0]}')
            continue
        seen_core_ids = set(r['core_edge_id'][r['is_core_edge'] > 0.5].tolist())
        if seen_core_ids != set(range(r['num_core_edges'])):
            ok_mapping = False
            log(f'  [FAIL] {model_name}: core_edge_id coverage {sorted(seen_core_ids)} '
                f'!= expected {list(range(r["num_core_edges"]))}')
    log(f'Check 6b ({model_name}: edge_score aligned with canonical_edge_id): {"PASS" if ok_shape else "FAIL"}')
    log(f'Check 7b ({model_name}: core-edge mapping complete): {"PASS" if ok_mapping else "FAIL"}')
    return ok_shape and ok_mapping
