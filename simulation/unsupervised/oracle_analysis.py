"""Does the frozen GAE encoder represent the structure of the ground-truth rationales?

For every test graph three embeddings z = pool_graph(get_emb(data, edge_atten=M)) of the same encoder are compared:

    full     M = 1 on every edge
    random   M = 1 on as many random undirected edges as the rationale has
    oracle   M = 1 on the ground-truth core edges, 0 elsewhere

    python -m simulation.unsupervised.oracle_analysis

Output, in simulation/unsupervised/output/oracle_analysis/:
    embeddings.pt            graph embeddings with metadata
    metrics.csv              class / context separability per condition and setting
    pairwise_distances.csv   mean distances by class and context
    pca_results.csv          2-D PCA per condition
    mask_diagnostics.json    checks of the masked forward pass
    tsne_seen, tsne_unseen, tsne_comparison (.png, .pdf)
"""

# %%
import argparse
import itertools
import json
import logging
import os
import sys

# the repository root must be on sys.path, but not this folder (its model.py would hide the package `model`)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
sys.path[:] = [_REPO_ROOT] + [p for p in sys.path if os.path.abspath(p or '.') not in (_THIS_DIR, _REPO_ROOT)]

import simulation  # noqa: F401, E402  (graph_tool before torch, see simulation/main.py)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import roc_auc_score, silhouette_score  # noqa: E402
from torch_geometric.data import Data  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from simulation import plot_tsne as base  # noqa: E402  (style of the t-SNE figures)
from simulation.config import SimConfig  # noqa: E402
from simulation.data import dataset_cache_path, load_or_build_dataset  # noqa: E402
from simulation.unsupervised.model import load_pretrained_encoder  # noqa: E402

CONDITIONS = ['full', 'random', 'oracle']
TITLES = {'full': 'Full graph', 'random': 'Random subgraph', 'oracle': 'Oracle rationale'}
SETTINGS = {'seen': base.SEEN_FAMILIES, 'unseen': base.UNSEEN_FAMILIES}
TOL = 1e-4  # embeddings closer than this (largest absolute difference) count as equal


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--encoder', default=os.path.join(_THIS_DIR, 'output', 'encoder.pt'))
    parser.add_argument('--out_dir', default=os.path.join(_THIS_DIR, 'output', 'oracle_analysis'))
    parser.add_argument('--random_seed', type=int, default=0, help='seed of the random subgraphs')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--knn', type=int, default=10)
    args, _unknown = parser.parse_known_args()  # a Jupyter kernel passes its own arguments
    return args


# masks and forward pass
def edge_mask(g, condition, random_seed):
    """(E,) mask of the condition, one value per entry of g.edge_index."""
    if condition == 'full':
        return torch.ones(g.edge_index.size(1))
    if condition == 'oracle':
        return g.is_core_edge.float().clone()
    ids = np.unique(g.canonical_edge_id.numpy())  # both directions share the id
    rng = np.random.default_rng([random_seed, int(g.pair_id), int(g.context_id)])
    chosen = rng.choice(ids, size=int(g.num_core_edges), replace=False)
    return torch.from_numpy(np.isin(g.canonical_edge_id.numpy(), chosen)).float()


@torch.no_grad()
def forward(encoder, graphs, masks, batch_size, pool=True):
    """z (N, d) of the graphs with the given edge masks; pool=False: the list of node embeddings instead."""
    items = [Data(x=g.x, edge_index=g.edge_index, edge_atten=m) for g, m in zip(graphs, masks)]
    out = []
    for batch in DataLoader(items, batch_size=batch_size, shuffle=False):
        h = encoder.get_emb(batch, edge_atten=batch.edge_atten)
        if pool:
            out.append(encoder.pool_graph(h, batch.batch))
        else:
            out.extend(h[batch.ptr[i]:batch.ptr[i + 1]] for i in range(batch.num_graphs))
    return torch.cat(out) if pool else out


def core_graph(g):
    """(Data with only the core nodes and edges of g, core node ids in g)."""
    edges = g.edge_index[:, g.is_core_edge.bool()]
    nodes = torch.unique(edges)
    new_id = torch.full((g.num_nodes,), -1, dtype=torch.long)
    new_id[nodes] = torch.arange(len(nodes))
    return Data(x=g.x[nodes], edge_index=new_id[edges]), nodes


# metrics
def distinct_groups(z, tol=TOL):
    """Group index per row; rows connected by max |difference| <= tol form a group."""
    close = torch.cdist(z, z, p=float('inf')) <= tol
    group = np.full(len(z), -1)
    for i in range(len(z)):
        if group[i] < 0:
            stack = [i]
            group[i] = group.max() + 1
            while stack:
                j = stack.pop()
                for k in torch.nonzero(close[j]).flatten().tolist():
                    if group[k] < 0:
                        group[k] = group[i]
                        stack.append(k)
    return group


def knn_agreement(dist, labels, k):
    """Mean share of the k nearest neighbours with the same label; ties at the k-th distance are counted in expectation."""
    shares = []
    for i in range(len(labels)):
        d, same = np.delete(dist[i], i), np.delete(labels, i) == labels[i]
        kth = np.partition(d, k - 1)[k - 1]
        closer, tied = d < kth - TOL, np.abs(d - kth) <= TOL
        shares.append((same[closer].sum() + (k - closer.sum()) * same[tied].mean()) / k)
    return float(np.mean(shares))


def explained_by(z, labels):
    """Between-group sum of squares / total sum of squares of z for the grouping `labels` (0..1)."""
    total = ((z - z.mean(0)) ** 2).sum()
    between = sum((labels == c).sum() * ((z[labels == c].mean(0) - z.mean(0)) ** 2).sum() for c in np.unique(labels))
    return float(between / total) if total > 0 else float('nan')


def analyse(z, y, context, pair, class_names, k):
    """metrics.csv row and pairwise_distances.csv rows of one condition and setting."""
    zt = torch.from_numpy(z)
    dist = torch.cdist(zt, zt, compute_mode='donot_use_mm_for_euclid_dist').numpy()
    group = distinct_groups(zt)
    classes_of_group = {g: set(y[group == g]) for g in np.unique(group)}
    n, n_unique = len(z), len(classes_of_group)
    metrics = {'n': n, 'unique_vectors': n_unique, 'duplicate_count': n - n_unique, 'duplicate_ratio': (n - n_unique) / n,
               'share_sharing_vector_with_other_class': float(np.mean([len(classes_of_group[g]) > 1 for g in group])),
               'knn_same_class': knn_agreement(dist, y, k), 'knn_same_context': knn_agreement(dist, context, k),
               'silhouette_class': float(silhouette_score(z, y)) if n_unique > 1 else float('nan'),
               'silhouette_context': float(silhouette_score(z, context)) if n_unique > 1 else float('nan'),
               'variance_explained_by_class': explained_by(z, y), 'variance_explained_by_context': explained_by(z, context)}

    same_class, same_context = y[:, None] == y[None, :], context[:, None] == context[None, :]
    other = ~np.eye(n, dtype=bool)
    distances = []
    for label, mask in (('same class, same context', same_class & same_context & other),
                        ('same class, different context', same_class & ~same_context),
                        ('different class, same context', ~same_class & same_context),
                        ('different class, different context', ~same_class & ~same_context)):
        distances.append({'kind': label, 'mean_distance': float(dist[mask].mean()), 'pairs': int(mask.sum())})
    centroid = {c: z[y == c].mean(0) for c in np.unique(y)}
    for a, b in itertools.combinations(sorted(centroid), 2):
        distances.append({'kind': f'centroids {class_names[a]} - {class_names[b]}',
                          'mean_distance': float(np.linalg.norm(centroid[a] - centroid[b])), 'pairs': 1})
    # the same core in its different contexts
    within = [float(dist[np.ix_(idx, idx)].max()) for idx in (np.flatnonzero(pair == p) for p in np.unique(pair))]
    metrics['same_core_across_contexts_max_distance'] = float(np.max(within))
    metrics['same_core_across_contexts_mean_max_distance'] = float(np.mean(within))
    inter = dist[~same_class].mean()
    metrics['mean_intra_class_distance'] = float(dist[same_class & other].mean())
    metrics['mean_inter_class_distance'] = float(inter)
    metrics['intra_over_inter'] = float(dist[same_class & other].mean() / inter) if inter > 0 else float('nan')
    return metrics, distances


# checks of the masked forward pass
@torch.no_grad()
def mask_diagnostics(encoder, graphs, z, y, class_names, batch_size):
    """Checks of the masks and the masked forward pass over all test graphs."""
    out = {}
    buffers = {k: v.clone() for k, v in encoder.state_dict().items()}
    encoder.train()  # must not change a frozen encoder
    out['all_modules_in_eval_mode_even_after_train_call'] = not any(m.training for m in encoder.modules())

    oracle = [edge_mask(g, 'oracle', 0) for g in graphs]
    symmetric, count_ok = True, True
    for g, m in zip(graphs, oracle):
        per_edge = pd.Series(m.numpy()).groupby(g.canonical_edge_id.numpy())
        symmetric &= bool((per_edge.nunique() == 1).all() and (per_edge.size() == 2).all())
        count_ok &= int(m.sum()) == 2 * int(g.num_core_edges)
    out['oracle_mask'] = {'both_directions_equal': symmetric, 'ones_equal_2x_core_edges': count_ok}
    random_masks = [edge_mask(g, 'random', 0) for g in graphs]
    out['random_mask'] = {'same_size_as_oracle': all(int(r.sum()) == int(o.sum()) for r, o in zip(random_masks, oracle)),
                          'mean_share_of_core_edges_selected': float(np.mean([float((r * o).sum() / o.sum()) for r, o in
                                                                              zip(random_masks, oracle)]))}

    def max_diff(a, b):
        return float(max((u - v).abs().max() for u, v in zip(a, b)))

    masked_nodes = forward(encoder, graphs, oracle, batch_size, pool=False)
    # (1) an all-ones mask is the unmasked forward
    plain = [h for b in DataLoader(graphs, batch_size=batch_size) for h in [encoder.get_emb(b)]]
    ones = forward(encoder, graphs, [edge_mask(g, 'full', 0) for g in graphs], batch_size, pool=False)
    out['all_ones_mask_vs_no_mask_max_diff'] = max_diff([torch.cat(ones)], [torch.cat(plain)])
    # (2) no information passes through edges with mask 0
    removed = [Data(x=g.x, edge_index=g.edge_index[:, g.is_core_edge.bool()]) for g in graphs]
    no_edges = forward(encoder, removed, [torch.ones(r.edge_index.size(1)) for r in removed], batch_size, pool=False)
    out['masked_vs_zero_edges_removed_max_diff'] = max_diff(masked_nodes, no_edges)
    # (3) the result does not depend on the other graphs of the batch
    one_by_one = forward(encoder, graphs[:60], oracle[:60], 1, pool=False)
    out['batched_vs_single_graph_max_diff'] = max_diff(masked_nodes[:60], one_by_one)

    # (4) the physically extracted core
    cores = [core_graph(g) for g in graphs]
    physical_nodes = forward(encoder, [c for c, _ in cores], [torch.ones(c.edge_index.size(1)) for c, _ in cores],
                             batch_size, pool=False)
    z_physical = torch.stack([h.max(0).values for h in physical_nodes])
    z_core_nodes = torch.stack([h[idx].max(0).values for h, (_, idx) in zip(masked_nodes, cores)])
    out['core_node_embeddings_masked_vs_extracted_max_diff'] = max_diff([h[idx] for h, (_, idx) in zip(masked_nodes, cores)],
                                                                      physical_nodes)
    out['pooled_core_nodes_only_masked_vs_extracted_max_diff'] = float((z_core_nodes - z_physical).abs().max())
    z_oracle = torch.from_numpy(z['oracle'])
    out['oracle_vs_extracted_max_diff'] = float((z_oracle - z_physical).abs().max())
    out['graphs_where_oracle_differs_from_extracted'] = int(((z_oracle - z_physical).abs().amax(1) > TOL).sum())

    # (5) isolated nodes that the max pooling includes (every context node)
    isolated_node = forward(encoder, [Data(x=graphs[0].x[:1], edge_index=torch.empty(2, 0, dtype=torch.long))],
                            [torch.empty(0)], 1, pool=False)[0][0]
    others = [h[[i for i in range(len(h)) if i not in set(idx.tolist())]] for h, (_, idx) in zip(masked_nodes, cores)]
    out['isolated_node'] = {
        'context_nodes_all_equal_to_it_max_diff': float(max((o - isolated_node).abs().max() for o in others)),
        'nonzero_dimensions': int((isolated_node > TOL).sum()), 'dimensions': len(isolated_node),
        'norm': float(isolated_node.norm()),
        'share_of_dimensions_where_it_exceeds_every_core_node': float((isolated_node > z_physical + TOL).float().mean()),
        'share_of_dimensions_where_it_exceeds_every_core_node_per_class':
            {class_names[c]: float((isolated_node > z_physical[torch.from_numpy(y == c)] + TOL).float().mean())
             for c in range(len(class_names))}}

    # (6) distances between the classes with other poolings of the oracle node embeddings
    first = [int(np.flatnonzero(y == c)[0]) for c in range(len(class_names))]
    poolings = {'max over all nodes (models)': lambda h, idx: h.max(0).values,
                'max over core nodes': lambda h, idx: h[idx].max(0).values,
                'sum over all nodes': lambda h, idx: h.sum(0), 'sum over core nodes': lambda h, idx: h[idx].sum(0),
                'mean over core nodes': lambda h, idx: h[idx].mean(0)}
    table = {}
    for name, pool in poolings.items():
        v = {class_names[c]: pool(masked_nodes[i], cores[i][1]) for c, i in enumerate(first)}
        norm = float(torch.stack(list(v.values())).norm(dim=1).mean())
        table[name] = {f'{a} - {b}': round(float((v[a] - v[b]).norm()) / norm, 4) for a, b in itertools.combinations(v, 2)}
    out['class_distance_relative_to_norm_by_pooling'] = table
    out['distinct_node_vectors_in_core'] = {class_names[c]: int(len(np.unique(distinct_groups(physical_nodes[i]))))
                                            for c, i in enumerate(first)}

    after = encoder.state_dict()
    out['encoder_parameters_and_buffers_unchanged'] = all(torch.equal(after[k], buffers[k]) for k in buffers)
    return out, z_physical.numpy()


@torch.no_grad()
def selector_upper_bound(encoder, graphs, batch_size):
    """Highest interpretation AUC that any edge scorer on the full-graph node embeddings could reach: edges with the same pair
    {h_u, h_v} necessarily get the same score."""
    nodes = forward(encoder, graphs, [edge_mask(g, 'full', 0) for g in graphs], batch_size, pool=False)
    bounds, shared = [], []
    for g, h in zip(graphs, nodes):
        h = [tuple(row) for row in np.round(h.numpy(), 4).tolist()]
        edges = {c: (u, v, y) for (u, v), c, y in zip(g.edge_index.t().tolist(), g.canonical_edge_id.tolist(), g.is_core_edge.tolist())}
        keys = [tuple(sorted((h[u], h[v]))) for u, v, _ in edges.values()]
        labels = np.array([y for _, _, y in edges.values()])
        share = {k: labels[[other == k for other in keys]].mean() for k in set(keys)}
        bounds.append(roc_auc_score(labels, [share[k] for k in keys]))
        core, rest = {k for k, y in zip(keys, labels) if y}, {k for k, y in zip(keys, labels) if not y}
        shared.append(bool(core & rest))
    return np.array(bounds), np.array(shared)


# figures
def tsne_exact(x):
    """t-SNE with exact gradients; the Barnes-Hut approximation scatters identical vectors over the map."""
    return TSNE(n_components=2, perplexity=base.PERPLEXITY, init='pca', learning_rate='auto',
                random_state=base.TSNE_SEED, method='exact').fit_transform(x)


def figure(coords, y, family, class_names, families, rows, notes, out_dir, stem):
    """len(rows) x 3 panels; a column shares its t-SNE coordinates and axis limits."""
    fig, axes = base.plt.subplots(len(rows), len(CONDITIONS), squeeze=False,
                                  figsize=(base.PANEL_WIDTH * len(CONDITIONS), base.FIG_HEIGHT * len(rows)))
    for r, setting in enumerate(rows):
        for c, condition in enumerate(CONDITIONS):
            ax, xy = axes[r][c], coords[condition]
            base.scatter(ax, xy, y, family, SETTINGS[setting])
            for i, set_lim in enumerate((ax.set_xlim, ax.set_ylim)):
                lo, hi = xy[:, i].min(), xy[:, i].max()
                set_lim(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
            ax.set_xticks(np.linspace(*ax.get_xlim(), base.GRID_X + 2)[1:-1])
            ax.set_yticks(np.linspace(*ax.get_ylim(), base.GRID_Y + 2)[1:-1])
            ax.tick_params(length=0, labelleft=False, labelbottom=False)
            ax.grid(True, linewidth=0.8, alpha=0.4)
            ax.set_axisbelow(True)
            letter = 'abcdef'[list(SETTINGS).index(setting) * len(CONDITIONS) + c]
            ax.set_xlabel(f'({letter}) {TITLES[condition]}', fontsize=base.CAPTION_FONT, labelpad=6)
            if c == 0:
                ax.set_ylabel(f'{setting.capitalize()} context', fontsize=base.CAPTION_FONT, labelpad=6)
            if (setting, condition) in notes:
                ax.text(0.02, 0.98, notes[setting, condition], transform=ax.transAxes, va='top', ha='left', fontsize=9,
                        color='#555555')
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    base.add_legend(fig, class_names, families)
    base.save(fig, out_dir, stem)


# main
def main():
    logging.basicConfig(format='%(message)s', level=logging.INFO, force=True)
    args = get_args()
    torch.manual_seed(0)
    with open(os.path.join(os.path.dirname(os.path.abspath(args.encoder)), 'config.json')) as f:
        gae = json.load(f)
    cfg = SimConfig(data_seed=gae['data_seed'])
    dataset = load_or_build_dataset(cfg, path=dataset_cache_path(cfg), log=logging.info)  # read only
    graphs = dataset['test']
    class_names = [c.capitalize() for c in dataset['core_classes']]
    encoder = load_pretrained_encoder(args.encoder, readout='max')  # frozen, max pooling
    logging.info(f'encoder: {args.encoder} (GAE seed {gae["seed"]}, {gae["epochs"]} epochs) | test graphs {len(graphs)}')

    y = np.array([int(g.y) for g in graphs])
    pair = np.array([int(g.pair_id) for g in graphs])
    context = np.array([int(g.context_family_id) for g in graphs])
    family = np.array([dataset['family_names'][i] for i in context])
    seen = np.array([int(g.is_seen) for g in graphs]) == 1
    z = {c: forward(encoder, graphs, [edge_mask(g, c, args.random_seed) for g in graphs], args.batch_size).numpy()
         for c in CONDITIONS}

    diagnostics, z_physical = mask_diagnostics(encoder, graphs, z, y, class_names, args.batch_size)
    bounds, shared = selector_upper_bound(encoder, graphs, args.batch_size)
    diagnostics['selector_upper_bound_from_full_graph_node_embeddings'] = {
        name: {'mean_max_interpretation_auc': float(bounds[keep].mean()), 'min': float(bounds[keep].min()),
               'share_of_graphs_with_a_core_and_non_core_edge_indistinguishable': float(shared[keep].mean())}
        for name, keep in (('seen', seen), ('unseen', ~seen))}
    os.makedirs(args.out_dir, exist_ok=True)

    metric_rows, distance_rows, pca_rows, notes = [], [], [], {}
    for condition in CONDITIONS + ['oracle_extracted_core']:
        vectors = z_physical if condition == 'oracle_extracted_core' else z[condition]
        for setting, keep in (('seen', seen), ('unseen', ~seen), ('all', np.ones(len(graphs), bool))):
            metrics, distances = analyse(vectors[keep], y[keep], context[keep], pair[keep], class_names, args.knn)
            metric_rows.append({'condition': condition, 'setting': setting, **metrics})
            distance_rows += [{'condition': condition, 'setting': setting, **d} for d in distances]
            if setting != 'all' and condition in CONDITIONS and metrics['unique_vectors'] < 0.1 * metrics['n']:
                notes[setting, condition] = f'{metrics["unique_vectors"]} distinct vectors'
    for condition in CONDITIONS:
        pca = PCA(n_components=2, svd_solver='full').fit(z[condition])
        xy = pca.transform(z[condition])
        pca_rows.append(pd.DataFrame({'condition': condition, 'setting': np.where(seen, 'seen', 'unseen'),
                                      'graph_index': np.arange(len(graphs)), 'pair_id': pair,
                                      'class': [class_names[c] for c in y], 'context_family': family,
                                      'pc1': xy[:, 0], 'pc2': xy[:, 1],
                                      'explained_variance_pc1': pca.explained_variance_ratio_[0],
                                      'explained_variance_pc2': pca.explained_variance_ratio_[1]}))

    pd.DataFrame(metric_rows).to_csv(os.path.join(args.out_dir, 'metrics.csv'), index=False)
    pd.DataFrame(distance_rows).to_csv(os.path.join(args.out_dir, 'pairwise_distances.csv'), index=False)
    pd.concat(pca_rows).to_csv(os.path.join(args.out_dir, 'pca_results.csv'), index=False)
    with open(os.path.join(args.out_dir, 'mask_diagnostics.json'), 'w') as f:
        json.dump({'encoder': os.path.relpath(args.encoder, _REPO_ROOT), 'gae_epochs': gae['epochs'],
                   'data_seed': gae['data_seed'], 'random_seed': args.random_seed, 'tolerance': TOL, **diagnostics}, f, indent=2)
    torch.save({**{c: torch.from_numpy(z[c]) for c in CONDITIONS}, 'oracle_extracted_core': torch.from_numpy(z_physical),
                'graph_index': torch.arange(len(graphs)), 'split': 'test', 'y': torch.from_numpy(y),
                'pair_id': torch.from_numpy(pair), 'context_id': torch.tensor([int(g.context_id) for g in graphs]),
                'context_family_id': torch.from_numpy(context), 'is_seen': torch.from_numpy(seen.astype(int)),
                'class_names': class_names, 'family_names': dataset['family_names'], 'random_seed': args.random_seed},
               os.path.join(args.out_dir, 'embeddings.pt'))

    coords = {c: tsne_exact(z[c]) for c in CONDITIONS}  # one fit per column
    families = dataset['family_names']
    for setting in SETTINGS:
        figure(coords, y, family, class_names, SETTINGS[setting], [setting], notes, args.out_dir, f'tsne_{setting}')
    figure(coords, y, family, class_names, families, list(SETTINGS), notes, args.out_dir, 'tsne_comparison')

    show = ['condition', 'setting', 'unique_vectors', 'share_sharing_vector_with_other_class', 'knn_same_class',
            'knn_same_context', 'variance_explained_by_class', 'variance_explained_by_context', 'intra_over_inter']
    logging.info(pd.DataFrame(metric_rows)[show].round(4).to_string(index=False))
    logging.info(json.dumps(diagnostics, indent=2))


if __name__ == '__main__':
    main()
