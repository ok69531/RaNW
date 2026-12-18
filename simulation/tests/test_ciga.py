"""Unit tests of CIGA: the objective, the edge mask, the top-k split and the simulation adapter.

    python -m simulation.tests.test_ciga      # or: pytest simulation/tests
"""

import copy

import networkx as nx
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

import simulation  # noqa: F401  (graph_tool before torch)
from simulation.config import SimConfig
from simulation.data.common import assemble_graph_data
from simulation.data.motifs import NUM_CORE_NODES, build_core, core_canonical_edges
from simulation.models import MODEL_REGISTRY, build_adapter
from simulation.models._pathutil import add_repo_paths, load_baseline_defaults
from simulation.model_names import resolve_model

add_repo_paths('ciga')
import ciga_model as cm  # noqa: E402
from ciga_argument import check_ciga_args, load_ciga_args  # noqa: E402
from ciga_utils import relabel  # noqa: E402


def _graphs(n=12):
    out = []
    for i in range(n):
        core, anchor = build_core(i % 3)
        G = nx.disjoint_union(core, nx.gnp_random_graph(10, 0.3, seed=i))
        G.add_edge(anchor, NUM_CORE_NODES)
        out.append(assemble_graph_data(G, i % 3, core_canonical_edges(i % 3), pair_id=i, context_id=0, node_feat_dim=4,
                                       edge_type_map={(anchor, NUM_CORE_NODES): 'bridge'}))
    return out


def _args(**kw):
    args = load_baseline_defaults(load_ciga_args)
    args.task, args.multi_label = 'cls', False
    for k, v in kw.items():
        setattr(args, k, v)
    check_ciga_args(args)
    return args


def _batch(n=12):
    return next(iter(DataLoader(_graphs(n), batch_size=n)))


def test_registered_and_named():
    assert resolve_model('ciga') == 'CIGA' and 'CIGA' in MODEL_REGISTRY


def test_only_the_arguments_of_ciga():
    names = {a for a in vars(_args())}
    for other in ('erm', 'ginv_opt', 'dir', 'num_envs', 'irm_p', 'irm_opt'):  # methods of the original repository other than CIGA
        assert other not in names


def test_split_keeps_top_ratio_of_every_graph():
    batch = _batch()
    model = cm.CIGA(4, 3, _args(r=0.25))
    score = torch.randn(batch.edge_index.size(1))
    (c_ei, c_w), (s_ei, s_w) = model.split_graph(batch, score, 0.25)
    gid = batch.batch[batch.edge_index[0]]
    n_edges = torch.bincount(gid)
    c_gid = batch.batch[c_ei[0]]
    assert torch.equal(torch.bincount(c_gid, minlength=len(n_edges)), (0.25 * n_edges.double()).ceil().long())
    assert c_ei.size(1) + s_ei.size(1) == batch.edge_index.size(1)
    for g in range(len(n_edges)):  # every kept edge outscores every dropped one of the same graph
        assert c_w[c_gid == g].min() >= (-s_w)[batch.batch[s_ei[0]] == g].max()
    # the weights are the scores of the kept edges and the negated scores of the dropped ones
    kept = torch.zeros(batch.edge_index.size(1), dtype=torch.bool)
    for g in range(len(n_edges)):
        k = int(c_gid.eq(g).sum())
        kept[(gid == g).nonzero().view(-1)[score[gid == g].argsort(descending=True)[:k]]] = True
    assert torch.allclose(c_w.sort()[0], score[kept].sort()[0]) and torch.allclose((-s_w).sort()[0], score[~kept].sort()[0])


def test_edge_mask_acts_on_the_classifier():
    batch = _batch()
    model = cm.CIGA(4, 3, _args(dropout=0.0))
    model.eval()
    h = model.gnn_encoder(batch)
    score = model.edge_scores(batch, h)
    out = model(batch)
    # a different selector (shifted scores) changes the prediction only through the mask weights sigmoid(score) if the same edges are kept
    model.edge_att[2].bias.data += 3.0   # same ranking, different weights
    assert not torch.allclose(out, model(batch))
    model.train()
    loss, _, _ = cm.ciga_loss(model, batch)
    loss.backward()
    assert model.edge_att[0].weight.grad.abs().sum() > 0  # f_phi learns through the mask


def test_loss_is_exactly_ce_contrast_hinge():
    batch = _batch()
    for kw in (dict(contrast=4.0, spu_coe=0.0), dict(contrast=2.0, spu_coe=1.0), dict(contrast=0.0, spu_coe=0.5),
               dict(contrast=1.0, spu_coe=1.0, spurious_rep='conv', classifier_input_feat='feat')):
        args = _args(dropout=0.0, **kw)
        model = cm.CIGA(4, 3, args).eval()   # eval: deterministic, the same forward twice
        loss, d, _ = cm.ciga_loss(model, copy.deepcopy(batch))
        y = batch.y.view(-1)
        (p, s), rep = model(copy.deepcopy(batch), return_data='rep', return_spu=True)
        ce = F.cross_entropy(p, y)
        # supervised contrastive loss, written out
        z = F.normalize(rep)
        sim = z @ z.T / args.contrast_t
        per_graph = []
        for i in range(len(y)):
            others = [j for j in range(len(y)) if j != i]
            log_den = torch.logsumexp(torch.stack([sim[i, j] for j in others]), 0)
            pos = [j for j in others if y[j] == y[i]]
            if pos:
                per_graph.append(torch.stack([sim[i, j] - log_den for j in pos]).mean())
        con = -torch.stack(per_graph).mean()
        # hinge: mean spurious loss over the graphs whose spurious loss exceeds their invariant loss
        sp, cl = F.cross_entropy(s, y, reduction='none'), F.cross_entropy(p, y, reduction='none')
        sel = sp > cl
        hinge = sp[sel].sum() / (sel.sum() + 1e-6)
        expected = ce + args.contrast * con + args.spu_coe * hinge
        assert torch.allclose(loss, expected, atol=1e-5), (kw, loss.item(), expected.item())
        assert abs(d['cls'] - ce.item()) < 1e-5
        # a term whose weight is 0 is not computed (it is logged as 0)
        assert abs(d['contrast'] - (con.item() if args.contrast > 0 else 0.0)) < 1e-5
        assert abs(d['spu'] - (hinge.item() if args.spu_coe > 0 else 0.0)) < 1e-5


def test_feat_representation_pools_the_nodes_of_the_invariant_subgraph():
    batch = _batch()
    model = cm.CIGA(4, 3, _args(dropout=0.0, contrast_rep='feat', contrast_pooling='add')).eval()
    _, rep = model(copy.deepcopy(batch), return_data='feat')
    h = model.gnn_encoder(batch)
    (c_ei, _), _ = model.split_graph(batch, model.edge_scores(batch, h), model.ratio)
    nodes = torch.unique(c_ei)
    expected = torch.zeros(batch.num_graphs, h.size(1)).index_add_(0, batch.batch[nodes], h[nodes])
    assert torch.allclose(rep, expected, atol=1e-5)
    # relabel: the returned ids are the nodes of the subgraph and the edge index points to them
    x, ei, b, sub = relabel(batch.x, c_ei, batch.batch)
    assert torch.equal(sub, nodes) and torch.equal(sub[ei], c_ei) and torch.equal(x, batch.x[nodes])


def test_contrast_without_a_same_label_pair_is_zero_not_nan():
    rep, y = torch.randn(3, 8), torch.tensor([0, 1, 2])
    assert cm.get_contrast_loss(rep, y).item() == 0.0


def test_train_one_seed_and_adapter():
    from ciga_train import accuracy, train_one_seed
    torch.manual_seed(0)
    graphs = _graphs(36)
    args = _args(epoch=4, pretrain=1, early_stopping=2, batch_size=12)
    args.dataset = 'context_sim'
    res = train_one_seed(graphs[:24], graphs[24:30], graphs[30:], 4, 3, torch.device('cpu'), args)
    model = cm.CIGA(4, 3, args)
    model.load_state_dict(res['params'])   # the returned weights are the best-validation ones, and reproduce the reported accuracies
    loader = DataLoader(graphs[30:], batch_size=12)
    assert abs(accuracy(model, loader, torch.device('cpu')) - res['test_acc']) < 1e-9
    assert res['interp_auc'] is None       # no ground truth under this dataset name

    adapter = build_adapter('CIGA', SimConfig(epochs=3, batch_size=12), tuned=False)
    adapter.fit(graphs[:24], graphs[24:30], 4, 3, torch.device('cpu'), seed=0)
    out = adapter.evaluate_graphs(graphs[30:], batch_size=6)
    assert len(out) == 6
    for r, g in zip(out, graphs[30:]):
        assert abs(r['probs'].sum() - 1) < 1e-5 and r['edge_score'].shape[0] == g.edge_index.size(1)


if __name__ == '__main__':
    test_registered_and_named()
    test_only_the_arguments_of_ciga()
    test_split_keeps_top_ratio_of_every_graph()
    test_edge_mask_acts_on_the_classifier()
    test_loss_is_exactly_ce_contrast_hinge()
    test_feat_representation_pools_the_nodes_of_the_invariant_subgraph()
    test_contrast_without_a_same_label_pair_is_zero_not_nan()
    test_train_one_seed_and_adapter()
    print('ok')
