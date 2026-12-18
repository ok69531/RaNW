"""Unit tests of RaNW-MLP: it differs from RaNW only in the prediction head and uses no reference graphs.

    python -m simulation.tests.test_ranw_mlp      # or: pytest simulation/tests
"""

import networkx as nx
import torch
from torch_geometric.loader import DataLoader

import simulation  # noqa: F401  (graph_tool before torch)
from simulation.config import SimConfig
from simulation.data.common import assemble_graph_data
from simulation.data.motifs import NUM_CORE_NODES, build_core, core_canonical_edges
from simulation.models import MODEL_REGISTRY, build_adapter
from simulation.model_names import resolve_model

from model.mlp_model import XGNNMLP
from model.ranw_model import XGNNNW


def _graphs(n=6):
    out = []
    for i in range(n):
        core, anchor = build_core(i % 3)
        G = nx.disjoint_union(core, nx.gnp_random_graph(10, 0.3, seed=i))
        G.add_edge(anchor, NUM_CORE_NODES)
        out.append(assemble_graph_data(G, i % 3, core_canonical_edges(i % 3), pair_id=i, context_id=0, node_feat_dim=4,
                                       edge_type_map={(anchor, NUM_CORE_NODES): 'bridge'}))
    return out


def _models():
    args = build_adapter('RaNW-MLP', SimConfig(), tuned=False)._build_args()
    torch.manual_seed(0)
    return XGNNMLP(4, 3, args), XGNNNW(4, 3, args), args


def test_registered_and_named():
    assert resolve_model('ranwmlp') == resolve_model('ranw_mlp') == resolve_model('mlp') == 'RaNW-MLP'
    assert 'RaNW-MLP' in MODEL_REGISTRY and resolve_model('ranw') == 'RaNW'


def test_only_the_head_differs_from_nw():
    mlp, nw, args = _models()
    names = lambda m, prefix: {k for k in m.state_dict() if k.startswith(prefix)}  # noqa: E731
    for part in ('encoder.', 'edge_importance.', 'mixture_prior.'):  # the rationale part: the same parameters, the same shapes
        assert names(mlp, part) == names(nw, part)
        assert all(mlp.state_dict()[k].shape == nw.state_dict()[k].shape for k in names(mlp, part))
    assert not any(k.startswith('kernel.') for k in mlp.state_dict())      # no kernel, no f_psi
    assert not any(k.startswith('classifier.') for k in nw.state_dict())
    linears = [m for m in mlp.classifier.mlp if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 2 and linears[0].in_features == args.hidden_dim and linears[1].out_features == 3  # a 2-layer MLP


def test_forward_pass_and_no_references():
    mlp, _, args = _models()
    batch = next(iter(DataLoader(_graphs(), batch_size=6)))
    mlp.eval()
    alpha, p_hat, loss, loss_dict = mlp.forward_pass(batch, training=False)  # no `reference_graphs` context needed
    assert alpha.numel() == batch.edge_index.size(1) and ((alpha >= 0) & (alpha <= 1)).all()
    assert p_hat.shape == (6, 3) and torch.allclose(p_hat.sum(1), torch.ones(6), atol=1e-5)
    assert set(loss_dict) == {'loss', 'pred', 'prior'} and torch.isfinite(loss)
    # the prediction of a graph depends on that graph alone (no reference graphs, no BatchNorm over the batch)
    single = next(iter(DataLoader(_graphs()[:1], batch_size=1)))
    _, p_single, _, _ = mlp.forward_pass(single, training=False)
    assert torch.allclose(p_single[0], p_hat[0], atol=1e-5)
    # the importance used by the interpretation metrics is alpha of the shared f_phi
    assert torch.allclose(mlp.edge_alpha(batch), alpha, atol=1e-6)


def test_training_step_updates_every_part():
    mlp, _, args = _models()
    batch = next(iter(DataLoader(_graphs(), batch_size=6)))
    mlp.train()
    _, _, loss, _ = mlp.forward_pass(batch, training=True)
    loss.backward()
    assert mlp.classifier.mlp[0].weight.grad.abs().sum() > 0            # the head
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mlp.edge_importance.parameters())  # f_phi, through the mask
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mlp.encoder.parameters())


if __name__ == '__main__':
    test_registered_and_named()
    test_only_the_head_differs_from_nw()
    test_forward_pass_and_no_references()
    test_training_step_updates_every_part()
    print('ok')
