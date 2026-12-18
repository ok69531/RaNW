"""Helpers of CIGA (https://github.com/LFhase/CIGA): `utils/get_subgraph.py:relabel` and `utils/mask.py`."""

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn.conv import MessagePassing


def relabel(x, edge_index, batch):
    """The subgraph spanned by `edge_index`: (node features, renumbered edge index, graph ids, original node ids)."""
    num_nodes = x.size(0)
    sub_nodes = torch.unique(edge_index)
    x = x[sub_nodes]
    batch = batch[sub_nodes]
    # remapping the nodes of the subgraph to new ids
    node_idx = edge_index.new_full((num_nodes,), -1)
    node_idx[sub_nodes] = torch.arange(sub_nodes.size(0), device=x.device)
    return x, node_idx[edge_index], batch, sub_nodes


def _has_explain_property(module):
    """PyG >= 2.3 switches explain mode through the `explain` property."""
    return isinstance(getattr(type(module), 'explain', None), property)


def set_masks(mask: Tensor, model: nn.Module):
    """Weighs the message of edge e by sigmoid(mask[e]) in every message-passing layer of `model` (PyG's "explain" mode)."""
    for module in model.modules():
        if isinstance(module, MessagePassing):
            module.__explain__ = True
            module.__edge_mask__ = mask
            module._edge_mask = mask
            if _has_explain_property(module):
                module._loop_mask = torch.ones(mask.size(0), dtype=torch.bool, device=mask.device)  # no self loops are added
                module.explain = True
            else:
                module._explain = True


def clear_masks(model: nn.Module):
    for module in model.modules():
        if isinstance(module, MessagePassing):
            module.__explain__ = False
            module.__edge_mask__ = None
            module._edge_mask = None
            if _has_explain_property(module):
                module._loop_mask = None
                module.explain = False
            else:
                module._explain = False
