"""Builds the TopInG model (LRIBern on the OGBEmbedCINpp backbone) and its score functions."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from cinpp import OGBEmbedCINpp
from model_utils import ExtractorMLP
from lri_bern import LRIBern
from toping_dataset import to_complex_dataset
from cell_complex import ComplexBatch


def build_baseline(x_dim, edge_attr_dim, output_dim, args, device):
    # only the OGB datasets use edge features
    embed_edge = 'ogb' in args.dataset

    clf = OGBEmbedCINpp(
        x_dim, edge_attr_dim, output_dim,
        num_layers=args.num_layers, hidden=args.hidden_dim,
        dropout_rate=args.drop_rate, indropout_rate=0.0,
        max_dim=2, jump_mode=None, nonlinearity=args.nonlinearity,
        readout=args.readout, final_readout=args.final_readout,
        apply_dropout_before=args.drop_position, use_coboundaries=True,
        embed_edge=embed_edge, graph_norm=args.graph_norm,
        readout_dims=(0, 1, 2), atom_encoder=args.atom_encoder,
    ).to(device)

    extractor = ExtractorMLP(args.hidden_dim, {
        'dropout_p': args.extractor_dropout_p,
        'norm_type': args.norm_type,
        'act_type': args.act_type,
    }).to(device)

    if args.task == 'reg':
        criterion = nn.MSELoss()
    elif args.multi_label:
        criterion = nn.BCEWithLogitsLoss()
    elif output_dim > 1:
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = F.binary_cross_entropy_with_logits

    lri_bern_config = {
        'pred_loss_coef': args.pred_loss_coef,
        'info_loss_coef': args.info_loss_coef,
        'temperature': args.temperature,
        'decay_interval': args.decay_interval,
        'decay_r': args.decay_r,
        'init_r': args.init_r,
        'attn_constraint': args.attn_constraint,
    }
    baseline = LRIBern(clf, extractor, criterion, lri_bern_config).to(device)
    return baseline, clf, extractor


def get_edge_importance(model, batch):
    """score_fn of module.interpretation.interpretation_auc: 1-cell importance, aligned with `batch.edge_label`."""
    _, _, _, _, _, edge_attn, _ = model.forward_pass(batch, epoch=0, warmup=False, do_sampling=False)
    return edge_attn


def get_node_importance(model, batch):
    """score_fn of module.zinc_interpretation.zinc_interpretation_score (level='node'): 0-cell importance.

    LRIBern.forward_pass needs at least one ring in the batch. A molecule without a ring gets an all-zero score, so that no node
    counts as important and the molecule is skipped."""
    if batch.dimension < 2:
        return torch.zeros(batch.cochains[0].num_cells, device=batch.cochains[0].x.device)
    _, _, _, _, ver_attn, _, _ = model.forward_pass(batch, epoch=0, warmup=False, do_sampling=False)
    return ver_attn


def predict_fn(model, batch):
    """predict_fn of module.zinc_interpretation.zinc_interpretation_score: the scalar prediction (task='reg'), or NaN for a batch
    without a ring, which LRIBern cannot process."""
    if batch.dimension < 2:
        return torch.full((batch.y.shape[0],), float('nan'), device=batch.y.device)
    _, _, _, masked_clf_logits, _, _, _ = model.forward_pass(batch, epoch=0, warmup=False, do_sampling=False)
    return masked_clf_logits.view(-1)


def to_complex_batch(args):
    """to_batch function of module.zinc_interpretation.zinc_interpretation_score: graphs to a ComplexBatch."""
    def _to_batch(data_list):
        complex_dataset, _, _ = to_complex_dataset(data_list, args, v_label=False, e_label=False)
        return ComplexBatch.from_complex_list(list(complex_dataset.complexes), max_dim=2)
    return _to_batch
