"""Tuned hyperparameters of RaNW per dataset, applied by `load_ranw_args` (module/ranw_argument.py).

Precedence: command-line flag > this table > argument default. spmotif is keyed by its `--bias`."""

import math

_MOLECULE = dict(epochs=100, extractor_dropout_p=0.5, hidden_dim=64, kernel_dropout_p=0.0, kernel_output_dim=16,
                 kernel_tau=1, lr=0.0005, num_reference_graphs='all', nw_smoothing=1, prior_loss_coef=0.05,
                 prior_weight=0.7, readout='sum', tau=0.5)
_BA_SYNTHETIC = dict(epochs=100, extractor_dropout_p=0.5, hidden_dim=128, kernel_dropout_p=0.0, kernel_output_dim=8,
                     kernel_tau=2, lr=0.005, num_reference_graphs='32', nw_smoothing=0.1, prior_loss_coef=0.1,
                     prior_weight=0.8, readout='max', tau=1)
_SPMOTIF = dict(epochs=100, extractor_dropout_p=0.3, hidden_dim=64, kernel_dropout_p=0.3, kernel_output_dim=4,
                kernel_tau=0.5, lr=0.001, num_reference_graphs='64', nw_smoothing=1, prior_loss_coef=0.1,
                prior_weight=0.8, readout='max', tau=0.5)

RANW_CONFIGS = {
    'MUTAG': dict(_MOLECULE),
    'NCI1': dict(_MOLECULE),
    'PROTEINS': dict(_MOLECULE),
    'Mutagenicity': dict(epochs=100, extractor_dropout_p=0.5, hidden_dim=64, kernel_dropout_p=0.3,
                         kernel_output_dim=2, kernel_tau=2, lr=0.005, num_reference_graphs='64', nw_smoothing=0.01,
                         prior_loss_coef=0.05, prior_weight=0.6, readout='max', tau=0.5),
    'benzene': dict(epochs=100, extractor_dropout_p=0.3, hidden_dim=64, kernel_dropout_p=0.3, kernel_output_dim=32,
                    kernel_tau=1, lr=0.005, num_reference_graphs='32', nw_smoothing=0.01, prior_loss_coef=0.05,
                    prior_weight=0.1, readout='mean', tau=1),
    'BA-2motif': dict(_BA_SYNTHETIC),
    'BA-HouseGrid': dict(_BA_SYNTHETIC),
}

# spmotif: one configuration for every bias that was tuned
SPMOTIF_BIASES = (0.1, 0.3, 0.5, 0.7, 0.9)


def get_ranw_config(dataset, bias=None):
    """The tuned hyperparameters of `dataset` (for spmotif: of its `bias`) as a dict of argparse destinations,
    or None if the dataset has none."""
    if dataset == 'spmotif':
        if bias is not None and any(math.isclose(float(bias), b) for b in SPMOTIF_BIASES):
            return dict(_SPMOTIF)
        return None
    cfg = RANW_CONFIGS.get(dataset)
    return dict(cfg) if cfg is not None else None
