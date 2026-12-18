"""Configuration of the context-swap simulation. Every field of `SimConfig` can be set from the command line (add_cli_args)."""

import argparse
import os
from dataclasses import dataclass, fields, replace

# simulation/output, independent of the working directory
DEFAULT_OUTPUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')


@dataclass
class SimConfig:
    # data (data/context_swap.py)
    num_classes: int = 3                 # core motifs: House / Cycle / Crane
    node_feat_dim: int = 4               # every node gets the constant vector ones(node_feat_dim)

    context_num_nodes: int = 25          # nodes per context graph (every family)
    context_avg_degree: float = 4.0  # target average degree (a Tree has n - 1 edges)
    sbm_num_blocks: int = 3              # SBM communities
    sbm_in_out_ratio: float = 6.0        # p_in / p_out of the SBM

    # Training/validation spurious association: P(context = matched family | core class) = rho,
    # the other two Seen families share the remainder (House->ER, Cycle->BA, Crane->WS).
    rho: float = 0.9
    val_same_dist_as_train: bool = True  # validation uses the same rho distribution as training

    num_train_per_class: int = 300
    num_val_per_class: int = 60
    num_test_core_per_class: int = 60    # unique test cores per class; each is placed in all 6 contexts

    data_seed: int = 0                   # synthetic-data seed, independent of the model training seeds

    # Models. Each model uses its tuned hyperparameters (simulation/tuning/results/{model}/best_hparams.json) or, without
    # them, its own defaults; `epochs` and `batch_size` are shared. use_original_hparams=False gives TopInG the shared
    # hidden_dim / num_layers.
    use_original_hparams: bool = True
    hidden_dim: int = 64
    num_layers: int = 2
    batch_size: int = 128
    epochs: int = 100

    # Number of reference graphs K of RaNW: 'auto' = the tuned value, an integer, or 'all' (the batch size, i.e. every other
    # graph of the mini-batch). The runs are saved under ranw/refs_{K}/.
    num_reference_graphs: str = 'auto'

    # save the best-validation weights as {output_dir}/checkpoints/seed{S}.pt
    save_checkpoints: bool = True

    num_runs: int = 10  # training seeds range(num_runs)
    device: str = 'auto'                 # 'auto' -> cuda if available else cpu
    output_root: str = DEFAULT_OUTPUT_ROOT  # a relative path is relative to the working directory

    def seed_list(self):
        return list(range(self.num_runs))

    def reference_count(self):
        """None for 'all' / 'auto', else the integer K."""
        v = str(self.num_reference_graphs).strip().lower()
        if v in ('all', 'auto'):
            return None
        if not v.isdigit() or int(v) < 1:
            raise ValueError(f"num_reference_graphs must be 'all' or an integer >= 1, got {self.num_reference_graphs!r}")
        return int(v)

    def reference_given(self):
        """Whether --num_reference_graphs was given."""
        return str(self.num_reference_graphs).strip().lower() != 'auto'

    def reference_label(self):
        """The value stored in the result files."""
        return 'all' if not self.reference_given() else str(self.num_reference_graphs).strip().lower()

    def for_model(self, model_name):
        """The config of `model_name`. For RaNW, K is resolved to an integer: the given value, else the tuned one, else the default of
        module/ranw_argument.py; 'all' is the batch size, which is also the largest K."""
        if model_name != 'RaNW':
            return self
        if self.reference_given():
            return replace(self, num_reference_graphs=str(self.batch_size)) if self.reference_label() == 'all' else self
        from simulation.tuning.hparam_overrides import load_best_hparams
        k = str((load_best_hparams('RaNW') or {}).get('num_reference_graphs', 'all')).strip().lower()
        k = self.batch_size if (k == 'all' or not k.isdigit()) else min(int(k), self.batch_size)
        return replace(self, num_reference_graphs=str(k))

    def reference_tag(self):
        """Directory name of a reference count: refs_{K}."""
        k = self.reference_count()
        return 'refs_all' if k is None else f'refs_{k}'


def add_cli_args(parser: argparse.ArgumentParser):
    defaults = SimConfig()
    for f in fields(SimConfig):
        flags = [f'--{f.name}']
        if '_' in f.name:
            flags.append(f'--{f.name.replace("_", "-")}')
        default = getattr(defaults, f.name)
        if f.type == bool:
            parser.add_argument(*flags, dest=f.name, type=lambda x: str(x).lower() == 'true', default=default)
        else:
            parser.add_argument(*flags, dest=f.name, type=type(default), default=default)
    return parser


def from_args(args: argparse.Namespace) -> SimConfig:
    kwargs = {f.name: getattr(args, f.name) for f in fields(SimConfig) if hasattr(args, f.name)}
    return SimConfig(**kwargs)


def resolve_device(cfg: SimConfig):
    import torch
    if cfg.device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(cfg.device)
