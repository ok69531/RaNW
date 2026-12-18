import logging

from simulation.models.gsat_adapter import GSATAdapter
from simulation.models.cal_adapter import CALAdapter
from simulation.models.ciga_adapter import CIGAAdapter
from simulation.models.dir_adapter import DIRAdapter
from simulation.models.ranw_adapter import RaNWAdapter
from simulation.models.ranw_mlp_adapter import RaNWMLPAdapter
from simulation.models.gmt_adapter import GMTAdapter
from simulation.models.cal_plus_adapter import CALPlusAdapter
from simulation.models.icl_adapter import ICLAdapter

ADAPTERS = {
    'GSAT': GSATAdapter,
    'CAL': CALAdapter,
    'CIGA': CIGAAdapter,
    'DIR': DIRAdapter,
    'RaNW': RaNWAdapter,
    'RaNW-MLP': RaNWMLPAdapter,  # head ablation (model/mlp_model.py)
    'GMT': GMTAdapter,
    'CAL+': CALPlusAdapter,
    'ICL': ICLAdapter,
}

# TopInG needs compiled extensions (torchPHext, gudhi, graph_tool); the other models work without them
try:
    from simulation.models.toping_adapter import TopingAdapter
    ADAPTERS['Toping'] = TopingAdapter
except Exception as e:
    # broad except: torchPHext is compiled at import time, so a toolchain problem is not an ImportError
    logging.getLogger(__name__).warning(
        'Toping adapter unavailable (%s: %s) -- excluded from ADAPTERS. '
        'Requires torchPHext/gudhi/graph_tool AND a working C++ build '
        'toolchain (torchPHext JIT-compiles a CUDA/C++ extension on '
        'import); fix the toolchain or run in an environment that has '
        'one to include Toping.', type(e).__name__, e)

MODEL_REGISTRY = ADAPTERS


def build_adapter(name, cfg, tuned=True):
    """The adapter of model `name`. With `tuned`, its tuned hyperparameters (best_hparams.json), if any, replace the defaults."""
    if name not in ADAPTERS:
        raise ValueError(f'unknown model "{name}", expected one of {list(ADAPTERS)}')
    adapter = ADAPTERS[name](cfg)
    if tuned:
        from simulation.tuning.hparam_overrides import apply_hparam_overrides, load_best_hparams
        overrides = load_best_hparams(name, cfg)
        if name == 'RaNW' and cfg.reference_given():
            # --num_reference_graphs given on the command line takes precedence over the tuned value
            overrides = {**(overrides or {}), 'num_reference_graphs': cfg.reference_label()}
        apply_hparam_overrides(adapter, overrides)
    return adapter
