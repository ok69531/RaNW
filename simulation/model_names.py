"""Names of the models in the command line, the output directories and the figures."""

# command-line name -> registry key (simulation/models/__init__.py)
MODEL_ALIASES = {
    'cal': 'CAL',
    'calplus': 'CAL+',
    'cal+': 'CAL+',
    'ciga': 'CIGA',
    'dir': 'DIR',
    'gmt': 'GMT',
    'gsat': 'GSAT',
    'icl': 'ICL',
    'ranw': 'RaNW',
    'ranwmlp': 'RaNW-MLP',  # head ablation (model/mlp_model.py)
    'ranw-mlp': 'RaNW-MLP',
    'ranw_mlp': 'RaNW-MLP',
    'mlp': 'RaNW-MLP',
    'toping': 'Toping',
}

# registry key -> output directory
MODEL_DIR_NAMES = {'CAL': 'cal', 'CAL+': 'calplus', 'CIGA': 'ciga', 'DIR': 'dir', 'GMT': 'gmt', 'GSAT': 'gsat', 'ICL': 'icl',
                   'RaNW': 'ranw', 'Toping': 'toping', 'RaNW-MLP': 'ranw_mlp'}

# registry key -> label in figures and tables
MODEL_DISPLAY_NAMES = {'CAL': 'CAL', 'CAL+': 'CALPlus', 'CIGA': 'CIGA', 'DIR': 'DIR', 'GMT': 'GMT', 'GSAT': 'GSAT', 'ICL': 'ICL',
                       'RaNW': 'RaNW', 'Toping': 'Toping', 'RaNW-MLP': 'RaNWMLP'}

# order in every figure and table; the head ablation RaNW-MLP is reported by simulation/compare_heads.py only
MODEL_PLOT_ORDER = ['CAL', 'CAL+', 'CIGA', 'DIR', 'GMT', 'GSAT', 'ICL', 'Toping', 'RaNW']

SUPPORTED_MODEL_ALIASES = ['cal', 'calplus', 'ciga', 'dir', 'gmt', 'gsat', 'icl', 'toping', 'ranw', 'ranwmlp']


def resolve_model(name):
    """--model value -> registry key (case-insensitive)."""
    key = MODEL_ALIASES.get(str(name).strip().lower())
    if key is None:
        raise ValueError(f'unknown model {name!r}; supported: {", ".join(SUPPORTED_MODEL_ALIASES)}')
    return key
