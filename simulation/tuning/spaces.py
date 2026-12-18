"""Search spaces of simulation/tuning/main.py. The keys are the argument names of each model's own argument file."""

SEARCH_SPACES = {
    # GSAT: gsat_model.py passes (final_r, init_r) to get_r in the order (init_r, final_r), so r starts at `final_r` and decays to
    # `init_r`
    'GSAT': {
        'lr': [5e-4, 1e-3, 5e-3],
        'hidden_dim': [64, 128],
        'info_loss_coef': [0.01, 0.1, 0.5, 1.0],
        'init_r': [0.1, 0.2, 0.3, 0.5, 0.9],
    },
    # GMT: r decays from init_r to final_r
    'GMT': {
        'lr': [5e-4, 1e-3, 5e-3],
        'hidden_dim': [64, 128],
        'info_loss_coef': [0.01, 0.1, 0.5, 1.0],
        'init_r': [0.7, 0.9],
        'final_r': [0.1, 0.2, 0.3, 0.5],
    },
    # CAL: loss = c * KL(context branch || uniform) + o * CE(causal branch) + co * CE(combined branch)
    'CAL': {
        'lr': [5e-4, 1e-3, 5e-3],
        'hidden': [64, 128],
        'c': [0.1, 0.5, 1.0],
        'o': [0.5, 1.0],
        'co': [0.1, 0.5, 1.0],
    },
    # CAL+: the losses of CAL plus the prototype loss (beta)
    'CAL+': {
        'lr': [5e-4, 1e-3, 5e-3],
        'hidden': [64, 128],
        'c': [0.1, 0.5, 1.0],
        'o': [0.5, 1.0],
        'co': [0.1, 0.5, 1.0],
        'beta': [0.1, 0.5, 1.0],
        'cat_or_add': ['add', 'cat'],
    },
    # DIR: r = fraction of edges in the causal part, alpha = weight of the invariance loss
    'DIR': {
        'net_lr': [1e-3, 5e-3, 1e-2],
        'channels': [64, 128],
        'r': [0.1, 0.15, 0.25, 0.4],
        'alpha': [1e-3, 1e-2, 1e-1],
        'pretrain': [5, 10],
    },
    # CIGA: r = fraction of edges in the invariant subgraph, contrast = alpha and spu_coe = beta of the paper
    'CIGA': {
        'lr': [5e-4, 1e-3, 5e-3],
        'emb_dim': [32, 64],
        'dropout': [0.0, 0.5],
        'r': [0.1, 0.15, 0.25, 0.4],
        'contrast': [0.5, 1, 2, 4, 8, 16, 32],
        'spu_coe': [0, 0.5, 1, 2],
    },
    # TopInG: info_loss_coef, init_r and decay_r have no effect, because the info loss is set to 0 in toping/lri_bern.py; wp_lr is
    # only used in the warmup phase, which is off by default
    'Toping': {
        'pred_lr': [5e-4, 1e-3, 5e-3],
        'attn_lr': [5e-4, 1e-3, 5e-3],
        'emb_lr': [5e-4, 1e-3, 5e-3],
        'hidden_dim': [32, 64],
        'drop_rate': [0.0, 0.15, 0.5],
        'extractor_dropout_p': [0.2, 0.5],
        'temperature': [0.5, 1.0],
        'pred_loss_coef': [1.0, 2.0, 5.0],
    },
    # ICL: MGDA balances the three losses, so c / o / co are not searched
    'ICL': {
        'lr': [1e-3, 5e-3, 1e-2],
        'hidden': [64, 128],
        'drop_out': [0.0, 0.2, 0.5],
        'weight_decay': [0.0, 1e-5, 1e-4],
    },
    # RaNW: the mixture prior, the mask temperature and the Nadaraya-Watson head
    'RaNW': {
        'lr': [1e-3, 5e-3],
        'hidden_dim': [64, 128],
        'readout': ['max'],
        'extractor_dropout_p': [0.5],
        'tau': [0.5, 1.0],
        'prior_weight': [0.1, 0.3, 0.5, 0.7, 0.9],
        'prior_loss_coef': [0.01, 0.05, 0.1, 0.5, 1.0],
        'num_reference_graphs': ['32', '64', 'all'],
        'kernel_tau': [1.0, 2.0],
        'nw_smoothing': [0.1],
        'kernel_output_dim': [4, 8, 16],
        'kernel_dropout_p': [0.0],
    },
    # RaNW-MLP: only the learning rate and the head are searched
    'RaNW-MLP': {
        'lr': [1e-3, 5e-3],
        'clf_hidden_dim': [64, 128],
        'clf_dropout_p': [0.0, 0.2, 0.5],
    },
}

# Hyperparameters taken from another model's tuned values, {model: (source model, [names])}: RaNW-MLP shares the tuned encoder,
# edge-importance and prior values of RaNW.
INHERITED_HPARAMS = {
    'RaNW-MLP': ('RaNW', ['hidden_dim', 'readout', 'extractor_dropout_p', 'tau', 'prior_weight', 'prior_loss_coef']),
}
