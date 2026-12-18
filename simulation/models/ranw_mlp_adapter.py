"""Adapter of RaNW-MLP (model/mlp_model.py), the ablation of the prediction head. The encoder, edge-importance and prior
hyperparameters (`SIM_HPARAMS`), the training loop and the data are those of RaNW; there are no reference graphs.
"""

from copy import deepcopy

import numpy as np
import torch
from torch.optim import Adam
from torch_geometric.loader import DataLoader

from module.utils import set_seed

from simulation.models._pathutil import load_baseline_defaults
from simulation.models.base_adapter import BaseAdapter
from simulation.models.ranw_adapter import SIM_HPARAMS

from model.mlp_model import XGNNMLP, make_train_loader, with_mlp_head_defaults
from model.ranw_model import run_one_epoch
from module.ranw_argument import load_ranw_args


class RaNWMLPAdapter(BaseAdapter):
    name = 'RaNW-MLP'

    def _build_args(self):
        cfg = self.cfg
        args = load_baseline_defaults(load_ranw_args)
        for k, v in SIM_HPARAMS.items():
            if hasattr(args, k):
                setattr(args, k, v)
        with_mlp_head_defaults(args)      # clf_hidden_dim, clf_dropout_p
        args.epochs = cfg.epochs
        args.batch_size = cfg.batch_size
        args.dataset = 'spmotif'  # only skips the binary ROC-AUC (3 classes)
        args.multi_label = False
        args.task = 'cls'
        return args

    def fit(self, train_list, val_list, input_dim, output_dim, device, seed):
        set_seed(seed)
        args = self._build_args()
        self.device = device

        train_loader = make_train_loader(train_list, self.cfg.batch_size)
        val_loader = DataLoader(val_list, batch_size=self.cfg.batch_size, shuffle=False)

        model = XGNNMLP(input_dim, output_dim, args).to(device)
        optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        best_val_loss = float('inf')
        best_state = deepcopy(model.state_dict())
        for epoch in range(1, self.cfg.epochs + 1):
            run_one_epoch(model, optimizer, train_loader, 'train', device, args)
            val_loss, _ = run_one_epoch(model, optimizer, val_loader, 'valid', device, args)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        self.model = model
        self._ckpt_modules = {'model': model}
        return {'best_val_loss': best_val_loss}

    def predict_proba_and_edge_score(self, batch):
        self.model.eval()
        with torch.no_grad():
            alpha, p_hat, _loss, _loss_dict = self.model.forward_pass(batch, training=False)
        return p_hat.detach().cpu().numpy(), alpha.detach().cpu().numpy()
