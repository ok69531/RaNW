"""Adapter of RaNW (model/ranw_model.py), with the training loop of ranw_main.py; the checkpoint is selected by the validation loss.

The references of the validation and test graphs are training graphs (`--num_eval_references`), chosen once per run by the seed.
`evaluate_graphs` embeds them once with the trained parameters.
"""

from copy import deepcopy

import torch
from torch.optim import Adam
from torch_geometric.loader import DataLoader

from module.utils import set_seed

from simulation.models._pathutil import load_baseline_defaults
from simulation.models.base_adapter import BaseAdapter

from model.ranw_model import XGNNNW, run_one_epoch, make_train_loader, make_reference_loader
from module.ranw_argument import load_ranw_args


# Default encoder / edge-importance / prior hyperparameters in the simulation, independent of configs/ranw.py. All others keep
# the defaults of module/ranw_argument.py; tuned values (simulation/tuning/results/ranw/best_hparams.json) replace them.
SIM_HPARAMS = dict(extractor_dropout_p=0.3, gamma=0.0001, hidden_dim=128, lr=0.005, num_mc_samples=1,
                   prior_loss_coef=0.1, prior_weight=0.9, readout='mean', tau=0.5)


class RaNWAdapter(BaseAdapter):
    name = 'RaNW'

    def _build_args(self):
        cfg = self.cfg
        # the defaults of module/ranw_argument.py, then SIM_HPARAMS
        args = load_baseline_defaults(load_ranw_args)
        for k, v in SIM_HPARAMS.items():
            if hasattr(args, k):
                setattr(args, k, v)
        args.epochs = cfg.epochs
        args.batch_size = cfg.batch_size
        # only selects the branch of get_eval_score that skips the binary ROC-AUC (3 classes)
        args.dataset = 'spmotif'
        args.multi_label = False
        args.task = 'cls'
        return args

    def fit(self, train_list, val_list, input_dim, output_dim, device, seed):
        set_seed(seed)
        args = self._build_args()
        self.device = device

        train_loader = make_train_loader(train_list, self.cfg.batch_size)
        val_loader = DataLoader(val_list, batch_size=self.cfg.batch_size, shuffle=False)
        self.reference_loader = make_reference_loader(train_list, args, seed)  # training graphs only

        model = XGNNNW(input_dim, output_dim, args).to(device)
        optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        best_val_loss = float('inf')
        best_state = deepcopy(model.state_dict())
        for epoch in range(1, self.cfg.epochs + 1):
            run_one_epoch(model, optimizer, train_loader, 'train', device, args)
            with model.reference_graphs(self.reference_loader, device):
                val_loss, _ = run_one_epoch(model, optimizer, val_loader, 'valid', device, args)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        self.model = model
        self._ckpt_modules = {'model': model}
        return {'best_val_loss': best_val_loss}

    @torch.no_grad()
    def evaluate_graphs(self, data_list, batch_size=64):
        # the references are embedded once for the whole evaluation
        with self.model.reference_graphs(self.reference_loader, self.device):
            return super().evaluate_graphs(data_list, batch_size)

    def predict_proba_and_edge_score(self, batch):
        # only valid inside `evaluate_graphs`, which embeds the references
        self.model.eval()
        with torch.no_grad():
            alpha, p_hat, _loss, _loss_dict = self.model.forward_pass(batch, training=False)
        return p_hat.detach().cpu().numpy(), alpha.detach().cpu().numpy()
