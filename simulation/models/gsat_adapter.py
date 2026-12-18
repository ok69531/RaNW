"""Adapter of GSAT (gsat/), with the training loop of gsat/gsat_main.py."""

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.loader import DataLoader

from module.utils import set_seed

from simulation.models._pathutil import add_repo_paths, load_baseline_defaults
from simulation.models.base_adapter import BaseAdapter

add_repo_paths('gsat')
from gsat_model import GIN, ExtractorMLP, GSAT, run_one_epoch  # noqa: E402
from gsat_argument import load_gsat_args  # noqa: E402


class GSATAdapter(BaseAdapter):
    name = 'GSAT'

    def _build_args(self, input_dim, output_dim):
        cfg = self.cfg
        # the defaults of gsat_argument.py
        args = load_baseline_defaults(load_gsat_args)

        # only selects the branch of get_eval_score that skips the binary ROC-AUC (3 classes)
        args.dataset = 'spmotif'
        args.multi_label = False
        args.task = 'cls'
        return args

    def fit(self, train_list, val_list, input_dim, output_dim, device, seed):
        set_seed(seed)
        args = self._build_args(input_dim, output_dim)
        self.device = device

        train_loader = DataLoader(train_list, batch_size=self.cfg.batch_size, shuffle=True)
        val_loader = DataLoader(val_list, batch_size=self.cfg.batch_size, shuffle=False)

        gnn = GIN(input_dim, output_dim, args).to(device)
        extractor = ExtractorMLP(args).to(device)
        optimizer = Adam(list(gnn.parameters()) + list(extractor.parameters()),
                          lr=args.lr, weight_decay=args.weight_decay)
        model = GSAT(gnn, extractor, optimizer, device, args)

        best_val_loss = float('inf')
        best_state = (deepcopy(gnn.state_dict()), deepcopy(extractor.state_dict()))
        for epoch in range(1, self.cfg.epochs + 1):
            run_one_epoch(model, train_loader, epoch, 'train', device, args)
            val_loss, _ = run_one_epoch(model, val_loader, epoch, 'valid', device, args)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = (deepcopy(gnn.state_dict()), deepcopy(extractor.state_dict()))

        gnn.load_state_dict(best_state[0])
        extractor.load_state_dict(best_state[1])
        self.model = model
        self._ckpt_modules = {'gnn': gnn, 'extractor': extractor}
        return {'best_val_loss': best_val_loss}

    def predict_proba_and_edge_score(self, batch):
        # forward_pass returns the edge attention and the class logits in one call
        self.model.clf.eval()
        self.model.extractor.eval()
        with torch.no_grad():
            edge_att, _, _, clf_logits = self.model.forward_pass(batch, epoch=0, training=False)
            probs = F.softmax(clf_logits, dim=-1)
        return probs.detach().cpu().numpy(), edge_att.detach().cpu().numpy()
