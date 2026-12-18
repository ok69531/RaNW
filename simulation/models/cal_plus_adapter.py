"""Adapter of CAL+ (cal_plus/), with the training loop of cal_plus/cal_plus_main.py. As for CAL, the edge attention that the model
computes internally is read out as its edge importance.
"""

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.loader import DataLoader

from module.utils import set_seed

from simulation.models._pathutil import add_repo_paths, load_baseline_defaults
from simulation.models.base_adapter import BaseAdapter

add_repo_paths('cal_plus')
from cal_plus_model import CausalGIN  # noqa: E402
from cal_plus_train import cal_plus_train, cal_plus_eval, init_memory_bank  # noqa: E402
from cal_plus_argument import load_cal_plus_args  # noqa: E402


@torch.no_grad()
def get_edge_importance_cal_plus(model, data):
    """Edge attention of the object (causal) branch: CausalGIN.forward_xo up to `edge_att_mlp`, column 1."""
    model.eval()
    x = model.get_emb(data)
    edge_index = data.edge_index
    row, col = edge_index
    edge_rep = torch.cat([x[row], x[col]], dim=-1)
    edge_att = F.softmax(model.edge_att_mlp(edge_rep), dim=-1)
    return edge_att[:, 1]


class CALPlusAdapter(BaseAdapter):
    name = 'CAL+'

    def _build_args(self, input_dim, output_dim):
        cfg = self.cfg
        # the defaults of cal_plus_argument.py
        args = load_baseline_defaults(load_cal_plus_args)

        # only selects the branch of cal_plus_eval that skips the binary ROC-AUC (3 classes)
        args.dataset = 'spmotif'
        args.multi_label = False
        args.task = 'cls'
        args.num_classes = output_dim
        return args

    def fit(self, train_list, val_list, input_dim, output_dim, device, seed):
        set_seed(seed)
        args = self._build_args(input_dim, output_dim)
        self.device = device

        train_loader = DataLoader(train_list, batch_size=self.cfg.batch_size, shuffle=True)
        val_loader = DataLoader(val_list, batch_size=self.cfg.batch_size, shuffle=False)

        model = CausalGIN(input_dim, output_dim, args).to(device)
        optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        memory_bank = init_memory_bank(args, device)
        prototype = None

        best_val_loss = float('inf')
        best_state = deepcopy(model.state_dict())
        for _epoch in range(1, self.cfg.epochs + 1):
            _tl, _lc, _lo, _lco, _lp, prototype = cal_plus_train(
                model, optimizer, train_loader, device, args, memory_bank, prototype)
            eval_state = cal_plus_eval(model, device, val_loader, args, evaluator=None)
            if eval_state['loss'] < best_val_loss:
                best_val_loss = eval_state['loss']
                best_state = deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        self.model = model
        self._ckpt_modules = {'model': model}
        return {'best_val_loss': best_val_loss}

    def predict_proba_and_edge_score(self, batch):
        self.model.eval()
        with torch.no_grad():
            logits = self.model.eval_forward(batch)
            probs = F.softmax(logits, dim=-1)
            edge_score = get_edge_importance_cal_plus(self.model, batch)
        return probs.detach().cpu().numpy(), edge_score.detach().cpu().numpy()
