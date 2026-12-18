"""Adapter of CAL (cal/), with the training loop of cal/cal_main.py.

cal_model.py only returns a node-level importance, whereas the ground truth of the simulation is edge-level.
`get_edge_importance_cal` therefore reads out the edge attention that CausalGIN.forward computes internally.
"""

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.loader import DataLoader

from module.utils import set_seed

from simulation.models._pathutil import add_repo_paths, load_baseline_defaults
from simulation.models.base_adapter import BaseAdapter

add_repo_paths('cal')
from cal_model import CausalGIN, cal_train, cal_eval  # noqa: E402
from cal_argument import load_cal_args  # noqa: E402


@torch.no_grad()
def get_edge_importance_cal(model, data):
    """Edge attention of the object (causal) branch: CausalGIN.forward up to `edge_att_mlp`, column 1."""
    model.eval()
    x = data.x if data.x is not None else data.feat
    edge_index = data.edge_index
    row, col = edge_index

    x = model.bn_feat(x)
    x = F.relu(model.conv_feat(x, edge_index))
    for conv in model.convs:
        x = conv(x, edge_index)

    edge_rep = torch.cat([x[row], x[col]], dim=-1)
    edge_att = F.softmax(model.edge_att_mlp(edge_rep), dim=-1)
    return edge_att[:, 1]


class CALAdapter(BaseAdapter):
    name = 'CAL'

    def _build_args(self, input_dim, output_dim):
        cfg = self.cfg
        # the defaults of cal_argument.py
        args = load_baseline_defaults(load_cal_args)

        # only selects the branch of cal_eval that skips the binary ROC-AUC (3 classes)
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

        model = CausalGIN(input_dim, output_dim, args).to(device)
        optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        best_val_loss = float('inf')
        best_state = deepcopy(model.state_dict())
        for _epoch in range(1, self.cfg.epochs + 1):
            cal_train(model, optimizer, train_loader, device, args)
            eval_state = cal_eval(model, device, val_loader, args, evaluator=None)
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
            _c_logs, _o_logs, co_logs, _active = self.model(batch, eval_random=False)
            probs = F.softmax(co_logs, dim=-1)
            edge_score = get_edge_importance_cal(self.model, batch)
        return probs.detach().cpu().numpy(), edge_score.detach().cpu().numpy()
