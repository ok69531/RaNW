"""Adapter of ICL (icl/), with the training loop of icl/icl_main.py. `get_edge_importance_icl` returns the edge attention of
`XO.forward`, since icl_model.get_node_importance only returns the node attention.
"""

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.loader import DataLoader

from module.utils import set_seed

from simulation.models._pathutil import add_repo_paths, load_baseline_defaults
from simulation.models.base_adapter import BaseAdapter

add_repo_paths('icl')
from icl_model import CausalGIN, icl_train, icl_eval  # noqa: E402
from icl_argument import load_icl_args  # noqa: E402


@torch.no_grad()
def get_edge_importance_icl(model, data):
    """Edge attention of the object (causal) branch."""
    model.eval()
    x = data.x if data.x is not None else data.feat
    edge_index, batch = data.edge_index, data.batch
    big_out = model.Big(x, edge_index, model.use_bns_conv)
    _xo, edge_att, _node_att = model.xo(big_out, edge_index, batch)
    return edge_att.view(-1)


class ICLAdapter(BaseAdapter):
    name = 'ICL'

    def _build_args(self, input_dim, output_dim):
        cfg = self.cfg
        # the defaults of icl_argument.py
        args = load_baseline_defaults(load_icl_args)

        # only selects the branch of icl_eval that skips the binary ROC-AUC (3 classes)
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

        lastc = []
        best_val_loss = float('inf')
        best_state = deepcopy(model.state_dict())
        for _epoch in range(1, self.cfg.epochs + 1):
            _mytime, lastc, _tl, _lc, _lo, _lco, _co, _mgda = icl_train(
                model, optimizer, train_loader, device, lastc, args)
            eval_state = icl_eval(model, device, val_loader, args, evaluator=None)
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
            _xc_logs, o_logs, _xco_logs, _active = self.model(batch, eval_random=False)
            probs = F.softmax(o_logs, dim=-1)
            edge_score = get_edge_importance_icl(self.model, batch)
        return probs.detach().cpu().numpy(), edge_score.detach().cpu().numpy()
