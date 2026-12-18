"""Adapter of DIR (dir/), trained with dir_train.train_one_seed, which returns the best-validation weights.

`train_one_seed` needs a test split, whose metrics are not used here; the validation graphs are passed instead.
"""

import torch
import torch.nn.functional as F

from simulation.models._pathutil import add_repo_paths, load_baseline_defaults
from simulation.models.base_adapter import BaseAdapter

add_repo_paths('dir')
from dir_model import SPMotifNet, CausalAttNet, DIRPredictor  # noqa: E402
from dir_train import train_one_seed  # noqa: E402
from dir_utils import set_masks, clear_masks  # noqa: E402
from dir_argument import load_dir_args  # noqa: E402


class DIRAdapter(BaseAdapter):
    name = 'DIR'

    def _build_args(self):
        cfg = self.cfg
        # the defaults of dir_argument.py
        args = load_baseline_defaults(load_dir_args)

        args.dataset = 'context_sim'
        args.task = 'cls'
        args.epoch = cfg.epochs
        args.batch_size = cfg.batch_size
        # keeps the pre-training phase shorter than a small number of epochs, since checkpoints are selected only after it
        args.pretrain = min(args.pretrain, max(1, cfg.epochs // 6))
        return args

    def fit(self, train_list, val_list, input_dim, output_dim, device, seed):
        from module.utils import set_seed
        set_seed(seed)
        args = self._build_args()
        self.device = device

        result = train_one_seed(train_list, val_list, val_list, input_dim, output_dim, device, args)

        g = SPMotifNet(args.channels, output_dim).to(device)
        att_net = CausalAttNet(input_dim, args).to(device)
        g.load_state_dict(result['params'][0])
        att_net.load_state_dict(result['params'][1])
        g.eval()
        att_net.eval()

        self.predictor = DIRPredictor(g, att_net)
        self.g = g
        self.att_net = att_net
        self._ckpt_modules = {'g': g, 'att_net': att_net}
        return {'val_acc': result['val_acc']}

    def predict_proba_and_edge_score(self, batch):
        self.g.eval()
        self.att_net.eval()
        with torch.no_grad():
            (causal_x, causal_edge_index, causal_edge_attr, causal_edge_weight, causal_batch), \
                _conf, edge_score = self.att_net(batch)
            set_masks(causal_edge_weight, self.g)
            out = self.g(x=causal_x, edge_index=causal_edge_index,
                         edge_attr=causal_edge_attr, batch=causal_batch)
            clear_masks(self.g)
            probs = F.softmax(out, dim=-1)
        return probs.detach().cpu().numpy(), edge_score.detach().cpu().numpy()
