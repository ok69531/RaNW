"""Adapter of CIGA (ciga/), trained with ciga_train.train_one_seed. The edge score is the raw score of the featurizer
(`CIGA.edge_scores`), and the predictions are those of the invariant subgraph.

`train_one_seed` needs a test split, whose metrics are not used here; the validation graphs are passed instead.
"""

import torch
import torch.nn.functional as F

from simulation.models._pathutil import add_repo_paths, load_baseline_defaults
from simulation.models.base_adapter import BaseAdapter

add_repo_paths('ciga')
from ciga_model import CIGA  # noqa: E402
from ciga_train import train_one_seed  # noqa: E402
from ciga_argument import load_ciga_args  # noqa: E402


class CIGAAdapter(BaseAdapter):
    name = 'CIGA'

    def _build_args(self):
        cfg = self.cfg
        # the defaults of ciga_argument.py
        args = load_baseline_defaults(load_ciga_args)

        args.dataset = 'context_sim'
        args.task = 'cls'
        args.multi_label = False
        args.epoch = cfg.epochs
        args.batch_size = cfg.batch_size
        # keeps the pre-training phase shorter than a small number of epochs
        args.pretrain = min(args.pretrain, max(1, cfg.epochs // 6))
        return args

    def fit(self, train_list, val_list, input_dim, output_dim, device, seed):
        from module.utils import set_seed
        set_seed(seed)
        args = self._build_args()
        self.device = device

        result = train_one_seed(train_list, val_list, val_list, input_dim, output_dim, device, args)

        model = CIGA(input_dim, output_dim, args).to(device)
        model.load_state_dict(result['params'])
        model.eval()

        self.model = model
        self._ckpt_modules = {'model': model}
        return {'val_acc': result['val_acc']}

    def predict_proba_and_edge_score(self, batch):
        self.model.eval()
        with torch.no_grad():
            probs = F.softmax(self.model(batch), dim=-1)
            edge_score = self.model.edge_scores(batch)
        return probs.detach().cpu().numpy(), edge_score.detach().cpu().numpy()
