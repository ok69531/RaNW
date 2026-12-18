"""Adapter of TopInG (toping/), trained with toping_train.train_one_seed.

TopInG works on cell complexes, and the graph-to-complex conversion reorders the edges. `evaluate_graphs` is therefore
overridden: `core_edge_id` is passed through the conversion as `edge_label`, which undergoes the same reordering, so every
edge score can be matched to its core edge. A complex has one 1-cell per undirected edge, so `canonical_edge_id` is the identity.

Requires torchPHext, gudhi and graph_tool.
"""

import numpy as np
import torch
import torch.nn.functional as F

from module.utils import set_seed

from simulation.models._pathutil import add_repo_paths, load_baseline_defaults
from simulation.models.base_adapter import BaseAdapter

add_repo_paths('toping')
from toping_model import build_baseline  # noqa: E402
from toping_train import train_one_seed  # noqa: E402
from toping_dataset import get_complex_loaders, to_complex_dataset  # noqa: E402
from cell_complex import ComplexBatch  # noqa: E402
from toping_argument import load_toping_args  # noqa: E402


class TopingAdapter(BaseAdapter):
    name = 'Toping'

    def _build_args(self, output_dim):
        cfg = self.cfg
        # the defaults of toping_argument.py
        args = load_baseline_defaults(load_toping_args)

        # the name only has to differ from the OGB datasets and from those with a ground truth
        args.dataset = 'context_swap_sim'
        args.task = 'cls'
        args.multi_label = False  # read by build_baseline
        args.num_classes = output_dim
        # use_original_hparams=False: the shared hidden_dim / num_layers (config.py)
        if not cfg.use_original_hparams:
            args.hidden_dim = cfg.hidden_dim
            args.num_layers = cfg.num_layers
        args.batch_size = cfg.batch_size
        args.epochs = cfg.epochs
        return args

    def fit(self, train_list, val_list, input_dim, output_dim, device, seed):
        set_seed(seed)
        args = self._build_args(output_dim)
        self.device = device

        # the validation graphs are passed as the unused test split
        train_loader, val_loader, test_loader, x_dim, edge_attr_dim = get_complex_loaders(
            train_list, val_list, val_list, args, v_label=False, e_label=False)

        result = train_one_seed(train_loader, val_loader, test_loader, x_dim, edge_attr_dim,
                                 output_dim, device, args)

        baseline, _clf, _extractor = build_baseline(x_dim, edge_attr_dim, output_dim, args, device)
        baseline.load_state_dict(result['params'])
        baseline.eval()

        self.model = baseline
        self._ckpt_modules = {'model': baseline}
        self.x_dim = x_dim
        self.edge_attr_dim = edge_attr_dim
        self.output_dim = output_dim
        return {'val_loss': result['val_loss'], 'val_acc': result['val_acc']}

    @torch.no_grad()
    def evaluate_graphs(self, data_list, batch_size=1):
        """Evaluates one graph at a time (see the module docstring)."""
        args = self._build_args(self.output_dim)
        self.model.eval()

        results = []
        for data in data_list:
            tagged = data.clone()
            # core_edge_id + 1 (0 = not a core edge), because the label is used as a nonnegative filtration value
            tagged.edge_label = (tagged.core_edge_id + 1).float()
            complex_ds, _dim, _nf = to_complex_dataset([tagged], args, v_label=False, e_label=True)
            batch = ComplexBatch.from_complex_list(list(complex_ds.complexes), max_dim=2).to(self.device)

            if batch.dimension < 2:
                # does not occur here: every core motif has a ring
                raise RuntimeError(
                    'toping: graph has no ring-derived dim-2 cochain (batch.dimension < 2); '
                    'this simulation\'s core motifs are all supposed to guarantee one.')

            _loss, _loss_dict, _org_logits, masked_logits, _ver_attn, edge_attn, _ = self.model.forward_pass(
                batch, epoch=0, warmup=False, do_sampling=False)

            probs = F.softmax(masked_logits, dim=-1).detach().cpu().numpy()[0]
            edge_score = edge_attn.detach().cpu().numpy()
            core_edge_id = batch.edge_label.detach().cpu().numpy().round().astype(int) - 1
            is_core_edge = (core_edge_id >= 0).astype(np.float32)
            canonical_edge_id = np.arange(len(edge_score))

            results.append({
                'probs': probs,
                'edge_score': edge_score,
                'is_core_edge': is_core_edge,
                'core_edge_id': core_edge_id,
                'canonical_edge_id': canonical_edge_id,
                'y': int(data.y.item()),
                'pair_id': int(data.pair_id.item()),
                'context_id': int(data.context_id.item()),
                'num_core_edges': int(data.num_core_edges.item()),
            })
        return results
