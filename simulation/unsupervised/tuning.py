"""Grid search for RaNW and RaNW-MLP on a frozen GAE-pretrained encoder.

    python -m simulation.unsupervised.tuning
    python -m simulation.unsupervised.tuning --model ranw --seed 1 --out_dir simulation/unsupervised/output/tuning_seed1

The models and the training loop are those of the simulation, with two differences:
  * the encoder of `--encoder` (train.py) is frozen and stays in evaluation mode; the gradient still reaches f_phi through the
    edge mask;
  * the searched `hidden_dim` is the width of f_phi only (`selector_hidden_dim` in the result files), since the encoder
    dimension is fixed by the checkpoint.

All other hyperparameters are read from the saved simulation runs (BASE_CONFIGS). The combination with the best validation
interpretation AUC (ties: accuracy) is selected and evaluated on the test graphs.

Output, in {--out_dir}/{ranw,mlp}/: tuning_results.csv, best_config.json, best_model.pt, test_results.csv,
embeddings.pt (graph embeddings z with metadata), training_logs/{combination}.csv
"""

import argparse
import csv
import hashlib
import itertools
import json
import logging
import os
import sys
import time
from argparse import Namespace
from copy import deepcopy

# the repository root must be on sys.path, but not this folder (its model.py would hide the package `model`)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
sys.path[:] = [_REPO_ROOT] + [p for p in sys.path if os.path.abspath(p or '.') not in (_THIS_DIR, _REPO_ROOT)]

import simulation  # noqa: F401, E402  (graph_tool before torch, see simulation/main.py)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.optim import Adam  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from model.xgnn import MLP, eval_one_batch, train_one_batch  # noqa: E402
from module.utils import set_seed  # noqa: E402
from simulation.config import SimConfig  # noqa: E402
from simulation.data import dataset_cache_path, load_or_build_dataset  # noqa: E402
from simulation.experiments.context_swap import evaluate_context_swap  # noqa: E402
from simulation.metrics.consistent_recall import topk_core_edge_ids  # noqa: E402
from simulation.metrics.context_sensitivity import canonical_record  # noqa: E402
from simulation.metrics.interpretation import accuracy, interpretation_auc  # noqa: E402
from simulation.models.ranw_adapter import RaNWAdapter  # noqa: E402
from simulation.models.ranw_mlp_adapter import RaNWMLPAdapter  # noqa: E402
from simulation.unsupervised.model import load_pretrained_encoder  # noqa: E402

from model.mlp_model import XGNNMLP  # noqa: E402
from model.ranw_model import XGNNNW, make_reference_loader, make_train_loader  # noqa: E402

SEARCH_SPACE = {
    'ranw': {
        'lr': [1e-3, 5e-3],
        'hidden_dim': [64, 128],  # width of f_phi
        'kernel_tau': [1.0, 2.0],
        'kernel_output_dim': [4, 8, 16],
    },
    'mlp': {
        'lr': [1e-3, 5e-3],
        'clf_hidden_dim': [64, 128],
    },
}

# saved simulation runs that provide every hyperparameter that is not searched
BASE_CONFIGS = {'ranw': 'simulation/output/context_swap/ranw/refs_64/configs/seed0.json',
                'mlp': 'simulation/output/context_swap/ranw_mlp/configs/seed0.json'}

MODELS = {'ranw': (XGNNNW, RaNWAdapter), 'mlp': (XGNNMLP, RaNWMLPAdapter)}
RESULT_NAMES = {'hidden_dim': 'selector_hidden_dim'}  # search key -> column name


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default='All', choices=['ranw', 'mlp', 'All'])
    parser.add_argument('--seed', type=int, default=0, help='training seed, the same for every combination')
    parser.add_argument('--data_seed', type=int, default=0)
    parser.add_argument('--encoder', default=os.path.join(_THIS_DIR, 'output', 'encoder.pt'), help='GAE checkpoint')
    parser.add_argument('--out_dir', default=os.path.join(_THIS_DIR, 'output', 'tuning'))
    parser.add_argument('--epochs', type=int, default=None, help='default: the value of the base configs (100)')
    parser.add_argument('--batch_size', type=int, default=None, help='default: the value of the base configs (128)')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--overwrite', action='store_true', help='replace existing tuning results in --out_dir')
    parser.add_argument('--wandb', action='store_true',
                        help='also log every combination to wandb, projects xgnn-sim-frozen-gae-{ranw,mlp} (key: wandb_key.txt)')
    args, unknown = parser.parse_known_args()
    if unknown:
        logging.warning(f'ignoring unrecognized arguments: {unknown}')
    return args


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def base_hparams(kind, args):
    with open(os.path.join(_REPO_ROOT, BASE_CONFIGS[kind])) as f:
        hparams = json.load(f)['model_hparams']
    for key in ('epochs', 'batch_size'):
        if getattr(args, key) is not None:
            hparams[key] = getattr(args, key)
    return hparams


def build_model(kind, hparams, combo, input_dim, output_dim, encoder_path, device):
    """The model with the values of the combination and the frozen encoder."""
    model_args = Namespace(**hparams)
    for k, v in combo.items():
        if k != 'hidden_dim':
            setattr(model_args, k, v)
    selector_dim = combo.get('hidden_dim', model_args.hidden_dim)

    model = MODELS[kind][0](input_dim, output_dim, model_args)  # args.hidden_dim is the encoder dimension
    if selector_dim != model_args.hidden_dim:  # f_phi: input 2 * encoder dim, hidden [2h, h]
        model.edge_importance.mlp = MLP([2 * model_args.hidden_dim, 2 * selector_dim, selector_dim, 1],
                                        dropout=model_args.extractor_dropout_p)
    model.encoder = load_pretrained_encoder(encoder_path, readout=model_args.readout)
    return model.to(device), model_args


def check_gradients(kind, model, batch):
    """Checks that the prediction loss alone reaches f_phi through the edge mask. Leaves no gradients and restores the random state."""
    devices = [batch.x.device] if batch.x.is_cuda else []
    coef = model.args.prior_loss_coef
    with torch.random.fork_rng(devices=devices):
        model.train()
        model.args.prior_loss_coef = 0.0
        try:
            model.forward_pass(batch, training=True)[2].backward()
        finally:
            model.args.prior_loss_coef = coef
    head = model.kernel if kind == 'ranw' else model.classifier

    def grad_norm(module):
        grads = [p.grad for p in module.parameters()]
        return 0.0 if any(g is None for g in grads) else float(torch.stack([g.norm() for g in grads]).norm())

    result = {'selector_grad_norm_from_pred_loss': grad_norm(model.edge_importance), 'head_grad_norm': grad_norm(head),
              'encoder_has_no_grad': all(p.grad is None for p in model.encoder.parameters()),
              'encoder_eval_after_model_train': not any(m.training for m in model.encoder.modules())}
    model.zero_grad(set_to_none=True)
    if not (result['selector_grad_norm_from_pred_loss'] > 0 and result['head_grad_norm'] > 0
            and result['encoder_has_no_grad'] and result['encoder_eval_after_model_train']):
        raise RuntimeError(f'gradient check failed: {result}')
    return result


def run_epoch(model, optimizer, loader, phase, device):
    """As run_one_epoch of model/xgnn.py, but returns every loss term."""
    sums, correct, n = {}, 0, 0
    for batch in loader:
        batch = batch.to(device)
        if phase == 'train':
            _, loss_dict, p_hat = train_one_batch(model, optimizer, batch)
        else:
            _, loss_dict, p_hat = eval_one_batch(model, batch)
        for k, v in loss_dict.items():
            sums[k] = sums.get(k, 0.0) + v
        correct += int((p_hat.argmax(-1) == batch.y.view(-1).cpu()).sum())
        n += batch.num_graphs
    return {**{k: v / len(loader) for k, v in sums.items()}, 'acc': correct / n}


def validate(model, kind, val_loader, reference_loader, optimizer, device):
    if kind == 'ranw':
        with model.reference_graphs(reference_loader, device):
            return run_epoch(model, optimizer, val_loader, 'valid', device)
    return run_epoch(model, optimizer, val_loader, 'valid', device)


def make_adapter(kind, cfg, model, reference_loader, device):
    """The simulation adapter of a trained model, for `evaluate_graphs`."""
    adapter = MODELS[kind][1](cfg)
    adapter.model, adapter.device = model, device
    if kind == 'ranw':
        adapter.reference_loader = reference_loader
    return adapter


def train_combination(kind, hparams, combo, dataset, args, device, log_path):
    """Trains one combination and returns its validation results."""
    set_seed(args.seed)
    train_loader = make_train_loader(dataset['train'], hparams['batch_size'])
    val_loader = DataLoader(dataset['val'], batch_size=hparams['batch_size'], shuffle=False)
    reference_loader = make_reference_loader(dataset['train'], Namespace(**hparams), args.seed) if kind == 'ranw' else None

    model, model_args = build_model(kind, hparams, combo, dataset['input_dim'], dataset['output_dim'], args.encoder, device)
    optimizer = Adam([p for p in model.parameters() if p.requires_grad], lr=model_args.lr, weight_decay=model_args.weight_decay)
    pretrained = torch.load(args.encoder, map_location=device)['state_dict']
    grads = check_gradients(kind, model, next(iter(DataLoader(dataset['train'], batch_size=hparams['batch_size']))).to(device))

    start = time.time()
    best_loss, best_state, best_epoch, rows = float('inf'), None, 0, []
    for epoch in range(1, model_args.epochs + 1):
        train = run_epoch(model, optimizer, train_loader, 'train', device)
        val = validate(model, kind, val_loader, reference_loader, optimizer, device)
        rows.append({'epoch': epoch, **{f'train_{k}': v for k, v in train.items()}, **{f'val_{k}': v for k, v in val.items()}})
        if val['loss'] < best_loss:
            best_loss, best_state, best_epoch = val['loss'], deepcopy(model.state_dict()), epoch
    train_time = time.time() - start
    if best_state is None:
        raise RuntimeError('the validation loss was never finite')

    # the parameters and buffers of the encoder must be unchanged
    after = model.encoder.state_dict()
    unchanged = set(after) == set(pretrained) and all(torch.equal(after[k], pretrained[k]) for k in pretrained)
    if not unchanged:
        raise RuntimeError('the frozen encoder changed during training')
    with open(log_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    model.load_state_dict(best_state)
    losses = validate(model, kind, val_loader, reference_loader, optimizer, device)
    adapter = make_adapter(kind, SimConfig(batch_size=model_args.batch_size), model, reference_loader, device)
    results = adapter.evaluate_graphs(dataset['val'], batch_size=model_args.batch_size)
    records = [canonical_record(r) for r in results]
    recalls = [len(top) / k for top, k in map(topk_core_edge_ids, records)]
    metrics = {'val_interp_auc': interpretation_auc(records), 'val_recall_at_k': float(np.mean(recalls)),
               'val_accuracy': accuracy(results), 'val_pred_loss': losses['pred'], 'val_prior_loss': losses['prior'],
               'val_total_loss': losses['loss']}
    check = {**grads, 'encoder_params_and_buffers_unchanged': unchanged,
             'encoder_tensors_compared': len(pretrained),
             'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
             'frozen_parameters': sum(p.numel() for p in model.parameters() if not p.requires_grad)}
    return {'metrics': metrics, 'best_epoch': best_epoch, 'train_time_sec': train_time, 'check': check,
            'model': model, 'model_args': model_args, 'reference_loader': reference_loader}


@torch.no_grad()
def graph_embeddings(model, kind, dataset, batch_size, device):
    """z = pool(GNN(G, alpha)), the input of the prediction head, per split."""
    model.eval()
    test_seen = [i for i, g in enumerate(dataset['test']) if int(g.is_seen) == 1]
    test_unseen = [i for i, g in enumerate(dataset['test']) if int(g.is_seen) == 0]
    splits = {'train': ('train', range(len(dataset['train']))), 'val': ('val', range(len(dataset['val']))),
              'test_seen': ('test', test_seen), 'test_unseen': ('test', test_unseen)}
    out = {}
    for name, (split, index) in splits.items():
        graphs = [dataset[split][i] for i in index]
        z = torch.cat([XGNNMLP.embed(model, b.to(device), training=False)[1].cpu()  # XGNNMLP.embed returns z for both models
                       for b in DataLoader(graphs, batch_size=batch_size, shuffle=False)])
        out[name] = {'z': z, 'split': split, 'graph_index': torch.tensor(list(index)),
                     **{k: torch.tensor([int(getattr(g, k)) for g in graphs])
                        for k in ('y', 'pair_id', 'context_id', 'context_family_id', 'is_seen')}}
    return out


def tune(kind, dataset, args, device):
    out_dir = os.path.join(args.out_dir, kind)
    results_path = os.path.join(out_dir, 'tuning_results.csv')
    config_path = os.path.join(out_dir, 'best_config.json')  # written last, marks a complete tuning
    if not args.overwrite and os.path.exists(config_path):
        with open(config_path) as f:
            done = json.load(f)
        logging.info(f'{kind}: already tuned (nothing is retrained), best {done["searched"]}, validation Interpretation AUC '
                     f'{done["validation"]["val_interp_auc"]:.4f} -> {out_dir}\n'
                     f'    to tune again: --overwrite, or another --out_dir')
        return True
    space = SEARCH_SPACE[kind]
    combos = [dict(zip(space, values)) for values in itertools.product(*space.values())]
    if not args.overwrite and os.path.exists(results_path):
        with open(results_path) as f:
            finished = len(list(csv.DictReader(f)))
        # returns instead of raising, so that main() also skips the later models
        logging.info(f'{kind}: nothing started. {results_path} holds {finished} of {len(combos)} combinations: the tuning is '
                     f'still running in another process, or it was interrupted.\n'
                     f'    running: wait for it. interrupted: run again with --overwrite (terminal), or another --out_dir')
        return False
    if os.path.exists(config_path):
        os.remove(config_path)
    os.makedirs(os.path.join(out_dir, 'training_logs'), exist_ok=True)

    hparams = base_hparams(kind, args)
    encoder_args = torch.load(args.encoder, map_location='cpu')['encoder_args']
    mismatch = {k: (hparams[k], v) for k, v in encoder_args.items() if k != 'dropout_p' and hparams[k] != v}
    if mismatch:
        raise ValueError(f'encoder checkpoint and base config disagree (config, checkpoint): {mismatch}')

    logging.info(f'=== {kind}: {len(combos)} combinations, seed {args.seed}, epochs {hparams["epochs"]}, '
                 f'batch size {hparams["batch_size"]}, device {device}')
    wandb = None
    if args.wandb:
        import wandb
        with open(os.path.join(_REPO_ROOT, 'wandb_key.txt')) as f:
            wandb.login(key=f.readline().strip())

    best, writer = None, None
    with open(results_path, 'w', newline='') as f:
        for number, combo in enumerate(combos, 1):
            named = {RESULT_NAMES.get(k, k): v for k, v in combo.items()}
            tag = '_'.join(f'{k}={v}' for k, v in named.items())
            out = train_combination(kind, hparams, combo, dataset, args, device,
                                    os.path.join(out_dir, 'training_logs', f'{tag}.csv'))
            m = out['metrics']
            row = {'combination': number, **named, **m, 'best_epoch': out['best_epoch'],
                   'train_time_sec': round(out['train_time_sec'], 2), **out['check']}
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            logging.info(f'[{number:2d}/{len(combos)}] {tag} | val AUC {m["val_interp_auc"]:.4f}, recall {m["val_recall_at_k"]:.4f}, '
                         f'acc {m["val_accuracy"]:.4f}, loss {m["val_total_loss"]:.4f} | best epoch {out["best_epoch"]} '
                         f'| {out["train_time_sec"]:.0f}s')
            if wandb is not None:
                run = wandb.init(project=f'xgnn-sim-frozen-gae-{kind.lower()}', name=f'frozen-gae_seed{args.seed}_{tag}',
                                 config={**vars(out['model_args']), **named, 'encoder': 'frozen GAE', 'seed': args.seed})
                wandb.log({**m, 'best_epoch': out['best_epoch']})
                run.finish()
            key = (m['val_interp_auc'], m['val_accuracy'])  # validation only
            if best is None or key > best['key']:
                best = {**out, 'key': key, 'combo': named, 'number': number}

    # the selected combination: test evaluation, checkpoint, embeddings
    model, model_args = best['model'], best['model_args']
    cfg = SimConfig(batch_size=model_args.batch_size)
    adapter = make_adapter(kind, cfg, model, best['reference_loader'], device)
    metrics, _ = evaluate_context_swap(adapter.evaluate_graphs(dataset['test'], batch_size=model_args.batch_size))
    names = ['interpretation_auc', 'recall_at_k', 'accuracy', 'consistent_recall_at_k']
    with open(os.path.join(out_dir, 'test_results.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['setting', *names])
        for setting in ('seen', 'unseen'):
            writer.writerow([setting, *(metrics[f'{setting}_{n}'] for n in names)])
            logging.info(f'{kind} test {setting}: ' + ', '.join(f'{n} {metrics[f"{setting}_{n}"]:.4f}' for n in names))

    encoder_info = {'path': os.path.relpath(args.encoder, _REPO_ROOT), 'sha256': sha256(args.encoder)}
    torch.save({'model': kind, 'seed': args.seed, 'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
                'model_args': vars(model_args), 'selector_hidden_dim': best['combo'].get('selector_hidden_dim', model_args.hidden_dim),
                'encoder': encoder_info, 'best_epoch': best['best_epoch']}, os.path.join(out_dir, 'best_model.pt'))
    torch.save(graph_embeddings(model, kind, dataset, model_args.batch_size, device), os.path.join(out_dir, 'embeddings.pt'))
    with open(config_path, 'w') as f:
        json.dump({'model': kind, 'seed': args.seed, 'data_seed': args.data_seed,
                   'selection': 'max validation Interpretation AUC (tie: validation accuracy); epoch: min validation loss',
                   'combination': best['number'], 'searched': best['combo'], 'best_epoch': best['best_epoch'],
                   'validation': best['metrics'], 'model_args': vars(model_args),
                   'selector_hidden_dim_meaning': 'hidden widths [2h, h] of the edge selector f_phi; the encoder dimension '
                                                  f'(model_args.hidden_dim = {model_args.hidden_dim}) is fixed by the checkpoint',
                   'base_config': BASE_CONFIGS[kind], 'encoder': encoder_info, 'freeze_check': best['check']}, f, indent=2)
    logging.info(f'{kind} best: {best["combo"]} -> {out_dir}')
    return True


def main():
    logging.basicConfig(format='%(message)s', level=logging.INFO, force=True)
    args = get_args()
    args.encoder = os.path.abspath(args.encoder)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)

    dataset_path = dataset_cache_path(SimConfig(data_seed=args.data_seed))
    gae_config = os.path.join(os.path.dirname(args.encoder), 'config.json')  # written next to encoder.pt by train.py
    with open(gae_config) as f:
        gae = json.load(f)
    if os.path.basename(gae['dataset_path']) != os.path.basename(dataset_path):
        raise ValueError(f'the encoder was pretrained on {gae["dataset_path"]}, not on {dataset_path}')
    dataset = load_or_build_dataset(SimConfig(data_seed=args.data_seed), path=dataset_path, log=logging.info)
    logging.info(f'encoder: {args.encoder} (GAE seed {gae["seed"]}, {gae["epochs"]} epochs)')

    for kind in (['ranw', 'mlp'] if args.model == 'All' else [args.model]):
        if not tune(kind, dataset, args, device):
            break


if __name__ == '__main__':
    main()
