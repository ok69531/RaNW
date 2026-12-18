"""Trains the Graph Autoencoder (model.py) on the training graphs of the context-swap simulation.

    python -m simulation.unsupervised.train
    python -m simulation.unsupervised.train --seed 1 --epochs 200 --out_dir simulation/unsupervised/output_seed1

The cached simulation dataset is read from simulation/output/datasets/. The last epoch is saved; the validation loss is only
logged. Afterwards the node embeddings of all splits are extracted in evaluation mode.

Output, in simulation/unsupervised/output/:
    encoder.pt                  {'state_dict', 'encoder_args', 'input_dim', 'seed'}
    {train,val,test_seen,test_unseen}_embeddings.pt
        'embeddings'            list of tensors (n_i, d), one per graph
        'split', 'graph_index'  graph i is dataset[split][graph_index[i]]
        'pair_id', 'context_id', 'num_nodes'
    training_log.csv            loss per epoch
    config.json                 hyperparameters and reconstruction results
"""

import argparse
import csv
import json
import logging
import os
import sys

# the repository root must be on sys.path, but not this folder (its model.py would hide the package `model`)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
sys.path[:] = [_REPO_ROOT] + [p for p in sys.path if os.path.abspath(p or '.') not in (_THIS_DIR, _REPO_ROOT)]

import simulation  # noqa: F401, E402  (graph_tool before torch, see simulation/main.py)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from torch.optim import Adam  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from module.utils import set_seed  # noqa: E402
from simulation.config import SimConfig  # noqa: E402
from simulation.data import dataset_cache_path, load_or_build_dataset  # noqa: E402
from simulation.unsupervised.model import GAE, build_encoder, dense_pairs, gae_loss_terms  # noqa: E402


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, default=0, help='training seed (weights, shuffling, dropout)')
    parser.add_argument('--data_seed', type=int, default=0, help='seed of the simulation dataset to read')
    parser.add_argument('--dataset_path', default=None, help='default: the cached dataset of --data_seed in simulation/output/datasets')
    parser.add_argument('--out_dir', default=os.path.join(_THIS_DIR, 'output'))
    # encoder: the values of the RaNW models of the simulation
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dropout_p', type=float, default=0.3)
    # optimization
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--device', default='auto', help="'auto' (cuda if available), 'cpu', 'cuda', 'cuda:1', ...")
    args, unknown = parser.parse_known_args()  # a Jupyter kernel passes its own arguments
    if unknown:
        logging.warning(f'ignoring unrecognized arguments: {unknown}')
    return args


def run_epoch(model, loader, device, optimizer=None):
    """One pass, with training if `optimizer` is given. Returns the means over the graphs of (loss, edge term, non-edge term)."""
    training = optimizer is not None
    model.train(training)
    sums, n_graphs = np.zeros(3), 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = batch.to(device)
            edge_term, nonedge_term = gae_loss_terms(model(batch), batch.edge_index, batch.batch)
            loss = 0.5 * (edge_term + nonedge_term).mean()
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            sums += np.array([loss.item(), edge_term.mean().item(), nonedge_term.mean().item()]) * batch.num_graphs
            n_graphs += batch.num_graphs
    return sums / n_graphs


@torch.no_grad()
def extract(model, graphs, batch_size, device):
    """Node embeddings (one tensor per graph) and reconstruction summaries in evaluation mode."""
    model.eval()
    embeddings, prob_edge, prob_nonedge, aucs = [], [], [], []
    for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        h = model(batch)
        logits, adj, pairs = dense_pairs(h, batch.edge_index, batch.batch)
        for i in range(batch.num_graphs):
            prob = torch.sigmoid(logits[i][pairs[i]]).cpu().numpy()
            target = adj[i][pairs[i]].cpu().numpy()
            prob_edge.append(prob[target == 1].mean())
            prob_nonedge.append(prob[target == 0].mean())
            aucs.append(roc_auc_score(target, logits[i][pairs[i]].cpu().numpy()))  # logits: sigmoid saturates to ties
        # clone: a slice would be saved with the whole batch tensor
        embeddings.extend(h[batch.ptr[i]:batch.ptr[i + 1]].cpu().clone() for i in range(batch.num_graphs))
    summary = {'mean_prob_edge': float(np.mean(prob_edge)), 'mean_prob_nonedge': float(np.mean(prob_nonedge)),
               'reconstruction_auc': float(np.mean(aucs))}
    return embeddings, summary


def main():
    logging.basicConfig(format='%(message)s', level=logging.INFO, force=True)
    args = get_args()
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    set_seed(args.seed)

    # with an explicit path the dataset is only read
    dataset_path = args.dataset_path or dataset_cache_path(SimConfig(data_seed=args.data_seed))
    dataset = load_or_build_dataset(SimConfig(data_seed=args.data_seed), path=dataset_path, log=logging.info)
    test_seen = [i for i, g in enumerate(dataset['test']) if int(g.is_seen) == 1]
    test_unseen = [i for i, g in enumerate(dataset['test']) if int(g.is_seen) == 0]
    # name of the output file -> (split of the dataset, indices into it)
    splits = {'train': ('train', list(range(len(dataset['train'])))), 'val': ('val', list(range(len(dataset['val'])))),
              'test_seen': ('test', test_seen), 'test_unseen': ('test', test_unseen)}
    graphs = {name: [dataset[split][i] for i in index] for name, (split, index) in splits.items()}
    logging.info('graphs: ' + ', '.join(f'{name} {len(g)}' for name, g in graphs.items()) + f' | device {device}')

    encoder_args = {'hidden_dim': args.hidden_dim, 'num_layers': args.num_layers, 'dropout_p': args.dropout_p}
    model = GAE(build_encoder(dataset['input_dim'], **encoder_args)).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_loader = DataLoader(graphs['train'], batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(graphs['val'], batch_size=args.batch_size, shuffle=False)
    os.makedirs(args.out_dir, exist_ok=True)
    columns = ['epoch', 'train_loss', 'train_edge_term', 'train_nonedge_term', 'val_loss', 'val_edge_term', 'val_nonedge_term']
    with open(os.path.join(args.out_dir, 'training_log.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for epoch in range(1, args.epochs + 1):
            train = run_epoch(model, train_loader, device, optimizer)   # training mode (dropout, batch statistics)
            val = run_epoch(model, val_loader, device)                  # eval mode, monitoring only
            writer.writerow([epoch, *(f'{v:.6f}' for v in (*train, *val))])
            f.flush()
            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                logging.info(f'epoch {epoch:4d} | train loss {train[0]:.4f} (edge {train[1]:.4f}, non-edge {train[2]:.4f}) '
                             f'| val loss {val[0]:.4f}')

    torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.encoder.state_dict().items()},
                'encoder_args': encoder_args, 'input_dim': dataset['input_dim'], 'seed': args.seed},
               os.path.join(args.out_dir, 'encoder.pt'))

    results = {}
    for name, (split, index) in splits.items():
        embeddings, summary = extract(model, graphs[name], args.batch_size, device)
        loss, edge_term, nonedge_term = run_epoch(model, DataLoader(graphs[name], batch_size=args.batch_size), device)
        results[name] = {'loss': float(loss), 'edge_term': float(edge_term), 'nonedge_term': float(nonedge_term), **summary}
        torch.save({'embeddings': embeddings, 'split': split, 'graph_index': torch.tensor(index),
                    'pair_id': torch.tensor([int(g.pair_id) for g in graphs[name]]),
                    'context_id': torch.tensor([int(g.context_id) for g in graphs[name]]),
                    'num_nodes': torch.tensor([g.num_nodes for g in graphs[name]])},
                   os.path.join(args.out_dir, f'{name}_embeddings.pt'))
        logging.info(f'{name}: {len(embeddings)} graphs, {sum(e.size(0) for e in embeddings)} nodes x {embeddings[0].size(1)} | '
                     f'loss {loss:.4f} | mean A_hat edge {summary["mean_prob_edge"]:.4f} / non-edge '
                     f'{summary["mean_prob_nonedge"]:.4f} | per-graph AUC {summary["reconstruction_auc"]:.4f}')

    config = {**vars(args), 'device': str(device), 'optimizer': 'Adam', 'gnn_type': 'gin', 'activation': 'relu (every layer)',
              'decoder': 'inner product', 'loss': 'balanced BCE with logits over all node pairs u<v, mean over graphs',
              'saved_model': 'last epoch', 'dataset_path': os.path.relpath(dataset_path, _REPO_ROOT),
              'input_dim': dataset['input_dim'], 'num_graphs': {name: len(g) for name, g in graphs.items()},
              'torch': torch.__version__, 'final_eval_mode': results}
    with open(os.path.join(args.out_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    logging.info(f'saved to {args.out_dir}')


if __name__ == '__main__':
    main()
