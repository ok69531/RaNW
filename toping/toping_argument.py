import argparse


def load_toping_args():
    """Arguments of TopInG (LRI-Bern with persistent homology); the defaults follow src/configs/ba_2motifs.yml and mutag.yml of
    https://github.com/unlimitedshaver/TopoEx."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='../dataset',
                         help='local dataset root (relative to the toping/ directory this script runs from)')
    parser.add_argument('--dataset', type=str, default='MUTAG')
    parser.add_argument('--train_frac', type=float, default=0.8)
    parser.add_argument('--val_frac', type=float, default=0.1)
    parser.add_argument('--num_runs', type=int, default=10)
    parser.add_argument('--run_seed', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--task', type=str, default='cls', help='reg when dataset is hlm, mlm, qed, and rlm')

    # graph -> cell-complex conversion (cell_utils.convert_graph_dataset_with_rings)
    parser.add_argument('--max_ring_size', type=int, default=5, help='rings up to this length become 2-cells')
    parser.add_argument('--include_down_adj', type=bool, default=True)
    parser.add_argument('--init_method', type=str, default='sum', help='how to init higher-cell features from their boundary nodes')
    parser.add_argument('--n_jobs', type=int, default=1, help='parallel workers for the graph->complex conversion (joblib)')

    # f_theta: OGBEmbedCINpp cell-complex backbone
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--drop_rate', type=float, default=0.15)
    parser.add_argument('--nonlinearity', type=str, default='relu')
    parser.add_argument('--readout', type=str, default='sum', help='sum or mean, per-layer cell pooling')
    parser.add_argument('--final_readout', type=str, default='sum', help='sum or mean, across dims 0/1/2')
    parser.add_argument('--drop_position', type=str, default='lin2', help='where dropout is applied: lin1, lin2, or final_readout')
    parser.add_argument('--graph_norm', type=str, default='bn', help='bn, ln, or id')
    parser.add_argument('--atom_encoder', type=bool, default=False, help='use OGB AtomEncoder/BondEncoder instead of a plain Linear embed')

    # f_phi: ExtractorMLP (cell-attention logits) + LRIBern config
    parser.add_argument('--extractor_dropout_p', type=float, default=0.2)
    parser.add_argument('--norm_type', type=str, default='batch')
    parser.add_argument('--act_type', type=str, default='relu')
    parser.add_argument('--temperature', type=float, default=1.0, help='Bernoulli-Concrete sampling temperature')
    parser.add_argument('--decay_interval', type=int, default=10)
    parser.add_argument('--decay_r', type=float, default=0.1)
    parser.add_argument('--init_r', type=float, default=0.8)
    parser.add_argument('--attn_constraint', type=str, default='none')
    parser.add_argument('--pred_loss_coef', type=float, default=1.0)
    parser.add_argument('--info_loss_coef', type=float, default=0.1)

    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--warmup', type=int, default=0, help='epochs of plain (unmasked) clf-only pretraining before the LRI-Bern phase')

    # learning rates: warmup phase (wp), extractor (attn), persistence readout (emb); pred_lr is the one of the classifier
    parser.add_argument('--wp_lr', type=float, default=1.0e-3)
    parser.add_argument('--wp_wd', type=float, default=1.0e-5)
    parser.add_argument('--attn_lr', type=float, default=1.0e-3)
    parser.add_argument('--attn_wd', type=float, default=1.0e-5)
    parser.add_argument('--emb_lr', type=float, default=1.0e-3)
    parser.add_argument('--emb_wd', type=float, default=1.0e-5)
    parser.add_argument('--pred_lr', type=float, default=1.0e-3)
    parser.add_argument('--pred_wd', type=float, default=1.0e-5)

    # spmotif arguments
    parser.add_argument('--max_degree', type=int, default=10)
    parser.add_argument('--bias', type=float, default=0.5)
    parser.add_argument('--num_classes', type=int, default=3)

    try:
        args = parser.parse_args()
    except SystemExit:
        args = parser.parse_args([])

    return args
