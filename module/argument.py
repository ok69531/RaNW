import argparse


def get_args():
    parser = argparse.ArgumentParser()

    # data / run
    parser.add_argument('--data_root', type=str, default='dataset',
                         help='local dataset root (relative to the working directory the script is run from)')
    parser.add_argument('--dataset', type=str, default='MUTAG',
                         help='MUTAG, Mutagenicity, NCI1, PROTEINS, DD, IMDB-BINARY, IMDB-MULTI, COLLAB, '
                              'BA-2motif, spmotif, MNIST, benzene, '
                              'hlm, mlm, qed, rlm, ogbg-mol*')
    parser.add_argument('--train_frac', type=float, default=0.8)
    parser.add_argument('--val_frac', type=float, default=0.1)
    parser.add_argument('--num_runs', type=int, default=10)
    parser.add_argument('--run_seed', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--task', type=str, default='cls', help='cls, or reg when dataset is hlm, mlm, qed, rlm')

    # f_theta: GNN encoder
    parser.add_argument('--gnn_type', type=str, default='gin', help='gin or gcn')
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--dropout_p', type=float, default=0.3)
    parser.add_argument('--readout', type=str, default='max', help='sum, mean, or max')

    # f_phi: edge importance estimator
    parser.add_argument('--extractor_dropout_p', type=float, default=0.5)
    parser.add_argument('--tau', type=float, default=0.5, help='Binary-Concrete temperature for edge mask sampling')

    # mixture prior on the edge importance (model/xgnn.py: MixturePrior)
    parser.add_argument('--prior_mu1', type=float, default=0.75)
    parser.add_argument('--prior_mu2', type=float, default=0.25)
    parser.add_argument('--prior_var1', type=float, default=0.25, help='standard deviation (sigma, not variance) of the mu1 component: fixed, or the initial value with --learn_prior_sigma')
    parser.add_argument('--prior_var2', type=float, default=0.25, help='standard deviation (sigma, not variance) of the mu2 component: fixed, or the initial value with --learn_prior_sigma')
    parser.add_argument('--prior_weight', type=float, default=0.7, help='a, fixed mixture weight on the mu1 component')
    parser.add_argument('--learn_prior_sigma', action='store_true',
                        help='learn the two prior sigmas (sigma = exp(s), s trained) instead of keeping them fixed')
    parser.add_argument('--gamma', type=float, default=0.001,
                        help='coefficient of the variance penalty gamma * (sigma1^2 + sigma2^2) that keeps learned sigmas '
                             'from growing without bound; only used with --learn_prior_sigma (no-op otherwise)')

    # loss = pred_loss_coef * L_pred + prior_loss_coef * L_prior
    parser.add_argument('--pred_loss_coef', type=float, default=1.0)
    parser.add_argument('--prior_loss_coef', type=float, default=0.05, help='beta')

    parser.add_argument('--num_reference_graphs', type=str, default='all',
                        help="training: number K of reference graphs per target graph, drawn uniformly without "
                             "replacement from the other graphs of the mini-batch ('all' = all B - 1 of them)")

    parser.add_argument('--lr', type=float, default=0.0005)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--epochs', type=int, default=100)

    # spmotif
    parser.add_argument('--max_degree', type=int, default=10, help='fallback input_dim for datasets without num_features')
    parser.add_argument('--bias', type=float, default=0.5, help='train-set probability of the class-correlated basis')
    parser.add_argument('--num_classes', type=int, default=3)

    return parser
