import argparse


def load_icl_args():

    str2bool = lambda x: x.lower() == "true"
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_root', type=str, default='../dataset',
                         help='local dataset root (relative to the icl/ directory this script runs from)')
    parser.add_argument('--step_size', type=float, default=0.001)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    #################### toy example #######################
    parser.add_argument('--pretrain', type=int, default=30)
    parser.add_argument('--max_degree', type=int, default=10)
    parser.add_argument('--num_classes', type=int, default=3)
    parser.add_argument('--bias', type=float, default=0.5)
    parser.add_argument('--penalty_weight', default=0.1, type=float, help='penalty weight')
    parser.add_argument('--train_type', type=str, default="base", help="irm, dro, base")
    parser.add_argument('--drop_out', type=float, default=0.2, help="dropout in net")

    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=128)

    parser.add_argument('--the', type=int, default=0)
    parser.add_argument('--with_random', type=str2bool, default=True)
    parser.add_argument('--eval_random', type=str2bool, default=False)
    parser.add_argument('--normalize', type=str2bool, default=False)
    parser.add_argument('--save_model', type=str2bool, default=False)
    parser.add_argument('--inference', type=str2bool, default=False)
    parser.add_argument('--without_node_attention', type=str2bool, default=False)
    parser.add_argument('--without_edge_attention', type=str2bool, default=False)
    parser.add_argument('--stop_usemgda', type=str2bool, default=False)
    parser.add_argument('--k', type=int, default=3)

    #################### MGDA multi-task training #######################
    parser.add_argument('--train_model', type=str, default="swl", help="agb, wgb, swl, mgda")
    parser.add_argument('--weight_grad_modle', type=str, default="norm", help="norm, mean")
    parser.add_argument('--mgda_model', type=str, default="loss+", help="loss, loss+, l2")
    parser.add_argument('--mgda_with_double_co', type=str2bool, default=False)
    parser.add_argument('--mgda_with_loss_4', type=str2bool, default=False)
    parser.add_argument('--replace_co', type=str2bool, default=False)
    parser.add_argument('--double_co_use_mgda', type=str2bool, default=False)
    parser.add_argument('--temperature', type=float, default=0.3)
    parser.add_argument('--dir_b', type=float, default=0.9)
    parser.add_argument('--accsave', type=str, default="")

    #################### Causal GNN settings #######################
    parser.add_argument('--layers', type=int, default=3)
    parser.add_argument('--c', type=float, default=0.5)
    parser.add_argument('--o', type=float, default=0.5)
    parser.add_argument('--co', type=float, default=0.5)
    parser.add_argument('--harf_hidden', type=float, default=0.5)
    parser.add_argument('--cat_or_add', type=str, default="add")
    ##################### baseline training ######################
    parser.add_argument('--num_layers', type=int, default=3)

    parser.add_argument('--folds', type=int, default=10)
    parser.add_argument('--fc_num', type=str, default="222")
    parser.add_argument('--save_dir', type=str, default="debug")
    parser.add_argument('--dataset', type=str, default="MUTAG")
    parser.add_argument('--epoch_select', type=str, default='test_max')
    parser.add_argument('--model', type=str, default="CausalGIN", help="GCN, GIN")
    parser.add_argument('--hidden', type=int, default=128)

    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--lr_decay_factor', type=float, default=0.5)
    parser.add_argument('--lr_decay_step_size', type=int, default=500)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--global_pool', type=str, default="sum")
    parser.add_argument('--gpu_id', type=str, default="0")
    parser.add_argument('--attion_loss', type=str2bool, default=False)

    parser.add_argument('--task', type=str, default='cls')
    parser.add_argument('--num_runs', type=int, default=10)
    parser.add_argument('--run_seed', type=int, default=0)
    parser.add_argument('--train_frac', type=float, default=0.8)
    parser.add_argument('--val_frac', type=float, default=0.1)

    try:
        args = parser.parse_args()
    except SystemExit:
        args = parser.parse_args([])

    return args
