"""Per-seed training loop of DIR, shared by dir_main.py and dir_one_run.py."""

import sys
sys.path.append('..')

import logging
from copy import deepcopy

import torch
from torch.optim import Adam
from torch_geometric.loader import DataLoader

from module.interpretation import has_ground_truth, interpretation_auc
from module.zinc_interpretation import is_zinc_dataset, zinc_interpretation_score

from dir_model import SPMotifNet, CausalAttNet, get_edge_importance, DIRPredictor, predict_fn
from dir_utils import set_masks, clear_masks


def train_one_seed(train, val, test, input_dim, output_dim, device, args, feature_map=None):
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False)

    g = SPMotifNet(args.channels, output_dim).to(device)
    att_net = CausalAttNet(input_dim, args).to(device)
    optimizer = Adam(list(g.parameters()) + list(att_net.parameters()), lr=args.net_lr)
    conf_opt = torch.optim.Adam(g.conf_fw.parameters(), lr=args.net_lr)

    if args.task == 'reg':
        criterion = torch.nn.MSELoss(reduction="mean")
    else:
        criterion = torch.nn.CrossEntropyLoss(reduction="mean")

    def target_for(out, graph):
        if args.task == 'reg':
            return graph.y.view(-1).to(torch.float).view(out.shape)
        return graph.y.view(-1).to(torch.long)

    def train_mode():
        g.train()
        att_net.train()

    def val_mode():
        g.eval()
        att_net.eval()

    def test_acc(loader):
        if args.task == 'reg':
            return 0.  # argmax-based accuracy doesn't apply to a continuous target
        acc = 0
        for graph in loader:
            graph = graph.to(device)
            (causal_x, causal_edge_index, causal_edge_attr, causal_edge_weight, causal_batch), \
                (conf_x, conf_edge_index, conf_edge_attr, conf_edge_weight, conf_batch), edge_score = att_net(graph)
            set_masks(causal_edge_weight, g)
            out = g(x=causal_x, edge_index=causal_edge_index, edge_attr=causal_edge_attr, batch=causal_batch)
            clear_masks(g)
            acc += torch.sum(out.argmax(-1).view(-1) == graph.y.view(-1))
        return float(acc) / len(loader.dataset)

    def test_loss(loader):
        # regression: checkpoints are selected by the causal-branch loss, since test_acc() returns 0
        total, n = 0., 0
        for graph in loader:
            graph = graph.to(device)
            (causal_x, causal_edge_index, causal_edge_attr, causal_edge_weight, causal_batch), \
                (conf_x, conf_edge_index, conf_edge_attr, conf_edge_weight, conf_batch), edge_score = att_net(graph)
            set_masks(causal_edge_weight, g)
            out = g(x=causal_x, edge_index=causal_edge_index, edge_attr=causal_edge_attr, batch=causal_batch)
            clear_masks(g)
            total += criterion(out, target_for(out, graph)).item() * graph.num_graphs
            n += graph.num_graphs
        return total / n

    cnt, last_val_acc = 0, 0
    last_train_acc = last_test_acc_val = last_conf_acc = last_causal_acc = 0
    best_val_loss = float('inf')
    model_parms = [deepcopy(g.state_dict()), deepcopy(att_net.state_dict())]

    for epoch in range(args.epoch):
        alpha_prime = args.alpha * (epoch ** 1.6)
        n_bw = 0
        all_causal_loss, all_conf_loss, all_env_loss = 0, 0, 0
        causal_edge_weights = torch.tensor([]).to(device)
        conf_edge_weights = torch.tensor([]).to(device)

        train_mode()
        for graph in train_loader:
            n_bw += 1
            graph = graph.to(device)
            (causal_x, causal_edge_index, causal_edge_attr, causal_edge_weight, causal_batch), \
                (conf_x, conf_edge_index, conf_edge_attr, conf_edge_weight, conf_batch), edge_score = att_net(graph)

            set_masks(causal_edge_weight, g)
            causal_rep = g.get_graph_rep(x=causal_x, edge_index=causal_edge_index, edge_attr=causal_edge_attr, batch=causal_batch)
            causal_out = g.get_causal_pred(causal_rep)
            clear_masks(g)
            set_masks(conf_edge_weight, g)
            conf_rep = g.get_graph_rep(x=conf_x, edge_index=conf_edge_index, edge_attr=conf_edge_attr, batch=conf_batch).detach()
            conf_out = g.get_conf_pred(conf_rep)
            clear_masks(g)
            causal_loss = criterion(causal_out, target_for(causal_out, graph))
            conf_loss = criterion(conf_out, target_for(conf_out, graph))

            env_loss = 0
            if args.reg:  # IRM environment regularization of DIR, unrelated to task='reg'
                env_loss = torch.tensor([]).to(device)
                for conf in conf_rep:
                    rep_out = g.get_comb_pred(causal_rep, conf)
                    env_loss = torch.cat([env_loss, criterion(rep_out, target_for(rep_out, graph)).unsqueeze(0)])
                causal_loss += alpha_prime * env_loss.mean()
                env_loss = alpha_prime * torch.var(env_loss * conf_rep.size(0))

            all_conf_loss += conf_loss
            all_causal_loss += causal_loss
            all_env_loss += env_loss
            causal_edge_weights = torch.cat([causal_edge_weights, causal_edge_weight])
            conf_edge_weights = torch.cat([conf_edge_weights, conf_edge_weight])

        all_env_loss /= n_bw
        all_causal_loss /= n_bw
        all_conf_loss /= n_bw
        all_loss = all_causal_loss + all_env_loss

        conf_opt.zero_grad()
        all_conf_loss.backward()
        conf_opt.step()

        optimizer.zero_grad()
        all_loss.backward()
        optimizer.step()

        val_mode()
        with torch.no_grad():
            train_acc = test_acc(train_loader)
            val_acc = test_acc(val_loader)
            test_acc_val = test_acc(test_loader)

            causal_acc, conf_acc = 0., 0.
            if args.task != 'reg':  # argmax-based accuracy doesn't apply to a continuous target
                for graph in test_loader:
                    graph = graph.to(device)
                    (causal_x, causal_edge_index, causal_edge_attr, causal_edge_weight, causal_batch), \
                        (conf_x, conf_edge_index, conf_edge_attr, conf_edge_weight, conf_batch), edge_score = att_net(graph)

                    set_masks(causal_edge_weight, g)
                    causal_out = g(x=causal_x, edge_index=causal_edge_index, edge_attr=causal_edge_attr, batch=causal_batch)
                    set_masks(conf_edge_weight, g)
                    conf_out = g(x=conf_x, edge_index=conf_edge_index, edge_attr=conf_edge_attr, batch=conf_batch)
                    clear_masks(g)
                    causal_acc += torch.sum(causal_out.argmax(-1).view(-1) == graph.y.view(-1)) / len(test_loader.dataset)
                    conf_acc += torch.sum(conf_out.argmax(-1).view(-1) == graph.y.view(-1)) / len(test_loader.dataset)

            logging.info("Epoch [{:3d}/{:d}]  all_loss:{:2.3f}=[XE:{:2.3f}  IL:{:2.6f}]  "
                        "Train_ACC:{:.3f} Test_ACC[{:.3f}  {:.3f}]  Val_ACC:{:.3f}  "
                        "stats[{:.3f}  {:.3f}]".format(
                    epoch, args.epoch, all_loss, all_causal_loss, all_env_loss,
                    train_acc, causal_acc, conf_acc, val_acc,
                    causal_edge_weights.mean(), conf_edge_weights.mean()))

            if epoch >= args.pretrain:
                if args.task == 'reg':
                    val_loss = test_loss(val_loader)
                    is_best = val_loss < best_val_loss
                else:
                    is_best = val_acc >= last_val_acc

                if not is_best:
                    cnt += 1
                else:
                    cnt = 0
                    if args.task == 'reg':
                        best_val_loss = val_loss
                    last_train_acc = train_acc
                    last_val_acc = val_acc
                    last_test_acc_val = test_acc_val
                    last_conf_acc = conf_acc
                    last_causal_acc = causal_acc
                    model_parms = [deepcopy(g.state_dict()), deepcopy(att_net.state_dict())]
            if cnt >= 5:
                logging.info("Early Stopping")
                break

    # score the best (is_best) checkpoint, not the last epoch
    g.load_state_dict(model_parms[0])
    att_net.load_state_dict(model_parms[1])
    val_mode()

    interp_auc = None
    zinc_interp_mean = zinc_interp_std = None
    with torch.no_grad():
        if has_ground_truth(args.dataset):
            interp_auc = interpretation_auc(att_net, test_loader, device, get_edge_importance, 'edge')
        final_test_loss = test_loss(test_loader) if args.task == 'reg' else None

        if is_zinc_dataset(args.dataset) and feature_map is not None:
            predictor = DIRPredictor(g, att_net)
            zinc_interp_mean, zinc_interp_std = zinc_interpretation_score(
                predictor, test, lambda model, batch: get_edge_importance(model.att_net, batch), 'edge',
                predict_fn, feature_map, device)

    return {
        'causal_acc': last_causal_acc,
        'conf_acc': last_conf_acc,
        'train_acc': last_train_acc,
        'val_acc': last_val_acc,
        'test_acc': last_test_acc_val,
        'val_loss': best_val_loss if args.task == 'reg' else None,
        'test_loss': final_test_loss,
        'interp_auc': interp_auc,
        'zinc_interp_mean': zinc_interp_mean,
        'zinc_interp_std': zinc_interp_std,
        'params': model_parms,
    }
