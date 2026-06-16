import argparse
import configparser
import os
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch_sparse import SparseTensor

from graph_reduction import reduce_graph_feature_adj
from models import AutoscaleModel as pre_model
from utils import (
    best_degree_heap_existed,
    construct_from_existed,
    construct_from_existed_co,
    delete_point_from_existed,
    dsp_dataset_auto,
    half_select_redundant_co,
    half_select_redundant_vanilla,
)


def main():
    cuda = True
    cuda_device = 6
    re_use = True
    inner_iter = 5
    outer_iter = 0
    tuning_iter = 10

    torch.set_num_threads(32)
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('--scale', default="normal",
                        choices=["tiny", "normal", "strong", "large", "larger", "super", "massive"],
                        help='the class for data generation')
    parser.add_argument('--type', default="gnm", choices=["gnm", "ba"])
    parser.add_argument('--cuda', default=-1, type=int)
    parser.add_argument('--layer', default=18, type=int)
    parser.add_argument('--data-path', default=None,
                        help='Directory containing prepared test files. Overrides --scale defaults.')
    parser.add_argument('--config', default='model.config',
                        help='Path to the model config file.')
    args = parser.parse_args()
    if args.cuda != -1:
        cuda_device = args.cuda
    cuda = args.cuda != -1 and torch.cuda.is_available()
    device = f'cuda:{cuda_device}' if cuda else 'cpu'
    if cuda:
        torch.cuda.set_device(cuda_device)

    # graph_kind = "gnm"
    # graph_kind = "ba"
    graph_kind = args.type
    start_idx = 0
    if args.data_path is not None:
        data_path = args.data_path
        train_graphs_num = 1
    elif args.scale == "tiny":
        data_path = os.path.join("data", "tiny", graph_kind)
        train_graphs_num = 20
    elif args.scale == "normal":
        data_path = os.path.join("data", "normal", graph_kind)
        start_idx = 190
        # start_idx = 0
        train_graphs_num = 10
    elif args.scale == "strong":
        data_path = os.path.join("data", "strong", graph_kind)
        if graph_kind == "gnm":
            train_graphs_num = 15
        elif graph_kind == "ba":
            train_graphs_num = 18
    elif args.scale == "large":
        data_path = os.path.join("data", "large", graph_kind)
        train_graphs_num = 5
    elif args.scale == "larger":
        data_path = os.path.join("data", "larger", graph_kind)
        train_graphs_num = 4
    elif args.scale == "super":
        data_path = os.path.join("data", "super", graph_kind)
        if graph_kind == "gnm":
            train_graphs_num = 4
        elif graph_kind == "ba":
            train_graphs_num = 3
            start_idx = 1
    elif args.scale == "massive":
        data_path = os.path.join("data", "massive", graph_kind)
        train_graphs_num = 1
    data_path = os.path.join(data_path, "")

    cf = configparser.ConfigParser()
    cf.read(args.config)
    if "model" not in cf:
        raise FileNotFoundError(f"Could not read model config from {args.config!r}")
    cf["model"]["save_path"] += ("_" + graph_kind)
    cf["model"]["save_path"] += "_v0"
    cf["model"]["save_path"] += "gcn_reinforce"
    cf["model"]["save_path"] += ("_layer_" + str(args.layer))

    # train_graphs_num = 1
    test_graphs_num = 0
    test = False
    others = False
    test_model = True

    if test:
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

    train_data_set = dsp_dataset_auto(data_path, train_graphs_num, start_idx=start_idx, force_reborn=True,
                                      # train_data_set = dsp_dataset_auto(data_path, train_graphs_num, start_idx=start_idx, force_reborn=True,
                                      norm=True, addtion_feature=True)  # 15
    # train_data_loader = DataLoader(train_data_set, shuffle=False)
    # test_data_set = dsp_dataset_auto(data_path, test_graphs_num, start_idx=train_graphs_num, force_reborn=True,
    #                                  norm=True)  # 15
    # test_data_loader = DataLoader(test_data_set, shuffle=False)
    t = time.perf_counter()
    print('Calculating buffer size...', end=' ', flush=True)
    # We reserve a much larger buffer size than what is actually needed for
    # training in order to perform efficient history accesses during inference.
    buffer_size = 0
    for test_loader in train_data_set:
        buffer_size = max(buffer_size, max([n_id.numel() for _, _, n_id, _, _ in test_loader]))
    # for test_loader in test_data_set:
    #     buffer_size = max(buffer_size, max([n_id.numel() for _, _, n_id, _, _ in test_loader]))
    print(f'Done! [{time.perf_counter() - t:.2f}s] -> {buffer_size}')

    print('Calculating max_num_nodes...', end=' ', flush=True)
    # We reserve a much larger buffer size than what is actually needed for
    # training in order to perform efficient history accesses during inference.

    t = time.perf_counter()
    max_num_nodes = max([0] + [test_loader.data.num_nodes for test_loader in train_data_set])
    # max_num_nodes = max(max_num_nodes, max([0] + [test_loader.data.num_nodes for test_loader in test_data_set]))
    print(f'Done! [{time.perf_counter() - t:.2f}s] -> {max_num_nodes}')
    print([test_loader.data.num_nodes for test_loader in train_data_set])
    # print([test_loader.data.num_nodes for test_loader in test_data_set], flush=True)

    # try:
    #     a = torch.empty(max_num_nodes, int(cf["model"]["hidden_dim"]), device=None, pin_memory=True)
    # finally:
    #     del a
    if test_model:
        GNF = pre_model(max_num_nodes, int(cf["model"]["hidden_dim"]), layer=args.layer, activation=F.tanh, pool_size=5,
                        buffer_size=buffer_size, device=None)
        if re_use and os.path.isfile(cf["model"]["save_path"] + "_best"):
            print(cf["model"]["save_path"] + "_best")
            GNF.load_state_dict(torch.load(cf["model"]["save_path"] + "_best", map_location=device))
        # GNF.load_state_dict(torch.load(cf["model"]["save_path"], map_location=device))
        if cuda:
            GNF = GNF.to(device)
        # optimizer = optim.Adam(GNF.parameters())
        # classification = nn.NLLLoss()
        # loss_curve = []
        # number_curve = []
        # train_number_curve = []
        # test_number_curve = []
        # best_record = np.inf
        # Test
        GNF.eval()
        epoch_num_without = 0
        epoch_num_node = 0
        iter_num = []
        time_cost = 0
        time_cost_regret = 0
        time_cost_redundant = 0
        local_num = 0
        time_cost_local = 0
        node_num_sum = 0
        for batch_idx, loader in enumerate(train_data_set):
            x = loader.data
            t = time.perf_counter()
            adj = SparseTensor(row=x.edge_index[0], col=x.edge_index[1],
                               sparse_sizes=(x.num_nodes, x.num_nodes)).cpu()
            fixed, deleted, addition_x = reduce_graph_feature_adj(adj, inf_print=False)

            G_R = GNF.mini_inference(loader)[:x.num_nodes]
            temp_answer = construct_from_existed(loader.data, G_R, GNF, fixed=fixed)

            iter_num.append(temp_answer.astype(bool).sum())
            min_num = temp_answer.astype(bool).sum()
            epoch_num_without += min_num
            time_cost += (time.perf_counter() - t)
            for h in range(tuning_iter):
                redundant_t_before = time.perf_counter()
                exclude = half_select_redundant_co(loader.data, G_R, GNF, temp_answer, fixed)
                temp_answer[exclude] = 0
                redundant_t_after = time.perf_counter()
                temp_answer = construct_from_existed(loader.data, G_R, GNF, fixed=temp_answer.astype(bool),
                                                     exclude=exclude)
                iter_num.append(temp_answer.astype(bool).sum())
                if temp_answer.astype(bool).sum() < min_num:
                    min_num = temp_answer.astype(bool).sum()
            epoch_num_node += min_num
            iter_num.append("cls")
            time_cost_regret += (time.perf_counter() - t)
            if tuning_iter > 0:
                time_cost_redundant += (redundant_t_after - redundant_t_before)
            # local_num += Score_Checking_local_search(loader.data, temp_answer.astype(bool), max_iter=50000).sum()
            # time_cost_local += (time.perf_counter() - t)
        if len(train_data_set) > 0:
            # print(f'Done! [{time.perf_counter() - t:.2f}s] in train_data_set')
            # save_pickle(temp_answer, "temp_answer_" + graph_kind + "_" + args.scale + ".pkl")
            print(
                f"Train Result without regret: {epoch_num_without / len(train_data_set)} from node: {epoch_num_node / len(train_data_set)}",
                flush=True)
            # print((np.array(iter_num).min(-1) / np.array(
            #     [loader.data.num_nodes for loader in train_data_set])).var())
            print(iter_num)
            # print(f"avg nodes num {node_num_sum / len(train_data_set)}")
            # print("local", local_num / len(train_data_set), time_cost_local)
            print(
                f"train set with time cost [{time_cost / len(train_data_set) :.2f}s] with regret [{time_cost_regret / len(train_data_set):.2f}s]",
                flush=True)
            print("time_cost_redundant:", time_cost_redundant / len(train_data_set))
        GNF.eval()

    if others:
        # epoch_num_edge = 0
        # epoch_num_node = 0
        # for batch_idx, (data, target, edge, edge_weight, ne_edge) in enumerate(train_data_loader):
        #     if cuda:
        #         data, target = data.cuda(), target.cuda()
        #     target = target.reshape((-1, 1))
        #     pre_answer = pre_path_search(data, GNF)
        #     answer = delect_point_path_search(data, pre_answer.detach().cpu().numpy())
        #     epoch_num_edge += answer.astype(np.bool_).sum()
        #
        #     pre_answer = predict(data, GNF)
        #     answer = delect_point_path_search(data, pre_answer.detach().cpu().numpy())
        #     epoch_num_node += answer.astype(np.bool_).sum()
        # print(
        #     f"Test Result from edge: {epoch_num_edge / len(train_data_loader)} from node: {epoch_num_node / len(train_data_loader)}")

        time_cost_degree = 0
        time_cost_greedy = 0
        time_cost_random = 0
        time_cost_reduction = 0
        epoch_num = 0
        random_num = 0
        best_degree_num = 0
        random_num_iter = 0
        best_degree_num_iter = 0

        local_num = 0
        time_cost_local = 0
        for batch_idx, loader in enumerate(train_data_set):
            nodes_num = loader.data.num_nodes
            data = loader.data
            adj = SparseTensor(row=data.edge_index[0], col=data.edge_index[1],
                               sparse_sizes=(nodes_num, nodes_num)).cpu()
            t = time.perf_counter()
            fixed, deleted, addition_x = reduce_graph_feature_adj(adj, inf_print=False)
            # degree = sparsesum(adj, dim=1).int().numpy()
            time_cost_reduction += (time.perf_counter() - t)

            t = time.perf_counter()
            # random_score = np.random.randn(nodes_num, nodes_num)
            random_answer = construct_from_existed_co(data, None, fixed=fixed, random=True)
            time_cost_random += (time.perf_counter() - t)
            # delect_point_path_search(data, random_seq)
            min_num = random_answer.sum()
            random_num += min_num
            for h in range(tuning_iter):
                exclude = half_select_redundant_vanilla(data, random_answer, fixed)
                random_answer[exclude] = 0
                random_answer = construct_from_existed_co(data, None, fixed=fixed,
                                                          existed_path=random_answer.astype(bool), exclude=exclude,
                                                          random=True)
                if random_answer.astype(bool).sum() < min_num:
                    min_num = random_answer.astype(bool).sum()
            random_num_iter += min_num

            t = time.perf_counter()
            temp_answer = best_degree_heap_existed(data, fixed=fixed)
            time_cost_greedy += (time.perf_counter() - t)
            min_num = temp_answer.sum()
            best_degree_num += min_num
            for h in range(tuning_iter):
                exclude = half_select_redundant_vanilla(data, temp_answer, fixed)
                # exclude = half_select_random(temp_answer)
                temp_answer[exclude] = 0
                temp_answer = best_degree_heap_existed(data, fixed=fixed,
                                                       existed_path=temp_answer.astype(bool))
                if temp_answer.astype(bool).sum() < min_num:
                    min_num = temp_answer.astype(bool).sum()
            best_degree_num_iter += min_num

            t = time.perf_counter()
            answer = delete_point_from_existed(loader.data, None, fixed)
            time_cost_degree += (time.perf_counter() - t)
            epoch_num += answer.astype(np.bool_).sum()

            # random_seq = np.arange(0, nodes_num)
            # np.random.shuffle(random_seq)
            # random_answer = delect_point_path_search(loader.data, random_seq)
            # random_num += random_answer.sum()

            # t = time.perf_counter()
            # best_degree_num += best_degree_heap(loader.data).sum()
            # time_cost_greedy += (time.perf_counter() - t)

            # t = time.perf_counter()
            # local_num += greedy_with_local(loader.data, max_iter=5e4).sum()
            # time_cost_local += (time.perf_counter() - t)
        # nohup python -m framework_autoscale.framework_test_double_loss_more > framework_autoscale/local_test_gnm_normal_1e6.log 2>&1 &
        # nohup python -m framework_autoscale.framework_test_double_loss_more > framework_autoscale/local_test_gnm_normal_5e6.log 2>&1 &
        # nohup python -m framework_autoscale.framework_test_double_loss_more > framework_autoscale/local_test_gnm_normal_1e7.log 2>&1 &
        # nohup python -m framework_autoscale.framework_test_double_loss_more > framework_autoscale/local_test_gnm_normal_5e7.log 2>&1 &
        # print(f'Done! [{time.perf_counter() - t:.2f}s] in train_data_set by greedy')
        print(
            f"Random : Degree : Best Degree= {random_num / len(train_data_set)} / {(time_cost_random + time_cost_reduction) / len(train_data_set)} "
            f": {epoch_num / len(train_data_set)} / {(time_cost_degree + time_cost_reduction) / len(train_data_set)}"
            f": {best_degree_num / len(train_data_set)} / {(time_cost_greedy + time_cost_reduction) / len(train_data_set)} ")
        print(
            f"Random iter: Best Degree iter= {random_num_iter / len(train_data_set)}  : {best_degree_num_iter / len(train_data_set)} ")
        # print(f"degree time cost [{time_cost_degree:.2f}s] greedy time cost [{time_cost_greedy:.2f}s]")
        # print("local", local_num / len(train_data_set), time_cost_local)
        if test:
            print(best_degree_num / len(train_data_set))
        # epoch_num = 0
        # random_num = 0
        # best_degree_num = 0
        # t = time.perf_counter()
        # for batch_idx, loader in enumerate(test_data_set):
        #     # nodes_num = loader.data.num_nodes
        #     # adj = {i: [] for i in range(nodes_num)}
        #     # for i, j in loader.data.edge_index.transpose(1, 0):
        #     #     i, j = i.item(), j.item()
        #     #     adj[i].append(j)
        #     # degree = np.array([len(j) for i, j in adj.items()])
        #     # answer = delect_point_path_search(loader.data, degree)
        #     # epoch_num += answer.astype(np.bool_).sum()
        #     # random_seq = np.arange(0, nodes_num)
        #     # np.random.shuffle(random_seq)
        #     # random_answer = delect_point_path_search(loader.data, random_seq)
        #     # random_num += random_answer.sum()
        #     best_degree_num += best_degree(loader.data).sum()
        # print(f'Done! [{time.perf_counter() - t:.2f}s] in test_data_set by greedy')
        # print(
        #     f"Random : Degree : Best Degree = {random_num / (len(test_data_set) + 1e-9)} : {epoch_num / (len(test_data_set) + 1e-9)} : {best_degree_num / (len(test_data_set) + 1e-9)} ")
        # print("optimal ", np.mean([y.sum().item() for y in train_data_set.Y]))
    # for name, parms in GNF.named_parameters():
    #     print('-->name:', name, '-->grad_requirs:',parms.requires_grad, \
    #      ' -->grad_value:',parms.grad)


if __name__ == '__main__':
    main()
