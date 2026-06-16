import argparse
import configparser
import os
import random

import numpy as np
import seaborn as sns
import torch
from matplotlib import pyplot as plt
from torch import nn, optim
from torch.nn import functional as F
from torch_geometric import nn as pyg_nn
from torch_geometric.loader import DataLoader
from torch_sparse import SparseTensor

from graph_reduction import reduce_graph2
from models import TrainingModel as pre_model
from utils import (
    best_degree,
    best_degree_from_existed,
    construct_from_existed_co as construct_from_existed,
    dsp_dataset,
    half_select_random,
    half_select_redundant_co,
    half_select_redundant_vanilla,
    train_delete_point_from_existed as delete_point_from_existed,
)


def main():
    cuda = True
    cuda_device = 4
    inner_iter = 5
    outer_iter = 40
    tuning_iter = 4
    node_sampling = None
    positive_sampling = 10000
    negative_sampling = 10000
    per_negative_sampling = 64
    s_negative_sampling = 100

    # torch.cuda.set_device(cuda_device)
    torch.set_num_threads(64)
    # torch.multiprocessing.set_start_method("spawn")
    # multiprocessing.set_start_method("spawn")

    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('--layer', default=18, type=int)
    parser.add_argument('--cuda', default=-1, type=int)
    parser.add_argument('--type', default="gnm", choices=["gnm", "ba"])
    parser.add_argument('--data-path', default=None,
                        help='Directory containing prepared training files. Defaults to data/normal/<type>/')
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
    data_path = args.data_path or os.path.join("data", "normal", graph_kind)
    data_path = os.path.join(data_path, "")
    cf = configparser.ConfigParser()
    cf.read(args.config)
    if "model" not in cf:
        raise FileNotFoundError(f"Could not read model config from {args.config!r}")
    cf["model"]["save_path"] += ("_" + graph_kind)
    cf["model"]["save_path"] += "_v0"
    cf["model"]["save_path"] += "gcn_reinforce"
    cf["model"]["save_path"] += ("_layer_" + str(args.layer))
    save_dir = os.path.dirname(cf["model"]["save_path"])
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    re_use = False
    save = True
    visual = False
    train_graphs_num = 190

    train_data_set = dsp_dataset(data_path, train_graphs_num, 0, norm=True)  # 15
    train_data_loader = DataLoader(train_data_set, shuffle=False)
    test_data_set = dsp_dataset(data_path, 10, train_graphs_num, norm=True)  # 15
    test_data_loader = DataLoader(test_data_set, shuffle=False)
    GNF = pre_model(int(cf["model"]["hidden_dim"]), conv=pyg_nn.GCNConv, layer=args.layer)
    # ) GNN_=pyg_nn.GATConv) GNN_=pyg_nn.GATv2Conv)
    if re_use and os.path.isfile(cf["model"]["save_path"] + "_best"):
        GNF.load_state_dict(torch.load(cf["model"]["save_path"] + "_best", map_location=device))

    if cuda:
        GNF = GNF.cuda()
    optimizer = optim.Adam(GNF.parameters(), lr=5e-3)
    classification = nn.NLLLoss(reduce=False)
    regression = nn.MSELoss(reduce=False)
    loss_curve = []
    number_curve = []
    train_number_curve = []
    test_number_curve = []
    best_record = np.inf
    best_first_list = np.ones(train_graphs_num) * 1000
    reinforce_weight = 1
    additional_cons = [torch.Tensor(0)] * train_graphs_num
    for j in range(outer_iter):
        # GNF
        GNF.train()
        if j == 0:
            for batch_idx, (data, target, edge, edge_weight, ne_edge, fixed) in enumerate(train_data_loader):
                nodes_num = data.num_nodes
                fixed = fixed.squeeze().numpy().astype(bool)
                if cuda:
                    data = data.cuda()
                G_R = GNF(data)
                pre_co_graph = GNF.pre_co_graph(G_R, softmax=False).cpu().detach().numpy()
                temp_answer, addition = construct_from_existed(data, pre_co_graph, fixed=fixed, addition=True)
                start_num = temp_answer.astype(bool).sum()
                best_first_list[batch_idx] = start_num

                addition_idx = torch.Tensor(np.where(addition == True)[0])
                temp_idx = torch.Tensor(np.where(temp_answer == True)[0])
                idx1 = torch.randint(low=0, high=len(addition_idx), size=(positive_sampling,))
                idx2 = torch.randint(low=0, high=len(temp_idx), size=(positive_sampling,))
                addition_idx = torch.index_select(addition_idx, dim=0, index=idx1)
                temp_idx = torch.index_select(temp_idx, dim=0, index=idx2)
                additional_edge = torch.vstack([addition_idx, temp_idx]).long()
                additional_cons[batch_idx] = additional_edge
        for i in range(inner_iter):
            epoch_loss = 0
            for batch_idx, (data, target, edge, edge_weight, ne_edge, fixed) in enumerate(train_data_loader):
                nodes_num = data.num_nodes
                fixed = fixed.squeeze().numpy().astype(bool)
                target, edge, edge_weight, ne_edge = target.reshape(
                    (-1, 1)), edge.squeeze(), edge_weight.squeeze(), ne_edge.squeeze()
                adj = SparseTensor(row=edge[0], col=edge[1], sparse_sizes=(nodes_num, nodes_num),
                                   value=edge_weight).to_dense()

                if cuda:
                    adj = adj.cuda()
                    # additional_edge = additional_edge.cuda()

                # row_egde_index = data.edge_index.numpy()
                # G = nx.Graph()
                # G.add_edges_from([(row_egde_index[0, i], row_egde_index[1, i]) for i in range(len(row_egde_index[0]))])
                #
                # path_graph = dict(nx.shortest_path_length(G))
                # path_matirx = torch.ones((nodes_num, nodes_num)) * -1
                # for u in range(nodes_num):
                #     path_matirx[u][u] = 0
                # for u in G.nodes():
                #     for v in path_graph[u].keys():
                #         path_matirx[u][v] = path_graph[u][v]

                # pathgraph[u][v]
                # for u in weight_graph.nodes() for v in pathgraph[u].keys()

                # sampling
                if node_sampling is not None:
                    node_index = torch.LongTensor(random.sample(range(len(target)), node_sampling))
                    if cuda:
                        node_index = node_index.cuda()
                index = torch.LongTensor(random.sample(range(edge.shape[-1]), positive_sampling))
                edge = torch.index_select(edge, 1, index)
                edge_weight_mean = torch.mean(edge_weight)
                edge_weight = torch.index_select(edge_weight, 0, index)
                index = torch.LongTensor(random.sample(range(ne_edge.shape[-1]), negative_sampling))
                ne_edge = torch.index_select(ne_edge, 1, index)
                if cuda:
                    data, target, edge, edge_weight, ne_edge = data.cuda(), target.cuda(), edge.cuda(), edge_weight.cuda(), ne_edge.cuda()
                    # path_matirx = path_matirx.cuda()
                optimizer.zero_grad()

                # noising
                # data.x = data.x + torch.randn_like(data.x) / 10

                G_R = GNF(data)
                positive_edge_pro = GNF.decode_edge(G_R, edge)
                negative_edge_pro = GNF.decode_edge(G_R, ne_edge)
                positive_edge_pro = F.log_softmax(positive_edge_pro, dim=-1)
                negative_edge_pro = F.log_softmax(negative_edge_pro, dim=-1)

                pre_co_graph = GNF.pre_co_graph(G_R, softmax=False).cpu().detach().numpy()
                temp_answer, addition = construct_from_existed(data, pre_co_graph, fixed=fixed, addition=True,
                                                               greedy_weight=0)
                start_num = temp_answer.astype(bool).sum()

                # torch.cuda.empty_cache()
                # pool = Pool(processes=32)
                # result_list = []
                # for i in range(32):
                #     # construct_from_existed(G, co_graph, fixed=None, existed_path=None, exclude=None, addition=False)
                #     # p = Process(target=construct_from_existed, args=(
                #     #     data, pre_co_graph + 0.1 * np.random.rand(pre_co_graph.shape), fixed, None, None, True,))
                #     result_list.append(pool.apply_async(construct_from_existed, (
                #         data.cpu(), pre_co_graph + 0.01 * np.random.rand(*pre_co_graph.shape), fixed, None, None,
                #         True,)))
                # pool.close()
                # pool.join()
                # result_list = [p.get() for p in result_list]
                # start_num_list = [p[0].astype(bool).sum() for p in result_list]
                # start_num = np.min(start_num_list)
                # start_num_idx = np.argmin(start_num_list)
                # temp_answer = result_list[start_num_idx][0]
                # addition = result_list[start_num_idx][1]

                # reward = start_num - best_first_list[batch_idx]
                if start_num < best_first_list[batch_idx]:
                    best_first_list[batch_idx] = (start_num + best_first_list[batch_idx]) / 2
                    addition_idx = torch.Tensor(np.where(addition == True)[0])
                    temp_idx = torch.Tensor(np.where(temp_answer == True)[0])
                    idx1 = torch.randint(low=0, high=len(addition_idx), size=(positive_sampling,))
                    idx2 = torch.randint(low=0, high=len(temp_idx), size=(positive_sampling,))
                    addition_idx = torch.index_select(addition_idx, dim=0, index=idx1)
                    temp_idx = torch.index_select(temp_idx, dim=0, index=idx2)
                    additional_edge = torch.vstack([addition_idx, temp_idx]).long()

                    additional_cons[batch_idx] = additional_edge

                    min_num = start_num
                    for h in range(tuning_iter):
                        exclude = half_select_redundant_co(data, pre_co_graph, temp_answer, fixed)
                        temp_answer[exclude] = 0
                        temp_answer, addition = construct_from_existed(data, pre_co_graph,
                                                                       fixed=temp_answer.astype(bool),
                                                                       exclude=exclude, addition=True, greedy_weight=0)
                        cur_num = temp_answer.astype(bool).sum()
                        if cur_num < min_num:
                            min_num = cur_num
                            addition_idx = torch.Tensor(np.where(addition == True)[0])
                            temp_idx = torch.Tensor(np.where(temp_answer == True)[0])
                            idx1 = torch.randint(low=0, high=len(addition_idx), size=(positive_sampling,))
                            idx2 = torch.randint(low=0, high=len(temp_idx), size=(positive_sampling,))
                            addition_idx = torch.index_select(addition_idx, dim=0, index=idx1)
                            temp_idx = torch.index_select(temp_idx, dim=0, index=idx2)
                            additional_edge = torch.hstack(
                                [additional_edge, torch.vstack([addition_idx, temp_idx]).long()])
                        # pre_num = cur_num
                        # if temp_answer.astype(bool).sum() < start_num:
                        #     start_num = temp_answer.astype(bool).sum()
                        #     addition = temp_answer & (~fixed)
                else:
                    additional_edge = additional_cons[batch_idx]
                    # loss_1 = (F.nll_loss(torch.vstack([positive_edge_pro, negative_edge_pro]),
                    #                      torch.hstack(
                    #                          [torch.ones(positive_sampling, device=positive_edge_pro.device).long(),
                    #                           torch.zeros(negative_sampling, device=positive_edge_pro.device).long()]),
                    #                      reduce=False) * torch.hstack([edge_weight / edge_weight_mean,
                    #                                                    torch.ones(negative_sampling,
                    #                                                               device=positive_edge_pro.device)])).mean()
                if cuda:
                    additional_edge = additional_edge.cuda()
                additional_edge_pro = GNF.decode_edge(G_R, additional_edge)
                additional_edge_pro = F.log_softmax(additional_edge_pro, dim=-1)
                loss_1 = (F.nll_loss(torch.vstack([additional_edge_pro, positive_edge_pro, negative_edge_pro]),
                                     torch.hstack(
                                         [torch.ones(len(additional_edge_pro),
                                                     device=additional_edge_pro.device).long(),
                                          torch.ones(positive_sampling, device=positive_edge_pro.device).long(),
                                          torch.zeros(negative_sampling, device=positive_edge_pro.device).long()]),
                                     reduce=False) * torch.hstack(
                    [torch.ones(len(additional_edge_pro), device=additional_edge_pro.device).long(),
                     edge_weight / edge_weight_mean,
                     torch.ones(negative_sampling,
                                device=positive_edge_pro.device)])).mean()
                # idx1 = torch.randint(low=0, high=positive_sampling, size=(positive_sampling * 2,))
                # idx2 = torch.randint(low=0, high=positive_sampling, size=(positive_sampling * 2,))
                # if cuda:
                #     idx1, idx2 = idx1.cuda(), idx2.cuda()
                # pairwise_target = torch.index_select(edge_weight, dim=0, index=idx1) - torch.index_select(
                #     edge_weight, dim=0, index=idx2)
                # pairwise_target = pairwise_target.sign()
                # loss_2 = F.margin_ranking_loss(input1=torch.index_select(positive_edge_pro, dim=0, index=idx1)[:, 1],
                #                                input2=torch.index_select(positive_edge_pro, dim=0, index=idx2)[:, 1],
                #                                target=target, margin=0.2)
                # loss = loss_1 + loss_2
                loss = loss_1

                # # pre_co_graph_raw = GNF.pre_co_graph(G_R, softmax=False)
                # # pre_co_graph = F.log_softmax(pre_co_graph_raw, dim=-1)[:, :, 1].cpu().detach().numpy()
                # pre_co_graph_raw = GNF.pre_co_graph(G_R)
                # pre_co_graph = pre_co_graph_raw.cpu().detach().numpy()
                # # pre_co_graph = GNF.pre_co_graph(G_R).cpu().detach().numpy()
                # temp_answer, addition = construct_from_existed(data, pre_co_graph, fixed=fixed, addition=True)
                #
                # pre_num = temp_answer.astype(bool).sum()
                # start_num = pre_num
                # reward_1 = start_num - best_first_list[batch_idx] - 1
                #
                # if start_num < best_first_list[batch_idx]:
                #     best_first_list[batch_idx] = start_num
                # loss += np.sign(reward_1) * reinforce_weight * pre_co_graph_raw[addition][:, fixed].mean()
                # # loss = reward_1 * (loss_1 - (1 + j / outer_iter) * reinforce_weight * pre_co_graph[addition][:,
                # #                                                                       temp_answer].mean())
                # # loss = reward_1 * (1 + j / outer_iter) * reinforce_weight * pre_co_graph[addition][:,
                # #                                                             temp_answer].mean()
                # # loss = reward_1 * 10 * reinforce_weight * pre_co_graph[addition].mean()
                # # loss += reinforce_weight * F.cross_entropy(pre_co_graph_raw[addition], (adj[addition] > 0).long())
                #
                # for h in range(tuning_iter):
                #     exclude = half_select_redundant_co(data, pre_co_graph, temp_answer, fixed)
                #     temp_answer[exclude] = 0
                #     temp_answer, addition = construct_from_existed(data, pre_co_graph, fixed=temp_answer.astype(bool),
                #                                                    exclude=exclude, addition=True)
                #     cur_num = temp_answer.astype(bool).sum()
                #     loss += np.sign(cur_num - pre_num) * reinforce_weight * pre_co_graph_raw[addition][:,
                #                                                             fixed].mean()
                #     loss += np.sign(pre_num - cur_num) * reinforce_weight * pre_co_graph_raw[exclude][:,
                #                                                             fixed].mean()
                #     pre_num = cur_num
                #
                #     # loss += (1 + j / outer_iter) * reinforce_weight * (cur_num - pre_num) * pre_co_graph[addition][:,
                #     #                                                                         temp_answer].mean()
                #     # loss += reinforce_weight * (cur_num - pre_num) * pre_co_graph[addition].mean()
                #     # loss += reinforce_weight * F.cross_entropy(pre_co_graph_raw[addition], (adj[addition] > 0).long())

                # loss = F.l1_loss(torch.hstack([positive_edge_pro, negative_edge_pro]), torch.hstack(
                #     [edge_weight, torch.zeros(negative_sampling, device=positive_edge_pro.device)]))

                # negative_edge_set = torch.randint(0, negative_sampling, (positive_sampling, per_negative_sampling),
                #                                   device=positive_edge_pro.device)
                # negative_edge_set = negative_edge_pro[negative_edge_set]
                # negative_p_edge_set = torch.randint(0, positive_sampling, (positive_sampling, per_negative_sampling),
                #                                     device=positive_edge_pro.device)
                # negative_p_edge_set = positive_edge_pro[negative_p_edge_set]
                # loss = -(edge_weight * torch.log(-classification(
                #     torch.softmax(
                #         torch.hstack([positive_edge_pro.unsqueeze(-1), negative_p_edge_set, negative_edge_set]),
                #         -1),
                #     torch.zeros(positive_sampling, device=positive_edge_pro.device).long()).reshape(
                #     -1) + 1e-8)).mean() * nodes_num
                loss.backward()
                epoch_loss += loss.cpu().item()
                optimizer.step()
            loss_curve.append(epoch_loss / len(train_data_loader))

        # Test
        GNF.eval()

        epoch_num_edge = 0
        epoch_num_node = 0
        iter_num = []
        for batch_idx, (data, target, edge, edge_weight, ne_edge, fixed) in enumerate(test_data_loader):
            nodes_num = data.num_nodes

            # row_egde_index = data.edge_index.numpy()
            # G = nx.Graph()
            # G.add_edges_from([(row_egde_index[0, i], row_egde_index[1, i]) for i in range(len(row_egde_index[0]))])
            #
            # path_graph = dict(nx.shortest_path_length(G))
            # path_matirx = torch.ones((nodes_num, nodes_num)) * -1
            # for u in range(nodes_num):
            #     path_matirx[u][u] = 0
            # for u in G.nodes():
            #     for v in path_graph[u].keys():
            #         path_matirx[u][v] = path_graph[u][v]

            # adj = {i: set() for i in range(nodes_num)}
            # for k, m in zip(data.edge_index[0], data.edge_index[1]):
            #     k = k.item()
            #     m = m.item()
            #     adj[k].add(m)
            #     adj[m].add(k)
            # adj = {key: list(value) for key, value in adj.items()}
            # # fixed, deleted, Node_Neibors=reduce_graph2(adj)
            # fixed, deleted, _ = reduce_graph2(adj, inf_print=False)
            fixed = fixed.squeeze().numpy().astype(bool)

            if cuda:
                data = data.cuda()
                # path_matirx = path_matirx.cuda()

            G_R = GNF(data)
            node_y = None
            pre_co_graph = GNF.pre_co_graph(G_R, softmax=False).cpu().detach().numpy()
            temp_answer = construct_from_existed(data, pre_co_graph, fixed=fixed)

            iter_num.append(temp_answer.astype(bool).sum())
            min_num = temp_answer.astype(bool).sum()
            epoch_num_edge += min_num
            for h in range(tuning_iter):
                exclude = half_select_redundant_co(data, pre_co_graph, temp_answer, fixed)
                temp_answer[exclude] = 0
                temp_answer = construct_from_existed(data, pre_co_graph, fixed=temp_answer.astype(bool),
                                                     exclude=exclude)
                iter_num.append(temp_answer.astype(bool).sum())
                if temp_answer.astype(bool).sum() < min_num:
                    min_num = temp_answer.astype(bool).sum()
            epoch_num_node += min_num
            iter_num.append("cls")
            # if visual and batch_idx == 0 and j % 2 == 0:
            #     edge, edge_weight = edge.squeeze(), edge_weight.squeeze()
            #     sns.set(rc={'figure.figsize': (20, 10)})
            #     fig, axes = plt.subplots(1, 2)
            #     co_graph = to_dense_adj(edge_index=edge, edge_attr=edge_weight)[0]
            #     pre_co_graph = GNF.pre_co_graph(G_R).cpu().detach()
            #     print(pre_co_graph[:20, :20])
            #     sns.heatmap(co_graph[:20, :20], cmap="YlGnBu", square=True, ax=axes[0])
            #     sns.heatmap(pre_co_graph[:20, :20], cmap="YlGnBu", square=True, ax=axes[1])
            #     plt.show()
        print(
            f"outIter: {j} Test Result from edge: {epoch_num_edge / len(test_data_loader)} from node: {epoch_num_node / len(test_data_loader)}",
            flush=True)
        test_number_curve.append(epoch_num_node / len(test_data_loader))
        print(iter_num)

        if epoch_num_node / len(test_data_loader) < best_record:
            best_record = epoch_num_node / len(test_data_loader)
            if save:
                torch.save(GNF.state_dict(), cf["model"]["save_path"] + "_best")
    sns.set(rc={'figure.figsize': (14, 8)})
    fig, axes = plt.subplots(1, 2)
    axes[0].plot(loss_curve, label="loss")
    axes[0].legend()
    axes[1].plot(number_curve, label="number")
    axes[1].legend()
    plt.show()

    sns.set(rc={'figure.figsize': (8, 8)})
    plt.plot(train_number_curve, label="train")
    plt.plot(test_number_curve, label="test")
    plt.legend()
    plt.show()
    if save:
        torch.save(GNF.state_dict(), cf["model"]["save_path"])

    others = True
    if others:
        GNF.eval()
        # pre_co_graph_list = []
        # for batch_idx, (data, target, edge, edge_weight, ne_edge, fixed) in enumerate(train_data_loader):
        #     nodes_num = data.num_nodes
        #
        #     row_egde_index = data.edge_index.numpy()
        #     G = nx.Graph()
        #     G.add_edges_from([(row_egde_index[0, i], row_egde_index[1, i]) for i in range(len(row_egde_index[0]))])
        #
        #     path_graph = dict(nx.shortest_path_length(G))
        #     path_matirx = np.ones((nodes_num, nodes_num)) * -1
        #     for u in range(nodes_num):
        #         path_matirx[u][u] = 0
        #     for u in G.nodes():
        #         for v in path_graph[u].keys():
        #             path_matirx[u][v] = path_graph[u][v]
        #     if cuda:
        #         data = data.cuda()
        #     G_R = GNF(data)
        #     pre_co_graph = GNF.pre_co_graph(G_R, path_graph).cpu().detach().numpy()
        #     pre_co_graph_list.append(pre_co_graph)
        # save_pickle(pre_co_graph_list, "./framework_2024/predicted_gcn.pkl")

        epoch_num = 0
        target_num = 0
        random_num = 0
        random_num_iter = 0
        epoch_num_node = 0
        epoch_num_node_construct = 0
        iter_num = []
        best_degree_num = 0
        best_degree_num_iter = 0
        best_delete_num = 0
        for batch_idx, (data, target, edge, edge_weight, ne_edge, fixed) in enumerate(test_data_loader):
            nodes_num = data.num_nodes

            adj = {i: set() for i in range(nodes_num)}
            for k, m in zip(data.edge_index[0], data.edge_index[1]):
                k = k.item()
                m = m.item()
                adj[k].add(m)
                adj[m].add(k)
            adj = {key: list(value) for key, value in adj.items()}
            # fixed, deleted, Node_Neibors=reduce_graph2(adj)
            fixed, deleted, _ = reduce_graph2(adj, inf_print=False)

            edge, edge_weight = edge.squeeze(), edge_weight.squeeze()
            edge, edge_weight = edge.numpy(), edge_weight.numpy()
            adj = {i: [] for i in range(nodes_num)}
            for i, j in data.edge_index.transpose(1, 0):
                i, j = i.item(), j.item()
                adj[i].append(j)
            degree = np.array([len(j) for i, j in adj.items()])

            temp_answer = np.zeros(nodes_num)
            answer = delete_point_from_existed(data, degree.astype(float),
                                               temp_answer.astype(bool), fixed=fixed, deleted=deleted)
            # delect_point_path_search(data, degree)
            epoch_num += answer.astype(np.bool_).sum()
            target_num += target.sum()

            # random_seq = np.arange(0, nodes_num)
            # np.random.shuffle(random_seq)
            # random_answer = delete_point_from_existed(data, random_seq.astype(float),
            #                                           temp_answer.astype(bool), fixed=fixed, deleted=deleted)
            random_score = np.random.randn(nodes_num, nodes_num)
            random_answer = construct_from_existed(data, random_score, fixed=fixed)
            # delect_point_path_search(data, random_seq)
            min_num = random_answer.sum()
            random_num += min_num
            for h in range(tuning_iter):
                exclude = half_select_redundant_co(data, random_score, random_answer, fixed)
                random_answer[exclude] = 0
                random_answer = construct_from_existed(data, random_score, fixed=fixed,
                                                       existed_path=random_answer.astype(bool), exclude=exclude)
                if random_answer.astype(bool).sum() < min_num:
                    min_num = random_answer.astype(bool).sum()
            random_num_iter += min_num

            temp_answer = best_degree(data, fixed=fixed)
            min_num = temp_answer.sum()
            best_degree_num += min_num
            for h in range(tuning_iter):
                exclude = half_select_redundant_vanilla(data, temp_answer, fixed)
                # exclude = half_select_random(temp_answer)
                temp_answer[exclude] = 0
                temp_answer = best_degree_from_existed(data, fixed=fixed,
                                                       existed_path=temp_answer.astype(bool), exclude=exclude)
                if temp_answer.astype(bool).sum() < min_num:
                    min_num = temp_answer.astype(bool).sum()
            best_degree_num_iter += min_num

            # best_delete_num += delete_point_from_existed(data, target.reshape(-1).numpy(),
            #                                              temp_answer.astype(bool), fixed=fixed, deleted=deleted)
            # delect_point_path_search(data, target.reshape(-1).numpy()).sum()
            # temp_answer = delect_point_path_search(data, target.reshape(-1).numpy())
            temp_answer = np.zeros(nodes_num)
            temp_answer = delete_point_from_existed(data, target.reshape(-1).numpy(),
                                                    temp_answer.astype(bool), fixed=fixed, deleted=deleted)
            best_delete_num += temp_answer.astype(bool).sum()

            min_num = temp_answer.astype(bool).sum()
            for h in range(tuning_iter):
                # temp_answer[half_select_random_v0(target.reshape(-1).numpy(), temp_answer)] = 0
                temp_answer[half_select_random(temp_answer)] = 0
                # temp_answer[half_select(target.reshape(-1).numpy(), temp_answer)] = 0

                # score = GNF.node2score(G_R, torch.Tensor(temp_answer).bool().cuda()).reshape(-1)
                # score_ = score.detach().cpu().numpy()
                score_ = np.zeros(nodes_num)
                for i in range(len(edge_weight)):
                    if temp_answer[edge[1, i]] == 1:
                        score_[edge[0, i]] = max(edge_weight[i], score_[edge[0, i]])
                temp_answer = delete_point_from_existed(data, score_, temp_answer.astype(bool), fixed=fixed,
                                                        deleted=deleted)
                if temp_answer.astype(bool).sum() < min_num:
                    min_num = temp_answer.astype(bool).sum()
            epoch_num_node += min_num

            score = np.zeros((nodes_num, nodes_num))
            score[edge[0], edge[1]] = edge_weight
            temp_answer = construct_from_existed(data, score, fixed=fixed)
            iter_num.append(temp_answer.astype(bool).sum())
            min_num = temp_answer.astype(bool).sum()
            for h in range(tuning_iter):
                # temp_answer[half_select_random(temp_answer)] = 0
                exclude = half_select_redundant_co(data, score, temp_answer, fixed)
                temp_answer[exclude] = 0
                temp_answer = construct_from_existed(data, score, fixed=fixed,
                                                     existed_path=temp_answer.astype(bool), exclude=exclude)
                iter_num.append(temp_answer.astype(bool).sum())
                if temp_answer.astype(bool).sum() < min_num:
                    min_num = temp_answer.astype(bool).sum()
            iter_num.append("cls")
            epoch_num_node_construct += min_num

        print(
            f"Random : Degree : Best Degree : Optimal : Best Delete = {random_num / len(test_data_loader)} * {random_num_iter / len(test_data_loader)} : {epoch_num / len(test_data_loader)} : {best_degree_num / len(test_data_loader)} * {best_degree_num_iter / len(test_data_loader)} : {target_num / len(test_data_loader)} : {best_delete_num / len(test_data_loader)}")
        print("approximate optimal ", epoch_num_node / len(test_data_loader))
        print("approximate optimal construct", epoch_num_node_construct / len(test_data_loader))
        print(iter_num)
        print("optimal ", np.mean([y.sum().item() for y in test_data_set.Y]))
    # for name, parms in GNF.named_parameters():
    #     print('-->name:', name, '-->grad_requirs:',parms.requires_grad, \
    #      ' -->grad_value:',parms.grad)


if __name__ == '__main__':
    main()
