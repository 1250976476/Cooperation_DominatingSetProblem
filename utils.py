import os
import pickle as pk
import random
from queue import Empty
from typing import Optional

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from torch.nn.init import kaiming_uniform_, xavier_uniform_
from torch.utils.data import Dataset
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils.convert import from_networkx
from torch_geometric_autoscale import EvalSubgraphLoader, metis, permute
from torch_sparse import SparseTensor, sum as sparsesum

from graph_reduction import reduce_graph_feature_adj


class MaxHeap:
    def __init__(self, array=None, cmp=None, ini=True):
        # 如果提供了初始数组，使用 Floyd 的建堆方法
        self.data = array if array else []

        def base_cmp(itm1, itm2):
            return itm1 - itm2

        if cmp is None:
            cmp = base_cmp
        self.cmp = cmp

        if array and ini:
            self._heapify()

    def _heapify(self):
        # Floyd 建堆：从最后一个非叶子节点开始向上调整
        n = len(self.data)
        for i in range((n - 2) // 2, -1, -1):
            self._shiftDown(i)

    def push(self, value):
        # 插入元素并向上调整
        self.data.append(value)
        self._shiftUp(len(self.data) - 1)

    def pop(self):
        if not self.data:
            raise IndexError("pop from empty heap")
        # 交换堆顶和最后一个元素
        self._swap(0, len(self.data) - 1)
        # 弹出最大值（堆顶元素）
        max_value = self.data.pop()
        # 调整新的堆顶
        self._shiftDown(0)
        return max_value

    def top(self):
        if not self.data:
            raise IndexError("top from empty heap")
        return self.data[0]

    def _shiftUp(self, index):
        while index > 0:
            parent = (index - 1) // 2
            if self.cmp(self.data[index], self.data[parent]) > 0:
                self._swap(index, parent)
                index = parent
            else:
                break

    def _shiftDown(self, index):
        n = len(self.data)
        while True:
            left = 2 * index + 1
            right = 2 * index + 2
            largest = index

            if left < n and self.cmp(self.data[left], self.data[largest]) > 0:
                largest = left
            if right < n and self.cmp(self.data[right], self.data[largest]) > 0:
                largest = right

            if largest != index:
                self._swap(index, largest)
                index = largest
            else:
                break

    def _swap(self, i, j):
        self.data[i], self.data[j] = self.data[j], self.data[i]
        self.data[i][-1], self.data[j][-1] = self.data[j][-1], self.data[i][-1]

    # def get_max_n(self, n):
    #     # 获取最大 n 个元素
    #     result = []
    #     temp_heap = MaxHeap(self.data[:], cmp=self.cmp, ini=False)  # 创建堆的副本以保持原堆不变
    #     for _ in range(min(n, len(self.data))):
    #         result.append(temp_heap.pop())
    #     return result

    def __len__(self):
        return len(self.data)

def feature_normalize(data: torch.Tensor):
    mu = torch.mean(data, dim=0)
    std = torch.std(data, dim=0)
    return (data - mu) / (std + 1e-8)

def load_pickle(filename):
    try:
        p = open(filename, 'rb')
    except IOError:
        print("Pickle file cannot be opened.")
        # raise IOError
        return None
    try:
        picklelicious = pk.load(p)
    except ValueError:
        print('load_pickle failed once, trying again')
        p.close()
        p = open(filename, 'rb')
        picklelicious = pk.load(p)

    p.close()
    return picklelicious

def save_pickle(data_object, filename):
    pickle_file = open(filename, 'wb')
    pk.dump(data_object, pickle_file)
    pickle_file.close()

try:
    from ortools.linear_solver import pywraplp
    from ortools.sat.python import cp_model
except Exception:  # pragma: no cover - optional for preprocessing labels
    pywraplp = None
    cp_model = None


def solve_md(adj, method=None, additional=None, print_temp=True):
    if cp_model is None:
        raise ImportError("ortools is required for exact label preprocessing")
    if additional is None:
        additional = []
    model = cp_model.CpModel()
    nodes = sorted({node for row in adj for node in row})
    x = {node: model.NewBoolVar(f"x_{node}") for node in nodes}
    for row in adj:
        model.Add(sum(x[node] for node in row) >= 1)
    for node in additional:
        model.Add(x[node] == 1)
    model.Minimize(sum(x.values()))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 60
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("No dominating set solution found")
    answer = np.array([int(solver.Value(x[node])) for node in nodes])
    return solver.ObjectiveValue(), nodes, answer


class MLP(nn.Module):
    # define model elements
    def __init__(self, n_inputs, n_hidden, n_output):
        super(MLP, self).__init__()
        # input to first hidden layer
        self.hidden1 = nn.Linear(n_inputs, n_hidden * 2)
        kaiming_uniform_(self.hidden1.weight, nonlinearity='relu')
        self.act1 = nn.Tanh()
        # second hidden layer
        self.hidden2 = nn.Linear(n_hidden * 2, n_hidden)
        kaiming_uniform_(self.hidden2.weight, nonlinearity='relu')
        self.act2 = nn.Tanh()
        # third hidden layer and output
        self.hidden3 = nn.Linear(n_hidden, n_output)
        xavier_uniform_(self.hidden3.weight)
        self.act3 = nn.Tanh()

    # forward propagate input
    def forward(self, X):
        # input to first hidden layer
        X = self.hidden1(X)
        X = self.act1(X)
        # second hidden layer
        X = self.hidden2(X)
        X = self.act2(X)
        # third hidden layer and output
        X = self.hidden3(X)
        X = self.act3(X)
        return X

def regret_global(G):
    nodes_num = G.num_nodes
    global_regret_label = torch.zeros(nodes_num)
    adj = {i: [] for i in range(nodes_num)}
    for i, j in G.edge_index.transpose(1, 0):
        i, j = i.item(), j.item()
        adj[i].append(j)

    a = [[k] + list(v) for k, v in adj.items()]

    for i in range(nodes_num):
        temp_sol = solve_md(a, additional=[i], print_temp=False)
        global_regret_label[i] = np.sum(temp_sol[2])
    return global_regret_label

def strong_label(G, method=None):
    nodes_num = G.num_nodes
    global_strong_label = []
    adj = {i: [] for i in range(nodes_num)}
    for i, j in G.edge_index.transpose(1, 0):
        i, j = i.item(), j.item()
        adj[i].append(j)

    a = [[k] + list(v) for k, v in adj.items()]

    for i in range(nodes_num):
        temp_sol = solve_md(a, method=method, additional=[i], print_temp=False)
        global_strong_label.append(temp_sol[2])
    return global_strong_label

def direct_temp_result(G, target: torch.Tensor):
    nodes_num = G.num_nodes
    target = target.reshape(-1)
    result_direct_label = torch.zeros_like(target)
    adj = {i: [] for i in range(nodes_num)}
    for i, j in G.edge_index.transpose(1, 0):
        i, j = i.item(), j.item()
        adj[i].append(j)

    a = [[k] + list(v) for k, v in adj.items()]

    temp_tar = torch.where(target == 1)[0].tolist()
    temp_sol = solve_md(a, additional=temp_tar, print_temp=False)
    result_direct_label[:] = torch.tensor(temp_sol[2])
    # for i in torch.where(target == 0)[0]:
    #     i = i.int().item()
    #     temp_sol = solve_md(a, additional=[i] + temp_tar, print_temp=False)
    #     result_direct_label[i] = np.sum(temp_sol[2])
    return result_direct_label

class dsp_dataset(Dataset):
    def __init__(self, data_path, data_len, start_idx=0, all_in=True, input_dim=32, norm=False):
        self.data_path = data_path
        self.data_len = np.sum(data_len)
        self.input_dim = input_dim
        self.X = []
        self.Y = []
        self.Edge = []
        self.Y_r = []
        self.coGraph = []
        self.neGraph = []
        # self.s_neGraph = []
        if all_in:
            if isinstance(start_idx, list):
                assert len(start_idx) == len(data_len)
                for j in range(len(start_idx)):
                    for i in range(start_idx[j], start_idx[j] + data_len[j]):
                        if isinstance(data_path, list):
                            for k in data_path:
                                self.add(k, i, norm=norm)
                        else:
                            self.add(data_path, i, norm=norm)
            else:
                for i in range(start_idx, start_idx + data_len):
                    if isinstance(data_path, list):
                        for k in data_path:
                            self.add(k, i, norm=norm)
                    else:
                        self.add(data_path, i, norm=norm)

        # self.Edge.append(edge)
        # y_r = load_pickle(data_path + f"_{i}_strong_label.pkl")
        # y_r = np.array(y_r)
        # # y_r = y_r[y_r.sum(axis=-1) == y_r.sum(axis=-1).min()]
        # y_r = y_r.sum(axis=0)
        # y_r = torch.Tensor(y_r)
        # self.Y_r.append(y_r)

    def add(self, data_path, i, norm=False):
        x = load_pickle(data_path + f"_{i}_data_v3.pkl")  # v2?
        if x is None:
            x = nx.read_gml(data_path + f"_{i}.gml.gz")
            degree_list = [degree for node_, degree in list(x.degree)]
            x = from_networkx(x)
            x.x = torch.Tensor(degree_list).reshape((x.num_nodes, 1)).long()
        if norm:
            x.x = feature_normalize(x.x.float())

        adj = {i: set() for i in range(x.num_nodes)}
        for k, m in zip(x.edge_index[0], x.edge_index[1]):
            k = k.item()
            m = m.item()
            adj[k].add(m)
            adj[m].add(k)
        adj = {key: list(value) for key, value in adj.items()}
        # fixed, deleted, Node_Neibors=reduce_graph2(adj)
        fixed, deleted, addition_x = reduce_graph_feature(adj, inf_print=False)

        x.x = torch.cat([x.x, torch.Tensor(addition_x).float()], dim=-1)

        y_r = load_pickle(data_path + f"_{i}_regret.pkl")
        if y_r is None:
            y_r = torch.Tensor([0])
        y_r = torch.Tensor(y_r)
        g_co = load_pickle(data_path + f"_{i}_cograph.pkl")
        g_ne = load_pickle(data_path + f"_{i}_ne_graph.pkl")
        # s_g_ne = load_pickle(data_path + f"_{i}_s_ne_graph.pkl")
        if g_co is None:
            g_co = (torch.Tensor([0]), torch.Tensor([0]))
            g_ne = (torch.Tensor([0]), torch.Tensor([0]))
            # s_g_ne = (torch.Tensor([0]), torch.Tensor([0]))
        y = load_pickle(data_path + f"_{i}_label.pkl")
        if y is None:
            y = torch.Tensor([0])
        # edge = graph_dsp_reasoning(x, y)
        self.Y.append(y)
        self.X.append(x)

        y_r_0 = torch.zeros(x.num_nodes)
        y_r_0[~fixed & ~deleted] = (y_r == y_r.min()).float()
        y_r_0[fixed] = 1
        self.Y_r.append(y_r_0)
        self.coGraph.append(g_co)
        self.neGraph.append(g_ne)
        # self.s_neGraph.append(s_g_ne)

    def __len__(self):
        return self.data_len

    def __getitem__(self, idx):
        # return [self.X[idx], self.Y[idx], self.Edge[idx]]
        # return [self.X[idx], self.Y_r[idx], self.coGraph[idx][0], self.coGraph[idx][1], self.neGraph[idx][0],
        #         self.s_neGraph[idx][0]]
        return [self.X[idx], self.Y_r[idx], self.coGraph[idx][0], self.coGraph[idx][1], self.neGraph[idx][0]]

    def update_Y(self, idx, new_Y):
        self.Y[idx] = new_Y

class dsp_dataset_auto(Dataset):
    def __init__(self, data_path, data_len, start_idx=0, all_in=True, input_dim=32, batch_size=1, gcn_impoved=False,
                 gcn_add_self_loop=True, force_reborn=False, norm=False, addtion_feature=False):
        self.data_path = data_path
        self.data_len = data_len
        self.input_dim = input_dim
        self.X = []
        self.Y = []
        self.Edge = []
        self.Y_r = []
        self.coGraph = []
        self.neGraph = []
        self.s_neGraph = []
        if all_in:
            for i in range(start_idx, start_idx + data_len):
                if not force_reborn:
                    x = load_pickle(data_path + f"_{i}_data_v4.pkl")
                else:
                    x = None
                if x is None:
                    x = load_pickle(data_path + f"_{i}_data_v3.pkl")  # v2?
                    if x is None:
                        x = nx.read_gml(data_path + f"_{i}.gml.gz")
                        degree_list = [degree for node_, degree in list(x.degree)]
                        x = from_networkx(x)
                        x.x = torch.Tensor(degree_list).reshape((x.num_nodes, 1)).long()
                    if norm:
                        x.x = feature_normalize(x.x.float())
                    nodes_num = x.num_nodes
                    adj = SparseTensor(row=x.edge_index[0], col=x.edge_index[1], value=x.edge_attr,
                                       sparse_sizes=(nodes_num, nodes_num))
                    # adj = adj.set_diag()
                    adj_t = adj.t()
                    x.adj_t = gcn_norm(adj_t, None, nodes_num, gcn_impoved, gcn_add_self_loop)

                    if addtion_feature:
                        fixed, deleted, addition_x = reduce_graph_feature_adj(adj, inf_print=False)
                        x.x = torch.cat([x.x, torch.Tensor(addition_x).float()], dim=-1)

                    perm, ptr = metis(x.adj_t, num_parts=nodes_num // 10000, log=True)
                    x = permute(x, perm, log=True)
                    # permute edge_index
                    # adj = adj.remove_diag()
                    adj = adj.permute(perm)
                    row, col, edge_attr = adj.coo()
                    x.edge_index = torch.stack([row, col], dim=0)
                    save_pickle((x, ptr), data_path + f"_{i}_data_v4.pkl")
                else:
                    x, ptr = x
                eval_loader = EvalSubgraphLoader(x, ptr,
                                                 batch_size=batch_size)
                self.X.append(eval_loader)

    def __len__(self):
        return self.data_len

    def __getitem__(self, idx):
        return self.X[idx]

def nanmean(tensor):
    return tensor[tensor < float('inf')].mean()

def half_select_random_v0(pre_answer: np.ndarray, temp_answer: np.ndarray):
    nodes_num = len(temp_answer)
    pre_answer = pre_answer + np.random.normal(size=nodes_num) * np.mean(pre_answer)
    high_meam = np.median(pre_answer[temp_answer.astype(bool)])
    return pre_answer < high_meam

def half_select_random_v0(pre_answer: np.ndarray, temp_answer: np.ndarray):
    nodes_num = len(temp_answer)
    pre_answer = pre_answer + np.random.normal(size=nodes_num) * np.mean(pre_answer)
    high_meam = np.median(pre_answer[temp_answer.astype(bool)])
    return pre_answer < high_meam

def half_select_redundant_co(G, co_graph: np.ndarray, temp_answer: np.ndarray, fixed=None):
    nodes_num = G.num_nodes
    select = np.zeros(nodes_num).astype(bool)
    temp_answer = temp_answer.astype(bool)
    # d_size = temp_answer.sum()
    adj = SparseTensor(row=G.edge_index[0], col=G.edge_index[1],
                       sparse_sizes=(nodes_num, nodes_num)).cpu()

    degree = sparsesum(adj, dim=1).int().numpy()

    temp_idx = np.where(temp_answer == True)[0].tolist()
    # dominated_count = np.ones(nodes_num) * -1
    dominated_count = sparsesum(adj[temp_idx], dim=0).int().numpy()
    dominated_count[temp_idx] += 1
    over_dominated_idx = np.where(dominated_count > 1)[0].tolist()
    over_score = sparsesum(adj[over_dominated_idx], dim=0).int().numpy()
    over_score[over_dominated_idx] += 1

    # score = degree[temp_idx] - over_score[temp_idx
    score = over_score[temp_idx] / (degree[temp_idx] + 1e-4)

    fixed_idx = np.where(fixed == True)[0].tolist()
    fixed_dominated = (sparsesum(adj[fixed_idx], dim=0).int().numpy() > 0)
    fixed_dominated[fixed_idx] = True
    fixed_dominated_num = fixed_dominated.sum()

    K = int(np.log10(nodes_num) * 2)
    while (dominated_count > 0).sum() > (fixed_dominated_num + 0.8 * (nodes_num - fixed_dominated_num)):
        # i = np.argmax(score[~answer][:, answer].max(-1)[0])
        candidate = np.argpartition(-score, kth=K)[:K]
        candidate = np.array(temp_idx)[candidate]
        i = np.argmin(co_graph[candidate][:, temp_idx].sum(-1))
        i = candidate[i]

        select[i] = True
        temp_idx.remove(i)

        neibor = adj[i.item()].coo()[1].numpy()
        if dominated_count[i] == 2:
            over_score[neibor] -= 1
            # score[neibor] += 1
        dominated_count[i] -= 1
        for j in neibor:
            if dominated_count[j] == 2:
                neibor_ = adj[j.item()].coo()[1].numpy()
                over_score[neibor_] -= 1
                # score[neibor_] += 1
        dominated_count[neibor] -= 1
        # score = degree[temp_idx] - over_score[temp_idx]
        score = over_score[temp_idx] / (degree[temp_idx] + 1e-4)

    return select

def half_select_redundant_vanilla(G, temp_answer: np.ndarray, fixed=None):
    nodes_num = G.num_nodes
    select = np.zeros(nodes_num).astype(bool)
    temp_answer = temp_answer.astype(bool)
    # d_size = temp_answer.sum()
    adj = SparseTensor(row=G.edge_index[0], col=G.edge_index[1],
                       sparse_sizes=(nodes_num, nodes_num)).cpu()

    degree = sparsesum(adj, dim=1).int().numpy()

    temp_idx = np.where(temp_answer == True)[0].tolist()
    # dominated_count = np.ones(nodes_num) * -1
    dominated_count = sparsesum(adj[temp_idx], dim=0).int().numpy()
    dominated_count[temp_idx] += 1
    current_dominated_num = (dominated_count > 0).sum()

    over_dominated_idx = np.where(dominated_count > 1)[0].tolist()
    over_score = sparsesum(adj[over_dominated_idx], dim=0).int().numpy()
    over_score[over_dominated_idx] += 1

    # score = degree[temp_idx] - over_score[temp_idx
    # score = over_score[temp_idx] / (degree[temp_idx] + 1e-4)
    temp_idx_array = (temp_answer == True) & (fixed == False)
    temp_idx = np.where(temp_idx_array)[0].tolist()
    temp_idx = set(temp_idx)

    fixed_idx = np.where(fixed == True)[0].tolist()
    fixed_dominated = (sparsesum(adj[fixed_idx], dim=0).int().numpy() > 0)
    fixed_dominated[fixed_idx] = True
    fixed_dominated_num = fixed_dominated.sum()

    # K = int(np.log10(nodes_num) * 2)
    sample_num = 50
    while current_dominated_num > (fixed_dominated_num + 0.8 * (nodes_num - fixed_dominated_num)):
        if len(temp_idx) <= sample_num:
            score = over_score[temp_idx] / (degree[temp_idx] + 1e-4)
            i = np.argmax(score)
            i = list(temp_idx)[i]

            temp_idx.remove(i)
        else:
            sample_idx = random.sample(temp_idx, sample_num)
            sample_idx = [i for i in sample_idx if temp_idx_array[i] == True]
            if len(sample_idx) == 0:
                continue
            score = over_score[sample_idx] / (degree[sample_idx] + 1e-4)
            i = np.argmax(score)
            i = sample_idx[i]

            temp_idx_array[i] = False

        select[i] = True

        neibor = adj[i].coo()[1].numpy()
        if dominated_count[i] == 2:
            over_score[neibor] -= 1
        elif dominated_count[i] == 1:
            current_dominated_num -= 1
            # score[neibor] += 1
        dominated_count[i] -= 1
        for j in neibor:
            if dominated_count[j] == 2:
                neibor_ = adj[j.item()].coo()[1].numpy()
                over_score[neibor_] -= 1
            elif dominated_count[j] == 1:
                current_dominated_num -= 1
                # score[neibor_] += 1
        dominated_count[neibor] -= 1
        # score = degree[temp_idx] - over_score[temp_idx]
        # score = over_score[temp_idx] / (degree[temp_idx] + 1e-4)

    return select

def delete_point_from_existed(G, P_score, existed_path, show_path=False):
    # P_score = path_search(G_, G, GNF, show_path)

    nodes_num = G.num_nodes
    answer = np.ones(nodes_num)
    # adj = {i: [] for i in range(nodes_num)}
    # for i, j in G.edge_index.transpose(1, 0):
    #     i, j = i.item(), j.item()
    #     adj[i].append(j)
    # degree = np.array([len(j) for i, j in adj.items()])
    adj = SparseTensor(row=G.edge_index[0], col=G.edge_index[1],
                       sparse_sizes=(nodes_num, nodes_num)).cpu()
    degree = sparsesum(adj, dim=1).int().numpy()
    if P_score is None:
        P_score = degree[:].astype(float)

    P_score[existed_path] = np.inf
    for i in np.argsort(P_score):
        neighbor = adj[i.item()].coo()[1].numpy()
        if np.any((degree[neighbor] <= 1) & (answer[neighbor] == 0)):
            continue
        elif degree[i] == 0:
            continue
        else:
            answer[i] = 0
            degree[neighbor] = degree[neighbor] - 1
            if show_path:
                print(f"delect node: {i}")
    return answer

def best_degree(G, show_path=False, fixed=None):
    # P_score = path_search(G_, G, GNF, show_path)

    nodes_num = G.num_nodes
    answer = np.zeros(nodes_num)
    # adj = {i: [] for i in range(nodes_num)}
    # for i, j in G.edge_index.transpose(1, 0):
    #     i, j = i.item(), j.item()
    #     adj[i].append(j)
    # degree = np.array([len(j) for i, j in adj.items()])
    adj = SparseTensor(row=G.edge_index[0], col=G.edge_index[1],
                       sparse_sizes=(nodes_num, nodes_num)).cpu()
    dominated = np.zeros(nodes_num)
    if fixed is not None:
        dominated[fixed] = 1
        answer[fixed] = 1
        for i in np.where(fixed)[0]:
            neibor = adj[int(i)].coo()[1].numpy()
            dominated[neibor] = 1
        degree = np.ones(nodes_num) * -1
        undominated_idx = np.where(dominated == 0)[0].tolist()
        degree[~fixed] = sparsesum(adj[undominated_idx], dim=0).int().numpy()[~fixed]
    else:
        degree = sparsesum(adj, dim=1).int().numpy()

    while dominated.sum() != nodes_num:
        # print(dominated.sum())
        i = np.argmax(degree + 1 - dominated)
        # print(degree[i])
        answer[i] = 1
        degree[i] = -1
        # neibor = adj[i]
        neibor = adj[i.item()].coo()[1].numpy()
        if dominated[i] == 0:
            degree[neibor] -= 1
        dominated[i] = 1
        for j in neibor:
            if dominated[j] == 0:
                # neibor_ = adj[j]
                neibor_ = adj[j.item()].coo()[1].numpy()
                degree[neibor_] = degree[neibor_] - 1
        dominated[neibor] = 1
    return answer

def best_degree_from_existed(G, fixed=None, existed_path=None, exclude=None):
    nodes_num = G.num_nodes
    answer = np.zeros(nodes_num).astype(bool)
    adj = SparseTensor(row=G.edge_index[0], col=G.edge_index[1],
                       sparse_sizes=(nodes_num, nodes_num)).cpu()
    dominated = np.zeros(nodes_num)
    if fixed is not None:
        if existed_path is not None:
            fixed = fixed | existed_path
        dominated[fixed] = 1
        answer[fixed] = True
        for i in np.where(fixed)[0]:
            neibor = adj[int(i)].coo()[1].numpy()
            dominated[neibor] = 1
        undominated_idx = np.where(dominated == 0)[0].tolist()
        degree = np.ones(nodes_num) * -1
        degree[~fixed] = sparsesum(adj[undominated_idx], dim=0).int().numpy()[~fixed]
    else:
        degree = sparsesum(adj, dim=1).int().numpy()

    while dominated.sum() != nodes_num:
        # i = np.argmax(co_graph[~answer][:, answer].max(-1)[0])
        score = -degree - 1 + dominated
        i = np.argmin(score)

        answer[i] = True
        degree[i] = -1
        # neibor = adj[i]
        neibor = adj[i.item()].coo()[1].numpy()
        if dominated[i] == 0:
            degree[neibor] -= 1
        dominated[i] = 1
        for j in neibor:
            if dominated[j] == 0:
                # neibor_ = adj[j]
                neibor_ = adj[j.item()].coo()[1].numpy()
                degree[neibor_] = degree[neibor_] - 1
        dominated[neibor] = 1
    return answer

def best_degree_heap(G, show_path=False):
    # P_score = path_search(G_, G, GNF, show_path)
    from queue import PriorityQueue

    q = PriorityQueue()

    nodes_num = G.num_nodes
    answer = np.zeros(nodes_num)
    # adj = {i: [] for i in range(nodes_num)}
    # for i, j in G.edge_index.transpose(1, 0):
    #     i, j = i.item(), j.item()
    #     adj[i].append(j)
    # degree = np.array([len(j) for i, j in adj.items()])
    adj = SparseTensor(row=G.edge_index[0], col=G.edge_index[1],
                       sparse_sizes=(nodes_num, nodes_num)).cpu()
    degree = sparsesum(adj, dim=1).int().numpy()
    dominated = np.zeros(nodes_num)
    dominated_num = 0
    visited = np.zeros(nodes_num)
    # neg_gain_array = -(degree + 1 - dominated)
    for i in range(nodes_num):
        q.put((-(degree[i] + 1), i))
    # q.put((-np.max(degree + 1 - dominated), np.argmax(degree + 1 - dominated)))

    while dominated_num != nodes_num:
        # print(dominated.sum(), dominated_num)
        # i = np.argmax(degree + 1 - dominated)
        _, i = q.get()
        if visited[i] == 0:
            visited[i] = 1
        else:
            visited[i] += 1
            continue
        # print(degree[i])
        answer[i] = 1
        degree[i] = -1
        # neibor = adj[i]
        # neibor = adj[i.item()].coo()[1].numpy()
        neibor = adj[i].coo()[1].numpy()
        if dominated[i] == 0:
            degree[neibor] -= 1
            dominated_num += 1
        dominated[i] = 1
        for j in neibor:
            if dominated[j] == 0:
                # neibor_ = adj[j]
                dominated_num += 1
                neibor_ = adj[j.item()].coo()[1].numpy()
                degree[neibor_] = degree[neibor_] - 1
                for k in neibor_:
                    if visited[k] <= 0:
                        visited[k] -= 1
                        q.put((-(degree[k] + 1 - dominated[k]), k.item()))
        dominated[neibor] = 1
        for k in neibor:
            if visited[k] <= 0:
                visited[k] -= 1
                q.put((-(degree[k] + 1 - dominated[k]), k.item()))
    return answer

def numpy_softmax(x, axis=-1):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=axis, keepdims=True)

def construct_from_existed_co(G, co_graph, fixed=None, existed_path=None, exclude=None, addition=False,
                              greedy_weight=0., random=False):
    from queue import PriorityQueue

    q = PriorityQueue()

    nodes_num = G.num_nodes
    answer = np.zeros(nodes_num).astype(bool)
    if addition:
        addition_answer = np.zeros(nodes_num).astype(bool)
    adj = SparseTensor(row=G.edge_index[0], col=G.edge_index[1],
                       sparse_sizes=(nodes_num, nodes_num)).cpu()
    # degree = sparsesum(adj, dim=1).int().numpy()
    dominated = np.zeros(nodes_num)
    if fixed is not None:
        if existed_path is not None:
            fixed = fixed | existed_path
        dominated[fixed] = 1
        answer[fixed] = True
        for i in np.where(fixed)[0]:
            neibor = adj[int(i)].coo()[1].numpy()
            dominated[neibor] = 1
        undominated_idx = np.where(dominated == 0)[0].tolist()
        degree = np.ones(nodes_num) * -1
        degree[~fixed] = sparsesum(adj[undominated_idx], dim=0).int().numpy()[~fixed]
    else:
        degree = sparsesum(adj, dim=1).int().numpy()

    K = int(np.log10(nodes_num) * 2)
    candidate_set = list()

    dominated_num = dominated.sum()
    visited = np.zeros(nodes_num)
    visited[fixed] = 1
    for i in np.where(~fixed)[0]:
        q.put((-(degree[i] + 1 - dominated[i]), i.item()))
    exist_empty = False
    while dominated_num != nodes_num:
        # print(dominated.sum(), dominated_num)
        # i = np.argmax(degree + 1 - dominated)
        try:
            _, i = q.get()
        except Empty:
            i = candidate_set[0]
            exist_empty = True
            for j in candidate_set[1:]:
                q.put((-(degree[j] + 1 - dominated[j]), j))
            candidate_set = []
        if visited[i] == 0:
            candidate_set.append(i)
            if exist_empty:
                candidate_set.remove(i)
                visited[i] = 1
            elif len(candidate_set) == K:
                if random:
                    co_graph_score = np.random.rand(len(candidate_set))
                else:
                    co_graph_score = numpy_softmax(co_graph[candidate_set][:, answer].mean(-2), axis=-1)[:, 1]
                i = np.argmax(co_graph_score)
                i = candidate_set[i]
                visited[i] = 1

                for j in candidate_set:
                    if j != i:
                        q.put((-(degree[j] + 1 - dominated[j]), j))
                candidate_set = []
            else:
                continue
        else:
            visited[i] += 1
            continue
        # print(degree[i])
        answer[i] = 1
        if addition:
            addition_answer[i] = True
        degree[i] = -1
        # neibor = adj[i]
        # neibor = adj[i.item()].coo()[1].numpy()
        neibor = adj[i].coo()[1].numpy()
        if dominated[i] == 0:
            degree[neibor] -= 1
            dominated_num += 1
        dominated[i] = 1
        for j in neibor:
            if dominated[j] == 0:
                # neibor_ = adj[j]
                dominated_num += 1
                neibor_ = adj[j.item()].coo()[1].numpy()
                degree[neibor_] = degree[neibor_] - 1
                for k in neibor_:
                    if visited[k] <= 0:
                        visited[k] -= 1
                        q.put((-(degree[k] + 1 - dominated[k]), k.item()))
        dominated[neibor] = 1
        for k in neibor:
            if visited[k] <= 0:
                visited[k] -= 1
                q.put((-(degree[k] + 1 - dominated[k]), k.item()))
    if addition:
        return answer, addition_answer
    else:
        return answer

def best_degree_heap_existed(G, fixed=None, existed_path=None, exclude=None, addition=False,
                             greedy_weight=0.):
    from queue import PriorityQueue

    q = PriorityQueue()

    nodes_num = G.num_nodes
    answer = np.zeros(nodes_num).astype(bool)
    adj = SparseTensor(row=G.edge_index[0], col=G.edge_index[1],
                       sparse_sizes=(nodes_num, nodes_num)).cpu()
    # degree = sparsesum(adj, dim=1).int().numpy()
    dominated = np.zeros(nodes_num)
    if fixed is not None:
        if existed_path is not None:
            fixed = fixed | existed_path
        dominated[fixed] = 1
        answer[fixed] = True
        for i in np.where(fixed)[0]:
            neibor = adj[int(i)].coo()[1].numpy()
            dominated[neibor] = 1
        undominated_idx = np.where(dominated == 0)[0].tolist()
        degree = np.ones(nodes_num) * -1
        degree[~fixed] = sparsesum(adj[undominated_idx], dim=0).int().numpy()[~fixed]
    else:
        degree = sparsesum(adj, dim=1).int().numpy()

    dominated_num = dominated.sum()
    visited = np.zeros(nodes_num)
    visited[fixed] = 1
    for i in np.where(~fixed)[0]:
        q.put((-(degree[i] + 1 - dominated[i]), i.item()))
    while dominated_num != nodes_num:
        # print(dominated.sum(), dominated_num)
        # i = np.argmax(degree + 1 - dominated)
        _, i = q.get()
        if visited[i] == 0:
            visited[i] = 1
        else:
            visited[i] += 1
            continue
        # print(degree[i])
        answer[i] = 1
        degree[i] = -1
        # neibor = adj[i]
        # neibor = adj[i.item()].coo()[1].numpy()
        neibor = adj[i].coo()[1].numpy()
        if dominated[i] == 0:
            degree[neibor] -= 1
            dominated_num += 1
        dominated[i] = 1
        for j in neibor:
            if dominated[j] == 0:
                # neibor_ = adj[j]
                dominated_num += 1
                neibor_ = adj[j.item()].coo()[1].numpy()
                degree[neibor_] = degree[neibor_] - 1
                for k in neibor_:
                    if visited[k] <= 0:
                        visited[k] -= 1
                        q.put((-(degree[k] + 1 - dominated[k]), k.item()))
        dominated[neibor] = 1
        for k in neibor:
            if visited[k] <= 0:
                visited[k] -= 1
                q.put((-(degree[k] + 1 - dominated[k]), k.item()))
    return answer


def train_delete_point_from_existed(G, P_score, existed_path, show_path=False, fixed=None, deleted=None):
    nodes_num = G.num_nodes
    answer = np.ones(nodes_num)
    adj = {i: [] for i in range(nodes_num)}
    for i, j in G.edge_index.transpose(1, 0):
        i, j = i.item(), j.item()
        adj[i].append(j)
    degree = np.array([len(j) for i, j in adj.items()])

    P_score[existed_path] = np.inf
    if fixed is not None:
        P_score[fixed] = np.inf
    if deleted is not None:
        P_score[deleted] = -np.inf

    for i in np.argsort(P_score):
        neighbor = adj[i]
        if np.any((degree[neighbor] <= 1) & (answer[neighbor] == 0)):
            continue
        elif degree[i] == 0:
            continue
        else:
            answer[i] = 0
            degree[neighbor] = degree[neighbor] - 1
            if show_path:
                print(f"delect node: {i}")
    return answer


# def construct_from_existed(G, G_R, model: pre_model, fixed=None, existed_path=None, exclude=None,
#                            greedy_weight=0.):
#     def max_first_cmp(itm1, itm2):
#         return itm1[0] - itm2[0]
#
#     nodes_num = G.num_nodes
#     answer = np.zeros(nodes_num).astype(bool)
#     adj = SparseTensor(row=G.edge_index[0], col=G.edge_index[1],
#                        sparse_sizes=(nodes_num, nodes_num)).cpu()
#     dominated = np.zeros(nodes_num)
#     if fixed is not None:
#         if existed_path is not None:
#             fixed = fixed | existed_path
#         dominated[fixed] = 1
#         answer[fixed] = True
#         for i in np.where(fixed)[0]:
#             neibor = adj[int(i)].coo()[1].numpy()
#             dominated[neibor] = 1
#         undominated_idx = np.where(dominated == 0)[0].tolist()
#         degree = np.ones(nodes_num) * -1
#         degree[~fixed] = sparsesum(adj[undominated_idx], dim=0).int().numpy()[~fixed]
#     else:
#         degree = sparsesum(adj, dim=1).int().numpy()
#
#     score = degree + 1 - dominated
#     entry_finder = {i: [score[i], i, i] for i in range(nodes_num)}
#     score_heap = MaxHeap(list(entry_finder.values()), cmp=max_first_cmp)
#
#     K = int(np.log10(nodes_num) * 2)
#     while dominated.sum() != nodes_num:
#         # i = np.argmax(co_graph[~answer][:, answer].max(-1)[0])
#
#         # score[exclude] *= 0.99
#         # candidate = np.argpartition(score, kth=K)[: K]
#         # candidate = [item for item in score_heap.get_max_n(K)]
#         candidate = score_heap.data[:K]
#         candidate_score = [item[0] for item in candidate]
#         candidate = np.array([item[1] for item in candidate])
#         # candidate = [item[1] for item in score_heap[:K]]
#         if min(candidate_score) > 0 and random.random() > greedy_weight:
#             # co_graph_score = co_graph[candidate][:, answer].sum(-1)
#             co_graph_score = model.decode_edge(G_R, answer, candidate).cpu().detach().numpy()
#             i = np.argmax(co_graph_score)
#             i = candidate[i]
#         else:
#             i = np.argmax(candidate_score)
#             i = candidate[i]
#
#         answer[i] = True
#
#         # degree[i] = -1
#         # entry_finder[i][0] -= 1
#
#         neibor = adj[i.item()].coo()[1].numpy()
#         if dominated[i] == 0:
#             # degree[neibor] -= 1
#             entry_finder[i][0] -= 1
#             score_heap._shiftDown(entry_finder[i][-1])
#             for j in neibor:
#                 entry_finder[j][0] -= 1
#                 score_heap._shiftDown(entry_finder[j][-1])
#         dominated[i] = 1
#         for j in neibor:
#             if dominated[j] == 0:
#                 entry_finder[j][0] -= 1
#                 score_heap._shiftDown(entry_finder[j][-1])
#                 neibor_ = adj[j.item()].coo()[1].numpy()
#                 # degree[neibor_] = degree[neibor_] - 1
#                 for k in neibor_:
#                     entry_finder[k][0] -= 1
#                     score_heap._shiftDown(entry_finder[k][-1])
#
#         dominated[neibor] = 1
#         # score_heap._heapify()
#     return answer


# def half_select_redundant_co(G, G_R, model, temp_answer: np.ndarray, fixed=None):
#     nodes_num = G.num_nodes
#     select = np.zeros(nodes_num).astype(bool)
#     temp_answer = temp_answer.astype(bool)
#     # d_size = temp_answer.sum()
#     adj = SparseTensor(row=G.edge_index[0], col=G.edge_index[1],
#                        sparse_sizes=(nodes_num, nodes_num)).cpu()
#
#     degree = sparsesum(adj, dim=1).int().numpy()
#
#     temp_idx = np.where(temp_answer == True)[0].tolist()
#     # dominated_count = np.ones(nodes_num) * -1
#     dominated_count = sparsesum(adj[temp_idx], dim=0).int().numpy()
#     dominated_count[temp_idx] += 1
#     over_dominated_idx = np.where(dominated_count > 1)[0].tolist()
#     over_score = sparsesum(adj[over_dominated_idx], dim=0).int().numpy()
#     over_score[over_dominated_idx] += 1
#
#     temp_idx = np.where((temp_answer == True) & (fixed == False))[0].tolist()
#
#     # score = degree[temp_idx] - over_score[temp_idx
#     score = over_score[temp_idx] / (degree[temp_idx] + 1e-4)
#
#     fixed_idx = np.where(fixed == True)[0].tolist()
#     fixed_dominated = (sparsesum(adj[fixed_idx], dim=0).int().numpy() > 0)
#     fixed_dominated[fixed_idx] = True
#     fixed_dominated_num = fixed_dominated.sum()
#
#     K = int(np.log10(nodes_num) * 2)
#     while (dominated_count > 0).sum() > (fixed_dominated_num + 0.8 * (nodes_num - fixed_dominated_num)):
#         # i = np.argmax(score[~answer][:, answer].max(-1)[0])
#         K = min(K, len(temp_idx) - 1)
#         if K > 0:
#             candidate = np.argpartition(-score, kth=K)[:K]
#         else:
#             candidate = np.argpartition(-score, kth=0)[:]
#         candidate = np.array(temp_idx)[candidate]
#         co_graph_score = model.decode_edge(G_R, temp_idx + fixed_idx, candidate).cpu().detach().numpy()
#         i = np.argmin(co_graph_score)
#         # i = np.argmin(co_graph[candidate][:, temp_idx].sum(-1))
#         i = candidate[i]
#
#         select[i] = True
#         temp_idx.remove(i)
#
#         neibor = adj[i.item()].coo()[1].numpy()
#         if dominated_count[i] == 2:
#             over_score[neibor] -= 1
#             # score[neibor] += 1
#         dominated_count[i] -= 1
#         for j in neibor:
#             if dominated_count[j] == 2:
#                 neibor_ = adj[j.item()].coo()[1].numpy()
#                 over_score[neibor_] -= 1
#                 # score[neibor_] += 1
#         dominated_count[neibor] -= 1
#         # score = degree[temp_idx] - over_score[temp_idx]
#         score = over_score[temp_idx] / (degree[temp_idx] + 1e-4)
#
#     return select
