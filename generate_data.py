import argparse
import os
import random

import networkx as nx
import numpy as np
import torch
from torch_geometric.utils import dense_to_sparse, from_networkx

from graph_reduction import reduce_graph2
from utils import load_pickle, save_pickle, solve_md


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def graph_to_pyg(graph):
    degree = [d for _, d in graph.degree]
    data = from_networkx(graph)
    data.x = torch.tensor(degree, dtype=torch.float).reshape((data.num_nodes, 1))
    return data


def adjacency_lists(data):
    adj = {i: [] for i in range(data.num_nodes)}
    for u, v in data.edge_index.transpose(1, 0):
        adj[u.item()].append(v.item())
    return adj


def generate_graph(num_nodes, edge_rate, graph_kind, seed):
    if graph_kind == "gnm":
        num_edges = int(num_nodes * edge_rate)
        return nx.gnm_random_graph(num_nodes, num_edges, seed=seed)
    if graph_kind == "ba":
        return nx.barabasi_albert_graph(num_nodes, int(edge_rate), seed=seed)
    raise ValueError(f"Unsupported graph kind: {graph_kind}")


def solve_label(graph):
    adj = [[node] + list(neighbors) for node, neighbors in graph.adj.items()]
    fixed = reduce_graph2(graph.adj, inf_print=False)[0]
    fixed_nodes = np.where(fixed)[0].tolist()
    return solve_md(adj, method="SCIP", additional=fixed_nodes, print_temp=False)


def build_regret_and_strong_labels(data):
    adj = adjacency_lists(data)
    exact_adj = [[node] + neighbors for node, neighbors in adj.items()]

    fixed, deleted, _ = reduce_graph2([list(v) for v in adj.values()], inf_print=False)
    fixed_nodes = np.where(fixed)[0].tolist()
    active_nodes = np.where(~fixed & ~deleted)[0].tolist()

    strong_labels = []
    regret = []
    for node in active_nodes:
        solution = solve_md(exact_adj, method="SCIP", additional=fixed_nodes + [node], print_temp=False)
        strong_labels.append(solution[2])
        regret.append(np.sum(solution[2]))
    return np.asarray(regret), np.asarray(strong_labels)


def build_co_graph(strong_labels, num_nodes):
    if len(strong_labels) == 0:
        empty = torch.empty((2, 0), dtype=torch.long)
        return (empty, torch.empty(0)), (empty, torch.empty(0))

    labels = np.asarray(strong_labels)
    best = labels.sum(axis=-1) == labels.sum(axis=-1).min()
    labels = labels[best]
    co_matrix = labels.T @ labels
    np.fill_diagonal(co_matrix, 0)

    degree = co_matrix.sum(axis=-1)
    scale = np.diag(1 / (np.sqrt(degree) + 1e-4))
    co_matrix = scale @ co_matrix @ scale

    co_graph = dense_to_sparse(torch.tensor(co_matrix, dtype=torch.float))
    ne_matrix = co_matrix == 0
    np.fill_diagonal(ne_matrix, 0)
    ne_graph = dense_to_sparse(torch.tensor(ne_matrix, dtype=torch.float))
    return co_graph, ne_graph


def generate_one(index, output_dir, graph_kind, num_nodes, edge_rate, seed):
    graph = generate_graph(num_nodes, edge_rate, graph_kind, seed)
    nx.write_gml(graph, os.path.join(output_dir, f"_{index}.gml.gz"))

    answer = solve_label(graph)
    save_pickle(answer, os.path.join(output_dir, f"_{index}_answer.pkl"))
    save_pickle(torch.tensor(answer[2], dtype=torch.float), os.path.join(output_dir, f"_{index}_label.pkl"))

    data = graph_to_pyg(graph)
    save_pickle(data, os.path.join(output_dir, f"_{index}_data_v3.pkl"))

    regret, strong_labels = build_regret_and_strong_labels(data)
    save_pickle(regret, os.path.join(output_dir, f"_{index}_regret.pkl"))
    save_pickle(strong_labels, os.path.join(output_dir, f"_{index}_strong_label.pkl"))

    co_graph, ne_graph = build_co_graph(strong_labels, data.num_nodes)
    save_pickle(co_graph, os.path.join(output_dir, f"_{index}_cograph.pkl"))
    save_pickle(ne_graph, os.path.join(output_dir, f"_{index}_ne_graph.pkl"))


def parse_args():
    parser = argparse.ArgumentParser(description="Generate normal-scale graph data.")
    parser.add_argument("--graph-kind", default="gnm", choices=["gnm", "ba"])
    parser.add_argument("--output-root", default="data/normal")
    parser.add_argument("--start-idx", default=0, type=int)
    parser.add_argument("--num-graphs", default=20, type=int)
    parser.add_argument("--num-nodes", default=1000, type=int)
    parser.add_argument("--edge-rate", default=2.0, type=float)
    parser.add_argument("--seed", default=0, type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = os.path.join(args.output_root, args.graph_kind)
    ensure_dir(output_dir)

    rng = random.Random(args.seed)
    for index in range(args.start_idx, args.start_idx + args.num_graphs):
        seed = rng.randint(0, 10_000_000)
        print(f"Generating {args.graph_kind} graph {index} with seed {seed}")
        generate_one(index, output_dir, args.graph_kind, args.num_nodes, args.edge_rate, seed)


if __name__ == "__main__":
    main()
