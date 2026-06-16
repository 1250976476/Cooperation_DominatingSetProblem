from typing import Optional

import torch
import torch_geometric.nn
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import weight_norm
from torch_geometric_autoscale import ScalableGNN


class TrainingModel(nn.Module):
    def __init__(self, hidden_dim, layer=16, activation=F.tanh, conv=torch_geometric.nn.GCNConv, out_layer=3,
                 in_layer=3, GNN_=torch_geometric.nn.GCNConv, conditional=True):
        super().__init__()
        # self.emb_0 = weight_norm(nn.Linear(1, hidden_dim), name='weight')
        self.emb_0 = weight_norm(nn.Linear(5, hidden_dim), name='weight')
        # self.emb_0 = nn.Linear(5, hidden_dim)
        self.layer = layer
        # self.gnf = GraphNormalizingFlow(hidden_dim, out_layer, in_layer, activation=activation, conditional=conditional,
        #                                 GNN_=GNN_)
        # self.emb_1 = conv(hidden_dim, hidden_dim)
        # self.emb_2 = conv(hidden_dim, hidden_dim)
        self.emb = nn.ModuleList([conv(hidden_dim, hidden_dim) for i in range(layer)])
        self.bn = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for i in range(layer)])
        # self.layer_weight = nn.Parameter(torch.ones(layer, 2))
        # self.emb_out = MLP(hidden_dim * 2, hidden_dim * 2, 2)
        self.emb_out = nn.Linear(hidden_dim * 2, 2)
        # self.emb_out = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.activation = activation

    def forward(self, x, context=None):
        hid = self.emb_0(x.x)
        for i in range(0, self.layer):
            hid = self.bn[i](hid)
            hid_1 = self.emb[i](hid, x.edge_index, x.edge_attr)
            hid = hid + hid_1
            hid = self.activation(hid)
        # hid = self.bn[-1](hid)
        # hid_1 = self.emb[-1](hid, x.edge_index, x.edge_attr)
        # hid = hid + hid_1
        # hid = self.activation(hid)

        # hid = self.emb_1(hid, x.edge_index, x.edge_attr)
        # hid = self.activation(hid)
        # hid = self.emb_2(hid, x.edge_index, x.edge_attr)
        # hid = self.activation(hid)
        # out = self.emb_out(hid, x.edge_index, x.edge_attr)

        # G_copy = x.__copy__()
        # if isinstance(self.emb_0, nn.Embedding):
        #     G_copy.x = self.emb_0(x.x.long()).squeeze()
        # else:
        #     G_copy.x = self.emb_0(x.x.float()).squeeze()
        # # G_copy.x = G_copy.x + torch.randn_like(G_copy.x) / 10
        # hid = self.gnf.get_representation(G_copy, context).x
        return hid

    # def decode_edge(self, hid, edge_label_index):
    #     node_0 = hid[edge_label_index[0]]
    #     node_1 = hid[edge_label_index[1]]
    #     return ((node_0 @ self.emb_out) * node_1).sum(-1)
    #
    # def pre_co_graph(self, hid):
    #     return hid @ self.emb_out @ hid.transpose(0, 1)

    def decode_edge(self, hid, edge_label_index, distance=None):
        node_0 = hid[edge_label_index[0]]
        node_1 = hid[edge_label_index[1]]
        return self.emb_out(torch.cat([node_0, node_1], dim=-1))
        # return self.emb_out(torch.cat([node_1, node_0], dim=-1))
        # return self.emb_out(
        #     torch.cat([node_0, node_1, distance[edge_label_index[0], edge_label_index[1]].reshape(-1, 1)], dim=-1))

    def pre_co_graph(self, hid, distance_matrix=None, softmax=True):
        nodes_num = hid.shape[0]
        feature_num = hid.shape[-1]
        if softmax:
            return F.log_softmax(self.emb_out(
                torch.cat([hid.unsqueeze(1).expand(nodes_num, nodes_num, feature_num).reshape(-1, feature_num),
                           hid.unsqueeze(0).expand(nodes_num, nodes_num, feature_num).reshape(-1, feature_num)], dim=-1)
            ).reshape(nodes_num, nodes_num, 2), dim=-1)[:, :, 1]
        else:
            return self.emb_out(
                torch.cat([hid.unsqueeze(1).expand(nodes_num, nodes_num, feature_num).reshape(-1, feature_num),
                           hid.unsqueeze(0).expand(nodes_num, nodes_num, feature_num).reshape(-1, feature_num)], dim=-1)
            ).reshape(nodes_num, nodes_num, 2)
        # return F.log_softmax(self.emb_out(
        #     torch.cat([hid.unsqueeze(1).expand(nodes_num, nodes_num, feature_num).reshape(-1, feature_num),
        #                hid.unsqueeze(0).expand(nodes_num, nodes_num, feature_num).reshape(-1, feature_num),
        #                distance_matrix.reshape(-1, 1)], dim=-1)
        # ).reshape(nodes_num, nodes_num, 2), dim=-1)[:, :, 1]

class AutoscaleModel(ScalableGNN):
    def __init__(self, num_nodes: int, hidden_dim, layer=9, activation=F.tanh, conv=torch_geometric.nn.GCNConv,
                 pool_size: Optional[int] = None, buffer_size: Optional[int] = None, device=None, ):
        # super(pre_model, self).__init__()
        super().__init__(num_nodes, hidden_dim, layer, pool_size, buffer_size, device)
        self._out_buffer = None
        # self.register_buffer("_out", torch.empty(num_nodes, hidden_dim, pin_memory=True))
        self.emb_0 = weight_norm(nn.Linear(5, hidden_dim), name='weight')
        self.layer = layer
        self.emb = nn.ModuleList([conv(hidden_dim, hidden_dim, normalize=False) for i in range(layer)])
        self.bn = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for i in range(layer)])
        self.emb_out = nn.Linear(hidden_dim * 2, 2)
        self.activation = activation

    def __getattr__(self, name):
        if name == "_out":
            if self._out_buffer is None:
                self._out_buffer = torch.empty(self.num_nodes, self.hidden_channels,
                                               pin_memory=True)
            return self._out_buffer
        return super().__getattr__(name)

    def forward(self, x):
        hid = self.emb_0(x.x)
        for i in range(0, self.layer):
            hid = self.bn[i](hid)
            hid_1 = self.emb[i](hid, x.edge_index, x.edge_attr)
            hid = hid + hid_1
            hid = self.activation(hid)
        return hid

    # def decode_edge(self, hid, edge_label_index):
    #     node_0 = hid[edge_label_index[0]]
    #     node_1 = hid[edge_label_index[1]]
    #     return self.emb_out(torch.cat([node_0, node_1], dim=-1))

    # def decode_edge(self, hid, source, target):
    #     feature_num = hid.shape[-1]
    #     nodes_num = target.shape[0]
    #     node_0 = hid[source].to(self.device).mean(0, keepdim=True)
    #     node_1 = hid[target].to(self.device)
    #     # return self.emb_out(torch.cat([node_0.expand(nodes_num, feature_num), node_1], dim=-1))
    #     return F.log_softmax(self.emb_out(torch.cat([node_1, node_0.expand(nodes_num, feature_num)], dim=-1)), dim=-1)[
    #            :, 1]
    def decode_edge(self, hid, source, target):
        feature_num = hid.shape[-1]
        nodes_num = target.shape[0]
        node_0 = hid[source].mean(0, keepdim=True)
        node_1 = hid[target]
        self.emb_out = self.emb_out.to(self.emb_device)
        # return self.emb_out(torch.cat([node_0.expand(nodes_num, feature_num), node_1], dim=-1))
        return F.log_softmax(self.emb_out(torch.cat([node_1, node_0.expand(nodes_num, feature_num)], dim=-1)), dim=-1)[
               :, 1]

    def decode_edge_withR(self, hid, source_rep, target):
        feature_num = hid.shape[-1]
        nodes_num = target.shape[0]
        node_0 = source_rep
        node_1 = hid[target]
        self.emb_out = self.emb_out.to(self.emb_device)
        # return self.emb_out(torch.cat([node_0.expand(nodes_num, feature_num), node_1], dim=-1))
        return F.log_softmax(self.emb_out(torch.cat([node_1, node_0.expand(nodes_num, feature_num)], dim=-1)), dim=-1)[
               :, 1]

    def pre_co_graph(self, hid, max_size=1000, softmax=True):
        hid = hid[:max_size]
        nodes_num = hid.shape[0]
        feature_num = hid.shape[-1]
        if softmax:
            return F.log_softmax(self.emb_out(
                torch.cat([hid.unsqueeze(1).expand(nodes_num, nodes_num, feature_num).reshape(-1, feature_num),
                           hid.unsqueeze(0).expand(nodes_num, nodes_num, feature_num).reshape(-1, feature_num)], dim=-1)
            ).reshape(nodes_num, nodes_num, 2), dim=-1)[:, :, 1]
        else:
            return self.emb_out(
                torch.cat([hid.unsqueeze(1).expand(nodes_num, nodes_num, feature_num).reshape(-1, feature_num),
                           hid.unsqueeze(0).expand(nodes_num, nodes_num, feature_num).reshape(-1, feature_num)], dim=-1)
            ).reshape(nodes_num, nodes_num, 2)

    @torch.no_grad()
    def forward_layer(self, layer, x, adj_t, state):
        if layer == 0:
            x = self.emb_0(x)

        hid = self.bn[layer](x)
        hid_1 = self.emb[layer](hid, adj_t, state)
        hid = hid[:hid_1.size(0)] + hid_1

        # if layer < self.layer - 1:
        hid = self.activation(hid)

        return hid
