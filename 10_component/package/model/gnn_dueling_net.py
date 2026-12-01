import torch
import torch.nn as nn
import torch.nn.functional as F


class GcnLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, a_norm):
        support = torch.matmul(x, self.weight)
        out = torch.einsum('ij,bjf->bif', a_norm, support)
        if self.bias is not None:
            out = out + self.bias
        return out


class GraphDuelingNet(nn.Module):
    def __init__(
            self,
            n_components,
            n_outputs,
            n_c_states,
            graph_adj,
            graph_hidden_dim,
            graph_layers,
            shared_conf,
            value_conf,
            advantage_conf,
            graph_dropout=0.0):
        """
        Dueling Q-network with a GCN-style graph encoder.

        Args:
            n_components: number of graph nodes (components)
            n_outputs: number of joint actions
            n_c_states: number of states per component (used for normalization)
            graph_adj: adjacency matrix describing component dependencies
            graph_hidden_dim: hidden size of graph node embeddings
            graph_layers: number of GCN layers
            shared_conf: hidden layers for shared dueling head
            value_conf: hidden layers for value stream
            advantage_conf: hidden layers for advantage stream
            graph_dropout: dropout probability in graph encoder
        """
        super().__init__()
        self.n_components = n_components
        self.n_c_states = n_c_states
        self.graph_dropout = graph_dropout

        # ------------------------------------------------------------------
        # Graph encoder
        # ------------------------------------------------------------------
        if graph_layers < 1:
            raise ValueError('graph_layers must be at least 1')

        self.node_encoder = nn.Linear(1, graph_hidden_dim)
        self.graph_layers = nn.ModuleList([
            GcnLayer(graph_hidden_dim, graph_hidden_dim)
            for _ in range(graph_layers)
        ])

        # Build normalized adjacency once
        a = torch.tensor(graph_adj, dtype=torch.float32)
        if a.shape != (n_components, n_components):
            raise ValueError(f"graph_adj must have shape ({n_components}, {n_components}), got {tuple(a.shape)}")

        # Symmetric normalized adjacency with self-loops
        a = torch.where((a + a.T) > 0, 1.0, 0.0)
        a = a + torch.eye(n_components)
        degree = torch.sum(a, dim=1, keepdim=False)
        d_inv_sqrt = torch.pow(degree, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
        d_mat = torch.diag(d_inv_sqrt)
        a_norm = d_mat @ a @ d_mat
        self.register_buffer('a_norm', a_norm)

        # ------------------------------------------------------------------
        # Dueling head (kept similar to original MLP dueling net)
        # ------------------------------------------------------------------
        self.n_layers_shared = len(shared_conf)
        self.n_layers_value = len(value_conf)
        self.n_layers_advantage = len(advantage_conf)

        self.m_shared = nn.ModuleList()
        self.m_value = nn.ModuleList()
        self.m_advantage = nn.ModuleList()

        flat_dim = n_components * graph_hidden_dim

        self.m_shared.append(nn.Linear(flat_dim, shared_conf[0]))
        for i in range(1, self.n_layers_shared):
            self.m_shared.append(nn.Linear(shared_conf[i - 1], shared_conf[i]))

        self.m_value.append(nn.Linear(shared_conf[-1], value_conf[0]))
        for i in range(1, self.n_layers_value):
            self.m_value.append(nn.Linear(value_conf[i - 1], value_conf[i]))
        self.m_value.append(nn.Linear(value_conf[-1], 1))

        self.m_advantage.append(nn.Linear(shared_conf[-1], advantage_conf[0]))
        for i in range(1, self.n_layers_advantage):
            self.m_advantage.append(nn.Linear(advantage_conf[i - 1], advantage_conf[i]))
        self.m_advantage.append(nn.Linear(advantage_conf[-1], n_outputs))

    def _encode_graph(self, state):
        # state: [B, n_components]
        x = (state / max(1, self.n_c_states - 1)).unsqueeze(-1)
        h = F.relu(self.node_encoder(x))

        # GCN propagation
        for layer in self.graph_layers:
            h = F.relu(layer(h, self.a_norm))
            if self.graph_dropout > 0.0:
                h = F.dropout(h, p=self.graph_dropout, training=self.training)

        return h.reshape(h.size(0), -1)

    def forward(self, state):
        # Graph encoding
        x = self._encode_graph(state)

        # Shared module
        x = F.relu(self.m_shared[0](x))
        for i in range(1, self.n_layers_shared):
            x = F.relu(self.m_shared[i](x))

        # Value stream
        v = F.relu(self.m_value[0](x))
        for i in range(1, self.n_layers_value):
            v = F.relu(self.m_value[i](v))
        v = self.m_value[-1](v)

        # Advantage stream
        a = F.relu(self.m_advantage[0](x))
        for i in range(1, self.n_layers_advantage):
            a = F.relu(self.m_advantage[i](a))
        a = self.m_advantage[-1](a)

        # Dueling aggregation
        a_mean = torch.mean(a, dim=1, keepdim=True)
        q = v + a - a_mean

        return q
