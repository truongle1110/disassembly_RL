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
        # x: [B, N, Fin]
        support = torch.matmul(x, self.weight)
        out = torch.einsum('ij,bjf->bif', a_norm, support)
        if self.bias is not None:
            out = out + self.bias
        return out


class TemporalGraphDuelingNet(nn.Module):
    def __init__(
            self,
            n_components,
            n_outputs,
            n_c_states,
            graph_adj,
            graph_hidden_dim,
            graph_layers,
            temporal_window,
            shared_conf,
            value_conf,
            advantage_conf,
            graph_dropout=0.0):
        """
        Dueling Q-network with temporal graph encoder inspired by A3TGCN2.

        Input shape: [B, T, N], where
          B = batch size, T = temporal window, N = n_components.
        """
        super().__init__()
        self.n_components = n_components
        self.n_c_states = n_c_states
        self.temporal_window = temporal_window
        self.graph_dropout = graph_dropout

        if graph_layers < 1:
            raise ValueError('graph_layers must be at least 1')
        if temporal_window < 1:
            raise ValueError('temporal_window must be at least 1')

        self.node_encoder = nn.Linear(1, graph_hidden_dim)
        self.graph_layers = nn.ModuleList([
            GcnLayer(graph_hidden_dim, graph_hidden_dim)
            for _ in range(graph_layers)
        ])

        # Temporal attention and recurrent fusion (A3TGCN-like)
        self.temporal_attn = nn.Linear(graph_hidden_dim, 1)
        self.temporal_gru = nn.GRU(
            input_size=graph_hidden_dim,
            hidden_size=graph_hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        a = torch.tensor(graph_adj, dtype=torch.float32)
        if a.shape != (n_components, n_components):
            raise ValueError(f"graph_adj must have shape ({n_components}, {n_components}), got {tuple(a.shape)}")

        a = torch.where((a + a.T) > 0, 1.0, 0.0)
        a = a + torch.eye(n_components)
        degree = torch.sum(a, dim=1, keepdim=False)
        d_inv_sqrt = torch.pow(degree, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
        d_mat = torch.diag(d_inv_sqrt)
        a_norm = d_mat @ a @ d_mat
        self.register_buffer('a_norm', a_norm)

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

    def _encode_one_step(self, state_t):
        # state_t: [B, N]
        x = (state_t / max(1, self.n_c_states - 1)).unsqueeze(-1)
        h = F.relu(self.node_encoder(x))
        for layer in self.graph_layers:
            h = F.relu(layer(h, self.a_norm))
            if self.graph_dropout > 0.0:
                h = F.dropout(h, p=self.graph_dropout, training=self.training)
        return h

    def _encode_temporal_graph(self, state_seq):
        # state_seq: [B, T, N]
        b, t, _ = state_seq.shape
        if t != self.temporal_window:
            raise ValueError(f'Expected temporal window {self.temporal_window}, got {t}')

        h_steps = []
        for i in range(t):
            h_steps.append(self._encode_one_step(state_seq[:, i, :]))  # [B, N, H]

        h_seq = torch.stack(h_steps, dim=1)  # [B, T, N, H]

        # A3TGCN-like temporal attention over T for each node
        attn_logits = self.temporal_attn(h_seq)  # [B, T, N, 1]
        attn_weights = torch.softmax(attn_logits, dim=1)
        h_attn = torch.sum(attn_weights * h_seq, dim=1)  # [B, N, H]

        # Temporal GRU fusion per node
        h_seq_nodes = h_seq.permute(0, 2, 1, 3).reshape(b * self.n_components, t, -1)  # [B*N, T, H]

        # Reduce cuDNN warning/overhead when RNN parameters become non-contiguous
        if h_seq_nodes.is_cuda:
            try:
                self.temporal_gru.flatten_parameters()
            except RuntimeError:
                pass

        h_gru, _ = self.temporal_gru(h_seq_nodes)
        h_last = h_gru[:, -1, :].reshape(b, self.n_components, -1)  # [B, N, H]

        h = 0.5 * (h_attn + h_last)
        return h.reshape(b, -1)

    def forward(self, state_seq):
        x = self._encode_temporal_graph(state_seq)

        x = F.relu(self.m_shared[0](x))
        for i in range(1, self.n_layers_shared):
            x = F.relu(self.m_shared[i](x))

        v = F.relu(self.m_value[0](x))
        for i in range(1, self.n_layers_value):
            v = F.relu(self.m_value[i](v))
        v = self.m_value[-1](v)

        a = F.relu(self.m_advantage[0](x))
        for i in range(1, self.n_layers_advantage):
            a = F.relu(self.m_advantage[i](a))
        a = self.m_advantage[-1](a)

        a_mean = torch.mean(a, dim=1, keepdim=True)
        q = v + a - a_mean
        return q
