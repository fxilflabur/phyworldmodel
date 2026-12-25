import numpy as np
import torch
from torch import nn


class GraphLayers(nn.Module):
    def __init__(self, n_nodes, edge_src, edge_dst, node_dim, edge_dim, hidden=96, layers=2):
        super().__init__()
        self.n_nodes = n_nodes
        self.hidden = hidden
        ds, dd, pmap = [], [], []
        for i, (a, b) in enumerate(zip(edge_src, edge_dst)):
            ds.extend([int(a), int(b)])
            dd.extend([int(b), int(a)])
            pmap.extend([i, i])
        self.register_buffer("ds", torch.tensor(ds, dtype=torch.long))
        self.register_buffer("dd", torch.tensor(dd, dtype=torch.long))
        self.register_buffer("pmap", torch.tensor(pmap, dtype=torch.long))
        self.node_enc = nn.Sequential(nn.Linear(node_dim, hidden), nn.ReLU())
        self.edge_enc = nn.Sequential(nn.Linear(edge_dim, 64), nn.ReLU())
        self.msg = nn.ModuleList([nn.Sequential(nn.Linear(hidden * 2 + 64, hidden), nn.ReLU(), nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.cells = nn.ModuleList([nn.GRUCell(hidden, hidden) for _ in range(layers)])

    def forward(self, nx, ex):
        B = nx.shape[0]
        h = self.node_enc(nx)
        e = self.edge_enc(ex)
        for msg, cell in zip(self.msg, self.cells):
            m = msg(torch.cat([h[:, self.ds], h[:, self.dd], e[:, self.pmap]], dim=-1))
            agg = torch.zeros_like(h)
            agg.index_add_(1, self.dd, m)
            deg = torch.zeros(B, self.n_nodes, 1, device=h.device, dtype=h.dtype)
            deg.index_add_(1, self.dd, torch.ones(B, self.ds.numel(), 1, device=h.device, dtype=h.dtype))
            h = cell((agg / deg.clamp_min(1)).reshape(B * self.n_nodes, self.hidden), h.reshape(B * self.n_nodes, self.hidden)).reshape(B, self.n_nodes, self.hidden)
        return h, e


class FineFractureNet(nn.Module):
    def __init__(self, edge_src, edge_dst, lr, hidden=96):
        super().__init__()
        self.g = GraphLayers(144, edge_src, edge_dst, 6, 5, hidden, layers=2)
        center_idx = [r * 12 + c for r in range(4, 8) for c in range(4, 8)]
        self.register_buffer("center_idx", torch.tensor(center_idx, dtype=torch.long))
        self.register_buffer("pair_src", torch.tensor(edge_src, dtype=torch.long))
        self.register_buffer("pair_dst", torch.tensor(edge_dst, dtype=torch.long))
        self.pos_head = nn.Sequential(nn.Linear(hidden + 2, 64), nn.ReLU(), nn.Linear(64, 2))
        self.dmg_head = nn.Sequential(nn.Linear(hidden + 5, 64), nn.ReLU(), nn.Linear(64, 1))
        self.new_head = nn.Sequential(nn.Linear(hidden + 5, 64), nn.ReLU(), nn.Linear(64, 1))
        self.dt = 4 * 0.12

    def forward(self, nx, ex):
        h, _ = self.g(nx, ex)
        center_h = h[:, self.center_idx]
        center_pos = nx[:, self.center_idx, :2]
        center_vel = nx[:, self.center_idx, 2:4]
        pos_pred = center_pos + center_vel * (self.dt / 5.0) + self.pos_head(torch.cat([center_h, center_pos], dim=-1))
        ph = 0.5 * (h[:, self.pair_src] + h[:, self.pair_dst])
        gate = torch.sigmoid(self.dmg_head(torch.cat([ph, ex], dim=-1))).squeeze(-1)
        d_now = ex[:, :, 3]
        d_next = d_now + (1.0 - d_now) * gate * 0.5
        p_new = torch.sigmoid(self.new_head(torch.cat([ph, ex], dim=-1))).squeeze(-1)
        return pos_pred, p_new, d_next


class CoarseNet(nn.Module):
    def __init__(self, hidden=96):
        super().__init__()
        es, ed = [], []
        for r in range(10):
            for c in range(10):
                i = r * 10 + c
                if c < 9:
                    es.extend([i, i + 1]); ed.extend([i + 1, i])
                if r < 9:
                    es.extend([i, i + 10]); ed.extend([i + 10, i])
        # GraphLayers expects unique undirected pairs; build upper triangle pairs.
        pairs = sorted({tuple(sorted((a, b))) for a, b in zip(es, ed)})
        self.ps = torch.tensor([a for a, _ in pairs], dtype=torch.long)
        self.pd = torch.tensor([b for _, b in pairs], dtype=torch.long)
        self.register_buffer("ps_reg", self.ps)
        self.register_buffer("pd_reg", self.pd)
        self.g = GraphLayers(100, self.ps.numpy(), self.pd.numpy(), 7, 3, hidden, layers=2)
        self.out = nn.Sequential(nn.Linear(hidden + 2, 128), nn.ReLU(), nn.Linear(128, 4))

    def forward(self, nx):
        pos = nx[:, :, :2]
        rel = nx[:, self.pd_reg, :2] - nx[:, self.ps_reg, :2]
        ex = torch.cat([rel, rel.norm(dim=-1, keepdim=True)], dim=-1)
        h, _ = self.g(nx, ex)
        out = self.out(torch.cat([h, pos], dim=-1))
        pos_next = pos + out[:, :, :2]
        vel_next = nx[:, :, 2:4] + out[:, :, 2:]
        return pos_next, vel_next


class RiskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class EventTransformer(nn.Module):
    def __init__(self, d_model=128, layers=4, heads=8, max_len=32):
        super().__init__()
        self.inp = nn.Linear(8, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=256, batch_first=True, dropout=0.1)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.type_head = nn.Linear(d_model, 2)
        self.pay_head = nn.Linear(d_model, 6)

    def forward(self, seq):
        h = self.inp(seq) + self.pos[:, :seq.shape[1]]
        h = self.enc(h)[:, -1]
        return self.type_head(h), self.pay_head(h)
