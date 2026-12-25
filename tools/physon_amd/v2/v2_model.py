import torch
from torch import nn


class EdgeQKVLayer(nn.Module):
    """Multi-head QKV attention with edge features in K/V and an explicit physical bias term."""

    def __init__(self, node_dim, edge_dim, hidden=96, heads=4, edge_bias_dim=4):
        super().__init__()
        assert hidden % heads == 0
        self.h = hidden
        self.heads = heads
        self.dk = hidden // heads
        self.q_proj = nn.Linear(node_dim, hidden)
        self.k_proj = nn.Linear(hidden + edge_dim, hidden)
        self.v_proj = nn.Linear(hidden + edge_dim, hidden)
        self.bias_proj = nn.Linear(edge_bias_dim, heads)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.ReLU(), nn.Linear(hidden * 2, hidden))
        self.edge_encode = nn.Sequential(nn.Linear(edge_dim, hidden), nn.ReLU())

    def forward(self, h, ex, edge_src, edge_dst):
        # Directed pairs: both directions for each undirected bond
        es = torch.cat([edge_src, edge_dst])
        ed = torch.cat([edge_dst, edge_src])
        ex_d = torch.cat([ex, ex], dim=1)  # B,2L,edge_dim
        B = h.shape[0]
        E = es.shape[0]
        he = ex_d
        q = self.q_proj(h).view(B, h.shape[1], self.heads, self.dk).transpose(1, 2)  # B,H,N,dk
        k = self.k_proj(torch.cat([h[:, es], he], dim=-1)).view(B, E, self.heads, self.dk).permute(0, 2, 1, 3)  # B,H,2L,dk
        v = self.v_proj(torch.cat([h[:, es], he], dim=-1)).view(B, E, self.heads, self.dk).permute(0, 2, 1, 3)
        # Compute scores by pairing q at target node ed with k on directed edge e
        q_t = q[:, :, ed]  # B,H,2L,dk
        scores = (q_t * k).sum(-1) / (self.dk ** 0.5)
        # Physical bias from edge attributes (active, strain, damage, load proxy)
        bias_feats = torch.stack([ex_d[:, :, 0], ex_d[:, :, 2], ex_d[:, :, 3], ex_d[:, :, 4]], dim=-1)
        scores = scores + self.bias_proj(bias_feats).permute(0, 2, 1) * 0.2
        # Scatter softmax into dense matrix (N is small: 144), then gather back to directed edges
        dense = torch.full((B, self.heads, h.shape[1], h.shape[1]), -1e4, device=h.device, dtype=h.dtype)
        dense[:, :, ed, es] = scores
        attn = torch.softmax(dense, dim=-1)
        w = attn[:, :, ed, es]  # B,H,2L
        out = torch.zeros(B, self.heads, h.shape[1], self.dk, device=h.device, dtype=h.dtype)
        out.index_add_(2, ed, w.unsqueeze(-1) * v)
        out = out.permute(0, 2, 1, 3).reshape(B, h.shape[1], self.h)
        h = self.norm1(h + out)
        h = self.norm2(h + self.ff(h))
        return h


class FineFractureQKVNet(nn.Module):
    """Residual new-break predictor on top of a logistic strain baseline, with Edge-QKV layers."""

    def __init__(self, edge_src, edge_dst, hidden=96):
        super().__init__()
        self.register_buffer("edge_src", torch.tensor(edge_src, dtype=torch.long))
        self.register_buffer("edge_dst", torch.tensor(edge_dst, dtype=torch.long))
        self.in_proj = nn.Linear(6, 96)
        self.l1 = EdgeQKVLayer(96, 6, hidden=hidden, heads=4)
        self.l2 = EdgeQKVLayer(96, 6, hidden=hidden, heads=4)
        self.delta_head = nn.Sequential(nn.Linear(hidden + 6, 64), nn.ReLU(), nn.Linear(64, 1))
        self.dmg_head = nn.Sequential(nn.Linear(hidden + 6, 64), nn.ReLU(), nn.Linear(64, 1))
        self.ls = torch.tensor(edge_src, dtype=torch.long)
        self.ld = torch.tensor(edge_dst, dtype=torch.long)

    def forward(self, nx, ex):
        h = self.in_proj(nx)
        es, ed = self.edge_src, self.edge_dst
        h = self.l1(h, ex, es, ed)
        h = self.l2(h, ex, es, ed)
        ph = 0.5 * (h[:, self.ls.to(h.device)] + h[:, self.ld.to(h.device)])
        delta = self.delta_head(torch.cat([ph, ex], dim=-1)).squeeze(-1)
        base_logit = ex[:, :, 5]
        p_new = torch.sigmoid(base_logit + delta)
        gate = torch.sigmoid(self.dmg_head(torch.cat([ph, ex], dim=-1))).squeeze(-1)
        d_now = ex[:, :, 3]
        d_next = d_now + (1.0 - d_now) * gate * 0.5
        return p_new, d_next, delta


class BenefitAttentionNet(nn.Module):
    def __init__(self, in_dim=12):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)
