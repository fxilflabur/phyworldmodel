"""P0 6-Arm Ladder Ablation Models (Strict Parameter-Count Parity ~150K across L2 / L3 / L4 / Oracle).

Ladder rungs:
  L0: Strain-only logistic regression (closed-form base_logit already in ex[:,:,5])
  L1: Linear logistic regression on ALL 6 edge features + endpoint node damage/speed (11 params)
  L2: Per-edge residual MLP on [ex, nx_u+nx_v, |nx_u-nx_v|] — NO message passing (~151K params)
  L3: 2-layer local message-passing GNN (v0.1 GraphLayers residual, NO QKV) (~153K params)
  L4: Exact v0.2 Edge-Conditioned QKV residual network (~149K params)
  Oracle: Exact L4 Edge-QKV with hidden ground-truth [b_crit*10, (stretch-b_crit)*10, b_stiff] (~152K params)

All arms return `(logits, d_next, delta)` where `logits = base_logit + delta` for clean
unweighted temperature/Platt calibration AND exact v0.2 weighted-BCE training parity!
"""
import torch
from torch import nn


class L1LogisticAllFeat(nn.Module):
    """Linear residual logistic regression using ALL edge features + endpoint damage/speed (11 params)."""

    def __init__(self, edge_src, edge_dst):
        super().__init__()
        self.register_buffer("ls", torch.as_tensor(edge_src, dtype=torch.long))
        self.register_buffer("ld", torch.as_tensor(edge_dst, dtype=torch.long))
        # Input: ex(6) + [dmg_sum, dmg_diff, spd_sum, spd_diff](4) = 10 dims
        self.lin = nn.Linear(10, 1)
        self.dmg_lin = nn.Linear(10, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, nx, ex, orc=None):
        nu, nv = nx[:, self.ls], nx[:, self.ld]
        du, dv = nu[:, :, 4:5], nv[:, :, 4:5]
        su = torch.linalg.vector_norm(nu[:, :, 2:4], dim=-1, keepdim=True)
        sv = torch.linalg.vector_norm(nv[:, :, 2:4], dim=-1, keepdim=True)
        feat = torch.cat((ex, du + dv, (du - dv).abs(), su + sv, (su - sv).abs()), dim=-1)
        delta = self.lin(feat).squeeze(-1)
        logits = ex[:, :, 5] + delta
        gate = torch.sigmoid(self.dmg_lin(feat)).squeeze(-1)
        d_now = ex[:, :, 3]
        d_next = d_now + (1.0 - d_now) * gate * 0.5
        return logits, d_next, delta


class L2EdgeMLPAllFeat(nn.Module):
    """Capacity-matched (~151K params) per-edge residual MLP — ZERO neighbor message passing."""

    def __init__(self, edge_src, edge_dst, width=256):
        super().__init__()
        self.register_buffer("ls", torch.as_tensor(edge_src, dtype=torch.long))
        self.register_buffer("ld", torch.as_tensor(edge_dst, dtype=torch.long))
        # Swap-invariant endpoint features: ex(6) + (nx_u+nx_v)(6) + |nx_u-nx_v|(6) = 18 dims
        self.enc = nn.Sequential(
            nn.Linear(18, width), nn.LayerNorm(width), nn.ReLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.ReLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.ReLU(),
        )
        self.delta_head = nn.Sequential(nn.Linear(width + 6, 64), nn.ReLU(), nn.Linear(64, 1))
        self.dmg_head = nn.Sequential(nn.Linear(width + 6, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, nx, ex, orc=None):
        nu, nv = nx[:, self.ls], nx[:, self.ld]
        feat = torch.cat((ex, 0.5 * (nu + nv), (nv - nu).abs()), dim=-1)
        h = self.enc(feat)
        delta = self.delta_head(torch.cat((h, ex), dim=-1)).squeeze(-1)
        logits = ex[:, :, 5] + delta
        gate = torch.sigmoid(self.dmg_head(torch.cat((h, ex), dim=-1))).squeeze(-1)
        d_now = ex[:, :, 3]
        d_next = d_now + (1.0 - d_now) * gate * 0.5
        return logits, d_next, delta


class L3FineMPNoQKV(nn.Module):
    """Capacity-matched (~153K params) 2-layer local message-passing GNN (v0.1 GraphLayers, NO QKV)."""

    def __init__(self, edge_src, edge_dst, hidden=80, edge_h=56, layers=2):
        super().__init__()
        self.n_nodes = 144
        self.hidden = hidden
        ls_t = torch.as_tensor(edge_src, dtype=torch.long)
        ld_t = torch.as_tensor(edge_dst, dtype=torch.long)
        self.register_buffer("ls", ls_t)
        self.register_buffer("ld", ld_t)
        ds = torch.cat((ls_t, ld_t))
        dd = torch.cat((ld_t, ls_t))
        self.register_buffer("ds", ds)
        self.register_buffer("dd", dd)
        deg = torch.zeros(self.n_nodes, dtype=torch.float32)
        deg.index_add_(0, dd, torch.ones(dd.numel(), dtype=torch.float32))
        self.register_buffer("inv_deg", (1.0 / deg.clamp_min(1.0))[None, :, None])

        self.node_enc = nn.Sequential(nn.Linear(6, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.edge_enc = nn.Sequential(nn.Linear(6, edge_h), nn.LayerNorm(edge_h), nn.ReLU())
        self.msg = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden * 2 + edge_h, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            for _ in range(layers)
        ])
        self.cells = nn.ModuleList([nn.GRUCell(hidden, hidden) for _ in range(layers)])
        self.delta_head = nn.Sequential(nn.Linear(hidden + 6, 64), nn.ReLU(), nn.Linear(64, 1))
        self.dmg_head = nn.Sequential(nn.Linear(hidden + 6, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, nx, ex, orc=None):
        B = nx.shape[0]
        h = self.node_enc(nx)
        e = self.edge_enc(ex)
        e_dir = torch.cat((e, e), dim=1)
        for msg, cell in zip(self.msg, self.cells):
            m = msg(torch.cat((h[:, self.ds], h[:, self.dd], e_dir), dim=-1)).to(h.dtype)
            agg = torch.zeros_like(h)
            agg.index_add_(1, self.dd, m)
            agg = agg * self.inv_deg.to(h.dtype)
            h = cell(agg.reshape(B * self.n_nodes, self.hidden), h.reshape(B * self.n_nodes, self.hidden)).reshape(B, self.n_nodes, self.hidden)
        ph = 0.5 * (h[:, self.ls] + h[:, self.ld])
        delta = self.delta_head(torch.cat((ph, ex), dim=-1)).squeeze(-1)
        logits = ex[:, :, 5] + delta
        gate = torch.sigmoid(self.dmg_head(torch.cat((ph, ex), dim=-1))).squeeze(-1)
        d_now = ex[:, :, 3]
        d_next = d_now + (1.0 - d_now) * gate * 0.5
        return logits, d_next, delta


class EdgeQKVLayer(nn.Module):
    """Exact v0.2 Edge-Conditioned multi-head QKV attention with physical edge bias."""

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

    def forward(self, h, ex, es, ed):
        B, N = h.shape[0], h.shape[1]
        E = es.shape[0]
        ex_d = torch.cat((ex, ex), dim=1)
        q = self.q_proj(h).view(B, N, self.heads, self.dk).transpose(1, 2)
        kv_in = torch.cat((h[:, es], ex_d), dim=-1)
        k = self.k_proj(kv_in).view(B, E, self.heads, self.dk).permute(0, 2, 1, 3)
        v = self.v_proj(kv_in).view(B, E, self.heads, self.dk).permute(0, 2, 1, 3)
        scores = (q[:, :, ed] * k).sum(-1) * (self.dk ** -0.5)
        bias_feats = torch.stack((ex_d[:, :, 0], ex_d[:, :, 2], ex_d[:, :, 3], ex_d[:, :, 4]), dim=-1)
        scores = scores + self.bias_proj(bias_feats).permute(0, 2, 1) * 0.2
        dense = torch.full((B, self.heads, N, N), -1e4, device=h.device, dtype=scores.dtype)
        dense[:, :, ed, es] = scores
        attn = torch.softmax(dense, dim=-1)
        w = attn[:, :, ed, es].to(v.dtype)
        out = torch.zeros(B, self.heads, N, self.dk, device=h.device, dtype=v.dtype)
        out.index_add_(2, ed, w.unsqueeze(-1) * v)
        out = out.permute(0, 2, 1, 3).reshape(B, N, self.h)
        h = self.norm1(h + out)
        h = self.norm2(h + self.ff(h))
        return h


class L4FineQKV(nn.Module):
    """Exact v0.2 FineFractureQKVNet (~149K params), also supporting Oracle mode (edge_dim=9)."""

    def __init__(self, edge_src, edge_dst, hidden=96, oracle: bool = False):
        super().__init__()
        self.oracle = oracle
        edge_dim = 9 if oracle else 6
        ls_t = torch.as_tensor(edge_src, dtype=torch.long)
        ld_t = torch.as_tensor(edge_dst, dtype=torch.long)
        self.register_buffer("ls", ls_t)
        self.register_buffer("ld", ld_t)
        self.register_buffer("es", torch.cat((ls_t, ld_t)))
        self.register_buffer("ed", torch.cat((ld_t, ls_t)))

        self.in_proj = nn.Linear(6, hidden)
        self.l1 = EdgeQKVLayer(hidden, edge_dim, hidden=hidden, heads=4)
        self.l2 = EdgeQKVLayer(hidden, edge_dim, hidden=hidden, heads=4)
        self.delta_head = nn.Sequential(nn.Linear(hidden + edge_dim, 64), nn.ReLU(), nn.Linear(64, 1))
        self.dmg_head = nn.Sequential(nn.Linear(hidden + edge_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, nx, ex, orc=None):
        ex_in = torch.cat((ex, orc), dim=-1) if self.oracle else ex
        h = self.in_proj(nx)
        h = self.l1(h, ex_in, self.es, self.ed)
        h = self.l2(h, ex_in, self.es, self.ed)
        ph = 0.5 * (h[:, self.ls] + h[:, self.ld])
        delta = self.delta_head(torch.cat((ph, ex_in), dim=-1)).squeeze(-1)
        logits = ex[:, :, 5] + delta
        gate = torch.sigmoid(self.dmg_head(torch.cat((ph, ex_in), dim=-1))).squeeze(-1)
        d_now = ex[:, :, 3]
        d_next = d_now + (1.0 - d_now) * gate * 0.5
        return logits, d_next, delta


def build_arm_model(arm: str, ls, ld):
    if arm == "L1_Logistic_AllFeat":
        return L1LogisticAllFeat(ls, ld)
    if arm == "L2_EdgeMLP_AllFeat":
        return L2EdgeMLPAllFeat(ls, ld, width=256)
    if arm == "L3_FineMP_NoQKV":
        return L3FineMPNoQKV(ls, ld, hidden=80, edge_h=56, layers=2)
    if arm == "L4_FineQKV_v02":
        return L4FineQKV(ls, ld, hidden=96, oracle=False)
    if arm == "Oracle_WithBCrit":
        return L4FineQKV(ls, ld, hidden=96, oracle=True)
    raise ValueError(f"Unknown arm: {arm}")
