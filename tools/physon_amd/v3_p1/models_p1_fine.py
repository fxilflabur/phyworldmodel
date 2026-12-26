"""P1-A Fine Fracture Models: Discrete-Time Survival Head + Coupled Damage + DualStream(EdgeDiff + EdgeQKV) + D4 Aug.

All 6 capacity-matched arms (~165K-205K params) return `(h_logits, d_next, delta_h)` where:
  - `h_logits`: [B, E, 4] step-wise fracture hazard logits anchored at `base_logit - ln(4)`
  - `p_any = 1 - prod_{k=1}^4 (1 - sigmoid(h_logits_k))` (exact monotonic 4-step break probability!)
  - `d_next = p_any * 1.0 + (1 - p_any) * (d_now + (1 - d_now) * g_surv)` (strictly in [d_now, 1], break => dmg=1!)

Arms:
  1. `P1_L2_BaseRef`      : P0 L2_EdgeMLP features (no P1 phys feats) + survival head + unweighted NLL
  2. `P1_L2_PhysFeat`     : Pure per-edge MLP (ZERO message passing) + ALL 20 P1 phys feats + survival + D4
  3. `P1_Dual_MP`         : DualStream(EdgeDiff-Skip + 2-layer Graph MP) + ALL 20 P1 phys feats + survival + D4
  4. `P1_Dual_QKV`        : DualStream(EdgeDiff-Skip + 2-layer 4-head EdgeQKV) + ALL 20 P1 phys feats + survival + D4
  5. `P1_Dual_QKV_NoD4`   : Identical to `P1_Dual_QKV` WITHOUT D4 equivariant augmentation
  6. `P1_Oracle_DualQKV`  : `P1_Dual_QKV` + ground-truth hidden `[b_crit*10, (stretch-b_crit)*10, b_stiff]`
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

LOG4 = math.log(4.0)


def apply_d4_batch(nx, ex, orc, ystep, yd, d4_node_gather, d4_edge_gather, d4_R, d4_nem_sign, g_idx: int):
    """Apply exact D4 dihedral symmetry `g_idx in 0..7` to a full GPU mini-batch (zero CPU copy!)."""
    if g_idx == 0:
        return nx, ex, orc, ystep, yd
    ng = d4_node_gather[g_idx]
    eg = d4_edge_gather[g_idx]
    R_t = d4_R[g_idx].T.to(nx.dtype)
    ns = d4_nem_sign[g_idx].to(ex.dtype)

    nx_t = nx[:, ng].clone()
    nx_t[:, :, 0:2] = nx_t[:, :, 0:2] @ R_t  # npos (only used by BaseRef if ever augmented)
    nx_t[:, :, 2:4] = nx_t[:, :, 2:4] @ R_t  # vel/5 rotated exactly by R_g!

    ex_t = ex[:, eg].clone()
    ex_t[:, :, 16] = ex_t[:, :, 16] * ns[0]  # cos(2theta) exact D4 transform
    ex_t[:, :, 17] = ex_t[:, :, 17] * ns[1]  # sin(2theta) exact D4 transform

    orc_t = orc[:, eg] if orc is not None else None
    ys_t = ystep[:, eg] if ystep is not None else None
    yd_t = yd[:, eg] if yd is not None else None
    return nx_t, ex_t, orc_t, ys_t, yd_t


def survival_prob_and_logit(h_logits: torch.Tensor):
    """Exact monotonic 4-step break prob `p_any`, log-odds `logit_any`, and survival risk score `risk` in [0, 4]."""
    hl = h_logits.float()
    neg_log_surv_step = F.softplus(hl)              # [B, E, 4] = -log(1 - h_k)
    cum_neg_log_s = torch.cumsum(neg_log_surv_step, dim=-1)  # [B, E, 4] = -log(S_k)
    A = cum_neg_log_s[:, :, -1]                     # -log(S_4) > 0
    p_any = -torch.expm1(-A)                        # 1 - S_4 in (0, 1)
    # Exact log-odds log(exp(A) - 1) without overflow
    logit_any = torch.where(A < 18.0, torch.log(torch.expm1(A.clamp_min(1e-7))), A)
    # Expected cumulative fracture risk over steps 1..4 = sum_{k=1}^4 (1 - S_k)
    risk = (-torch.expm1(-cum_neg_log_s)).sum(dim=-1)
    return p_any, logit_any, risk


def survival_coupled_loss(h_logits: torch.Tensor, d_next: torch.Tensor, delta_h: torch.Tensor, y_step: torch.Tensor, yd: torch.Tensor, mask: torch.Tensor):
    """Exact unweighted discrete-time survival NLL + coupled damage L1 + light residual L2."""
    hl = h_logits.float()
    sp_pos = F.softplus(hl)
    sp_neg = F.softplus(-hl)
    steps = torch.arange(1, 5, device=hl.device).view(1, 1, 4)
    ys = y_step.long().unsqueeze(-1)
    surv_m = ((ys == 0) | (steps < ys)).float()
    brk_m = (steps == ys).float()
    nll_bond = (surv_m * sp_pos + brk_m * sp_neg).sum(dim=-1)  # [B, E]
    mf = mask.float()
    denom = mf.sum().clamp_min(1.0)
    nll = (nll_bond * mf).sum() / denom
    dmg_l1 = ((d_next.float() - yd.float()).abs() * mf).sum() / denom
    reg = ((delta_h.float() ** 2).mean(dim=-1) * mf).sum() / denom
    return nll + 0.15 * dmg_l1 + 0.0005 * reg, nll.detach(), dmg_l1.detach()


def _coupled_outputs(base_logit: torch.Tensor, d_now: torch.Tensor, delta_h: torch.Tensor, dmg_raw: torch.Tensor):
    h_logits = (base_logit.float().unsqueeze(-1) - LOG4) + delta_h.float()
    A = F.softplus(h_logits).sum(dim=-1)
    p_any = -torch.expm1(-A)
    g_surv = torch.sigmoid(dmg_raw.float())
    d_n = d_now.float()
    d_surv = d_n + (1.0 - d_n) * g_surv
    d_next = p_any + (1.0 - p_any) * d_surv
    return h_logits, d_next, delta_h


class P1L2BaseRef(nn.Module):
    """P0 L2_EdgeMLP features (exact 18-dim P0 input) + P1 discrete survival head + coupled damage."""

    def __init__(self, edge_src, edge_dst, width=256):
        super().__init__()
        self.register_buffer("ls", torch.as_tensor(edge_src, dtype=torch.long))
        self.register_buffer("ld", torch.as_tensor(edge_dst, dtype=torch.long))
        self.enc = nn.Sequential(
            nn.Linear(18, width), nn.LayerNorm(width), nn.ReLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.ReLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.ReLU(),
        )
        self.h_head = nn.Sequential(nn.Linear(width + 6, 64), nn.ReLU(), nn.Linear(64, 4))
        self.d_head = nn.Sequential(nn.Linear(width + 6, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, nx, ex, orc=None):
        # Exact P0 6-dim node features: [npos_x, npos_y, vel_x/5, vel_y/5, node_dmg, 1.0]
        nx6 = torch.cat((nx[:, :, 0:5], torch.ones_like(nx[:, :, 0:1])), dim=-1)
        ex6 = ex[:, :, 0:6]
        nu, nv = nx6[:, self.ls], nx6[:, self.ld]
        feat = torch.cat((ex6, 0.5 * (nu + nv), (nv - nu).abs()), dim=-1)
        h = self.enc(feat)
        inp = torch.cat((h, ex6), dim=-1)
        return _coupled_outputs(ex6[:, :, 5], ex6[:, :, 3], self.h_head(inp), self.d_head(inp).squeeze(-1))


class P1L2PhysFeat(nn.Module):
    """Anti-strawman per-edge residual MLP (ZERO message passing) + ALL 20 P1 phys feats (no raw coords!) + survival."""

    def __init__(self, edge_src, edge_dst, width=256):
        super().__init__()
        self.register_buffer("ls", torch.as_tensor(edge_src, dtype=torch.long))
        self.register_buffer("ld", torch.as_tensor(edge_dst, dtype=torch.long))
        # Node scalar+vel features (cols 2..8 = 6 dims, ZERO raw coordinates!):
        # Edge input: ex(20) + 0.5*(nu+nv)(6) + |nv-nu|(6) = 32 dims
        self.enc = nn.Sequential(
            nn.Linear(32, width), nn.LayerNorm(width), nn.ReLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.ReLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.ReLU(),
        )
        self.h_head = nn.Sequential(nn.Linear(width + 20, 64), nn.ReLU(), nn.Linear(64, 4))
        self.d_head = nn.Sequential(nn.Linear(width + 20, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, nx, ex, orc=None):
        nx_p = nx[:, :, 2:8]  # strictly NO (npos_x, npos_y) coordinates!
        nu, nv = nx_p[:, self.ls], nx_p[:, self.ld]
        feat = torch.cat((ex, 0.5 * (nu + nv), (nv - nu).abs()), dim=-1)
        h = self.enc(feat)
        inp = torch.cat((h, ex), dim=-1)
        return _coupled_outputs(ex[:, :, 5], ex[:, :, 3], self.h_head(inp), self.d_head(inp).squeeze(-1))


class P1DualMP(nn.Module):
    """Dual-Stream: Exact Pairwise EdgeDiff-Skip + 2-Layer Local Graph MP (~185K params, ZERO raw coords!)."""

    def __init__(self, edge_src, edge_dst, hidden=80, edge_h=64, skip_w=128, layers=2):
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

        # Stream 1: Exact pairwise Edge-Difference skip stream
        self.skip_enc = nn.Sequential(
            nn.Linear(32, skip_w), nn.LayerNorm(skip_w), nn.ReLU(),
            nn.Linear(skip_w, skip_w), nn.LayerNorm(skip_w), nn.ReLU(),
        )
        # Stream 2: 2-layer local neighborhood MP
        self.node_enc = nn.Sequential(nn.Linear(6, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.edge_enc = nn.Sequential(nn.Linear(20, edge_h), nn.LayerNorm(edge_h), nn.ReLU())
        self.msg = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden * 2 + edge_h, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            for _ in range(layers)
        ])
        self.cells = nn.ModuleList([nn.GRUCell(hidden, hidden) for _ in range(layers)])

        head_in = skip_w + hidden * 2 + 20  # [e_skip, 0.5*(hu+hv), |hv-hu|, ex]
        self.h_head = nn.Sequential(nn.Linear(head_in, 80), nn.ReLU(), nn.Linear(80, 4))
        self.d_head = nn.Sequential(nn.Linear(head_in, 80), nn.ReLU(), nn.Linear(80, 1))

    def forward(self, nx, ex, orc=None):
        B = nx.shape[0]
        nx_p = nx[:, :, 2:8]
        nu, nv = nx_p[:, self.ls], nx_p[:, self.ld]
        e_skip = self.skip_enc(torch.cat((ex, 0.5 * (nu + nv), (nv - nu).abs()), dim=-1))

        h = self.node_enc(nx_p)
        e = self.edge_enc(ex)
        e_dir = torch.cat((e, e), dim=1)
        for msg, cell in zip(self.msg, self.cells):
            m = msg(torch.cat((h[:, self.ds], h[:, self.dd], e_dir), dim=-1)).to(h.dtype)
            agg = torch.zeros_like(h)
            agg.index_add_(1, self.dd, m)
            agg = agg * self.inv_deg.to(h.dtype)
            h = cell(agg.reshape(B * self.n_nodes, self.hidden), h.reshape(B * self.n_nodes, self.hidden)).reshape(B, self.n_nodes, self.hidden)
        hu, hv = h[:, self.ls], h[:, self.ld]
        inp = torch.cat((e_skip, 0.5 * (hu + hv), (hv - hu).abs(), ex), dim=-1)
        return _coupled_outputs(ex[:, :, 5], ex[:, :, 3], self.h_head(inp), self.d_head(inp).squeeze(-1))


class EdgeQKVLayerV3(nn.Module):
    """Edge-Conditioned 4-head QKV attention with rich physical edge bias (BF16-safe)."""

    def __init__(self, hidden=80, edge_dim=20, heads=4):
        super().__init__()
        assert hidden % heads == 0
        self.h = hidden
        self.heads = heads
        self.dk = hidden // heads
        self.q_proj = nn.Linear(hidden, hidden)
        self.k_proj = nn.Linear(hidden + edge_dim, hidden)
        self.v_proj = nn.Linear(hidden + edge_dim, hidden)
        # Physical bias uses: active(0), stretch(2), dmg(3), rest(4), d_rate4(6), v_open(11), eps_proj(13), cos2th(16), sin2th(17)
        self.bias_proj = nn.Linear(9, heads)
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
        b_idx = (0, 2, 3, 4, 6, 11, 13, 16, 17)
        bias_feats = ex_d[:, :, b_idx]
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


class P1DualQKV(nn.Module):
    """Flagship P1-A Dual-Stream: Pairwise EdgeDiff-Skip + 2-Layer 4-Head EdgeQKV (~190K params, ZERO raw coords!)."""

    def __init__(self, edge_src, edge_dst, hidden=80, skip_w=128, oracle: bool = False):
        super().__init__()
        self.oracle = oracle
        edge_dim = 23 if oracle else 20
        ls_t = torch.as_tensor(edge_src, dtype=torch.long)
        ld_t = torch.as_tensor(edge_dst, dtype=torch.long)
        self.register_buffer("ls", ls_t)
        self.register_buffer("ld", ld_t)
        self.register_buffer("es", torch.cat((ls_t, ld_t)))
        self.register_buffer("ed", torch.cat((ld_t, ls_t)))

        self.skip_enc = nn.Sequential(
            nn.Linear(edge_dim + 12, skip_w), nn.LayerNorm(skip_w), nn.ReLU(),
            nn.Linear(skip_w, skip_w), nn.LayerNorm(skip_w), nn.ReLU(),
        )
        self.node_enc = nn.Sequential(nn.Linear(6, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.l1 = EdgeQKVLayerV3(hidden=hidden, edge_dim=edge_dim, heads=4)
        self.l2 = EdgeQKVLayerV3(hidden=hidden, edge_dim=edge_dim, heads=4)

        head_in = skip_w + hidden * 2 + edge_dim
        self.h_head = nn.Sequential(nn.Linear(head_in, 80), nn.ReLU(), nn.Linear(80, 4))
        self.d_head = nn.Sequential(nn.Linear(head_in, 80), nn.ReLU(), nn.Linear(80, 1))

    def forward(self, nx, ex, orc=None):
        ex_in = torch.cat((ex, orc), dim=-1) if self.oracle else ex
        nx_p = nx[:, :, 2:8]  # strictly NO (npos_x, npos_y) coordinates!
        nu, nv = nx_p[:, self.ls], nx_p[:, self.ld]
        e_skip = self.skip_enc(torch.cat((ex_in, 0.5 * (nu + nv), (nv - nu).abs()), dim=-1))

        h = self.node_enc(nx_p)
        h = self.l1(h, ex_in, self.es, self.ed)
        h = self.l2(h, ex_in, self.es, self.ed)
        hu, hv = h[:, self.ls], h[:, self.ld]
        inp = torch.cat((e_skip, 0.5 * (hu + hv), (hv - hu).abs(), ex_in), dim=-1)
        return _coupled_outputs(ex[:, :, 5], ex[:, :, 3], self.h_head(inp), self.d_head(inp).squeeze(-1))


def build_p1_fine_model(arm: str, ls, ld):
    if arm == "P1_L2_BaseRef":
        return P1L2BaseRef(ls, ld, width=256), False  # no D4 (exact P0 baseline reference)
    if arm == "P1_L2_PhysFeat":
        return P1L2PhysFeat(ls, ld, width=256), True
    if arm == "P1_Dual_MP":
        return P1DualMP(ls, ld, hidden=80, edge_h=64, skip_w=128, layers=2), True
    if arm == "P1_Dual_QKV":
        return P1DualQKV(ls, ld, hidden=80, skip_w=128, oracle=False), True
    if arm == "P1_Dual_QKV_NoD4":
        return P1DualQKV(ls, ld, hidden=80, skip_w=128, oracle=False), False
    if arm == "P1_Oracle_DualQKV":
        return P1DualQKV(ls, ld, hidden=80, skip_w=128, oracle=True), True
    raise ValueError(f"Unknown P1-A arm: {arm}")
