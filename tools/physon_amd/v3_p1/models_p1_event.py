"""P1-B Anti-Collapse Event Transformer Models (5 Controlled Ablation Arms on 1,024 Leak-Free Scenes).

Fixes all three compounding collapse causes identified in v0.2 audit §6:
  1. Explicit physical clock & actuation schedule `clock_tok[t]` (t_norm, ramp_phase, in_hold, time_since_ramp, strain_rate, load_mode)
  2. Straight-Through / argmax HARD token feedback (replacing out-of-distribution soft-softmax feedback)
  3. Block Non-Autoregressive (Block-NAR, block=8) & Full-NAR (block=48) decoding conditioned on known future actuation clock
  4. Phase-balanced classification loss + dedicated break count-rate head + presence-masked spatial (cx, cy) loss

Arms:
  - `E0_v02_SoftAR_NoClock` : Exact v0.2 recipe (no clock, soft feedback, unweighted CE, unmasked origin)
  - `E1_Clock_SoftAR`       : + clock + phase-balanced loss + presence-masked pos, STILL soft feedback
  - `E2_Clock_HardAR`       : + clock + phase-balanced loss + presence-masked pos + ST/argmax HARD feedback
  - `E3_Clock_BlockNAR`     : Block-NAR (block=8, 6 hops for 48 steps) + clock + phase-balanced + presence-masked pos
  - `E4_Clock_FullNAR`      : Single-shot Full-NAR (block=48, 1 forward pass) + clock + phase-balanced + presence-masked pos
"""
import torch
from torch import nn


class EventV02SoftAR(nn.Module):
    """Exact v0.2 EventTransformer (8-dim state tokens only, no clock)."""

    def __init__(self, d_model=128, layers=4, heads=8, max_len=32):
        super().__init__()
        self.inp = nn.Linear(8, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=256, batch_first=True, dropout=0.1)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.type_head = nn.Linear(d_model, 2)
        self.pay_head = nn.Linear(d_model, 6)

    def forward(self, seq_state, seq_clock=None, next_clock=None):
        h = self.inp(seq_state) + self.pos[:, : seq_state.shape[1]]
        h = self.enc(h)[:, -1]
        return self.type_head(h), self.pay_head(h)


class EventClockAR(nn.Module):
    """Clock-aware Event Transformer for single-step AR (used by both E1_Clock_SoftAR and E2_Clock_HardAR)."""

    def __init__(self, d_model=128, layers=4, heads=8, ctx_len=16):
        super().__init__()
        self.ctx_inp = nn.Linear(8 + 9, d_model)
        self.qry_inp = nn.Linear(9, d_model)  # known target actuation clock E_{t+1}
        self.pos = nn.Parameter(torch.randn(1, ctx_len + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=256, batch_first=True, dropout=0.1, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d_model)
        self.type_head = nn.Linear(d_model, 2)
        self.pay_head = nn.Linear(d_model, 6)

    def forward(self, seq_state, seq_clock, next_clock):
        # seq_state: [B, 16, 8], seq_clock: [B, 16, 9], next_clock: [B, 9]
        ctx_h = self.ctx_inp(torch.cat((seq_state, seq_clock), dim=-1))
        qry_h = self.qry_inp(next_clock).unsqueeze(1)
        x = torch.cat((ctx_h, qry_h), dim=1) + self.pos[:, : ctx_h.shape[1] + 1]
        h = self.norm(self.enc(x)[:, -1])
        return self.type_head(h), self.pay_head(h)


class EventClockBlockNAR(nn.Module):
    """Clock-conditioned Block Non-Autoregressive Transformer (supports block_size=8 or full block_size=48)."""

    def __init__(self, block_size=8, d_model=128, layers=4, heads=8, ctx_len=16):
        super().__init__()
        self.block_size = block_size
        self.ctx_len = ctx_len
        self.ctx_inp = nn.Linear(8 + 9, d_model)
        self.qry_inp = nn.Linear(9, d_model)
        self.pos = nn.Parameter(torch.randn(1, ctx_len + block_size, d_model) * 0.02)
        self.seg_emb = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)  # 0=history context, 1=future query
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=256, batch_first=True, dropout=0.1, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d_model)
        self.type_head = nn.Linear(d_model, 2)
        self.pay_head = nn.Linear(d_model, 6)

    def forward(self, seq_state, seq_clock, future_clocks):
        # seq_state: [B, 16, 8], seq_clock: [B, 16, 9], future_clocks: [B, K, 9]
        K = future_clocks.shape[1]
        ctx_h = self.ctx_inp(torch.cat((seq_state, seq_clock), dim=-1)) + self.seg_emb[:, 0:1]
        qry_h = self.qry_inp(future_clocks) + self.seg_emb[:, 1:2]
        x = torch.cat((ctx_h, qry_h), dim=1) + self.pos[:, : seq_state.shape[1] + K]
        h = self.norm(self.enc(x)[:, -K:])  # [B, K, d_model]
        return self.type_head(h), self.pay_head(h)


def build_p1_event_model(arm: str):
    if arm == "E0_v02_SoftAR_NoClock":
        return EventV02SoftAR(d_model=128, layers=4, heads=8)
    if arm in ("E1_Clock_SoftAR", "E2_Clock_HardAR"):
        return EventClockAR(d_model=128, layers=4, heads=8, ctx_len=16)
    if arm == "E3_Clock_BlockNAR":
        return EventClockBlockNAR(block_size=8, d_model=128, layers=4, heads=8, ctx_len=16)
    if arm == "E4_Clock_FullNAR":
        return EventClockBlockNAR(block_size=48, d_model=128, layers=4, heads=8, ctx_len=16)
    raise ValueError(f"Unknown P1-B arm: {arm}")
