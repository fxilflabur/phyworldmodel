"""P1 attention with fixed feature indices resident on the GPU during CUDA graph capture."""
import torch
from models_p1_fine import EdgeQKVLayerV3


class CaptureLayer(EdgeQKVLayerV3):
    def __init__(self, previous):
        super().__init__(80,20,4)
        self.load_state_dict(previous.state_dict())
        self.register_buffer("bias_index",torch.tensor([0,2,3,4,6,11,13,16,17]),persistent=False)

    def forward(self, h, ex, es, ed):
        B, N = h.shape[0], h.shape[1]
        E = es.shape[0]
        ex_d = torch.cat((ex, ex), dim=1)
        q = self.q_proj(h).view(B, N, self.heads, self.dk).transpose(1, 2)
        kv_in = torch.cat((h[:, es], ex_d), dim=-1)
        k = self.k_proj(kv_in).view(B, E, self.heads, self.dk).permute(0, 2, 1, 3)
        v = self.v_proj(kv_in).view(B, E, self.heads, self.dk).permute(0, 2, 1, 3)
        scores = (q[:, :, ed] * k).sum(-1) * (self.dk ** -0.5)
        b_idx = self.bias_index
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
