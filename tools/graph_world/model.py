import itertools

from torch import nn
import torch


PAIRS = list(itertools.combinations(range(16), 2))


class VoxelLinkGNN(nn.Module):
    def __init__(self, node_dim=21, edge_dim=9, hidden=96):
        super().__init__()
        self.hidden = hidden
        ps, pd = [], []
        for a, b in PAIRS:
            ps.extend([a, b])
            pd.extend([b, a])
        pair_map = [i // 2 for i in range(len(ps))]
        self.register_buffer("pair_src", torch.tensor([a for a, _ in PAIRS], dtype=torch.long))
        self.register_buffer("pair_dst", torch.tensor([b for _, b in PAIRS], dtype=torch.long))
        self.register_buffer("dir_src", torch.tensor(ps, dtype=torch.long))
        self.register_buffer("dir_dst", torch.tensor(pd, dtype=torch.long))
        self.register_buffer("pair_map", torch.tensor(pair_map, dtype=torch.long))

        self.node_enc = nn.Sequential(nn.Linear(node_dim + 3, hidden), nn.ReLU())
        self.edge_enc = nn.Sequential(nn.Linear(edge_dim, 64), nn.ReLU())
        self.msg = nn.Sequential(nn.Linear(hidden * 2 + 64, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.gru1 = nn.GRUCell(hidden, hidden)
        self.gru2 = nn.GRUCell(hidden, hidden)
        self.out_pos = nn.Sequential(nn.Linear(hidden + 3, 64), nn.ReLU(), nn.Linear(64, 6))
        self.out_strain = nn.Sequential(nn.Linear(hidden + edge_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, nx, ex, gx):
        B = nx.shape[0]
        h = self.node_enc(torch.cat([nx, gx[:, None, :].expand(B, 16, 3)], dim=-1))
        e = self.edge_enc(ex)
        mask_dir = ex[:, self.pair_map, 0:1]
        for layer in range(2):
            m = self.msg(torch.cat([h[:, self.dir_src], h[:, self.dir_dst], e[:, self.pair_map]], dim=-1))
            m = m * mask_dir
            agg = torch.zeros_like(h)
            agg.index_add_(1, self.dir_dst, m)
            deg = torch.zeros(B, 16, 1, device=h.device, dtype=h.dtype)
            deg.index_add_(1, self.dir_dst, mask_dir)
            mean = agg / deg.clamp_min(1.0)
            cell = self.gru1 if layer == 0 else self.gru2
            h = cell(mean.reshape(B * 16, self.hidden), h.reshape(B * 16, self.hidden)).reshape(B, 16, self.hidden)
        res = self.out_pos(torch.cat([h, nx[:, :, :3]], dim=-1))
        dt = (gx[:, 0] * 0.5)[:, None, None]
        active = nx[:, :, 13:14]
        pos = nx[:, :, :3] + nx[:, :, 3:6] * dt + nx[:, :, 14:17] + res[:, :, :3] * active
        vel = nx[:, :, 3:6] + res[:, :, 3:] * active
        ph = 0.5 * (h[:, self.pair_src] + h[:, self.pair_dst])
        strain = self.out_strain(torch.cat([ph, ex], dim=-1)).squeeze(-1) * ex[:, :, 0]
        return pos, vel, strain


class FlatMLP(nn.Module):
    def __init__(self, node_dim=21, edge_dim=9):
        super().__init__()
        in_dim = 16 * node_dim + 120 * edge_dim + 3
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 16 * 6 + 120),
        )

    def forward(self, nx, ex, gx):
        B = nx.shape[0]
        z = self.net(torch.cat([nx.reshape(B, -1), ex.reshape(B, -1), gx], dim=-1))
        res = z[:, :96].reshape(B, 16, 6)
        s = z[:, 96:]
        dt = (gx[:, 0] * 0.5)[:, None, None]
        active = nx[:, :, 13:14]
        pos = nx[:, :, :3] + nx[:, :, 3:6] * dt + nx[:, :, 14:17] + res[:, :, :3] * active
        vel = nx[:, :, 3:6] + res[:, :, 3:] * active
        strain = s * ex[:, :, 0]
        return pos, vel, strain
