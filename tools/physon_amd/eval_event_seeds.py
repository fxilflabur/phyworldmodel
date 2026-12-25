import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from amd_models import EventTransformer


def run(data_path, out_path):
    d = dict(np.load(data_path))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    full = d["ev_full_tokens"]
    results = []
    for seed in (1, 7, 42, 101, 2026):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = EventTransformer().to(device)
        loader = DataLoader(TensorDataset(torch.from_numpy(d["tr_ev_seq"]), torch.from_numpy(d["tr_ev_y"])), batch_size=64, shuffle=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(12):
            model.train()
            for seq, y in loader:
                seq, y = seq.to(device), y.to(device)
                logits, pay = model(seq)
                loss = F.cross_entropy(logits, y[:, :2].argmax(1)) + 0.2 * F.l1_loss(pay, y[:, 2:])
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            seq = torch.from_numpy(d["te_ev_seq"]).to(device)
            y = torch.from_numpy(d["te_ev_y"]).to(device)
            logits, _ = model(seq)
            tf_acc = float((logits.argmax(1) == y[:, :2].argmax(1)).float().mean().item())
        bins = [[], [], []]
        base_bins = [[], [], []]
        for tokens in full[-16:]:
            ctx = torch.tensor(tokens[:16][None], dtype=torch.float32, device=device)
            preds = []
            with torch.no_grad():
                for _ in range(48):
                    logits, pay = model(ctx)
                    tok = torch.cat([torch.softmax(logits, dim=-1), pay], dim=-1)
                    preds.append(tok[0].cpu().numpy())
                    ctx = torch.cat([ctx[:, 1:], tok[:, None, :]], dim=1)
            preds = np.asarray(preds)
            truth = tokens[16:64]
            pt = preds[:, :2].argmax(1); tt = truth[:, :2].argmax(1)
            bt = np.repeat(tokens[15:16, :2], 48, axis=0).argmax(1)
            for bi, (a, b) in enumerate([(0, 16), (16, 32), (32, 48)]):
                bins[bi].append(float((pt[a:b] == tt[a:b]).mean()))
                base_bins[bi].append(float((bt[a:b] == tt[a:b]).mean()))
        results.append({"seed": seed, "teacher_forced_accuracy": tf_acc, "rollout_bins": [float(np.mean(b)) for b in bins], "persistence_bins": [float(np.mean(b)) for b in base_bins]})
    out = {"seeds": results, "rollout_mean": np.mean([r["rollout_bins"] for r in results], axis=0).tolist(), "rollout_std": np.std([r["rollout_bins"] for r in results], axis=0).tolist(), "persistence_mean": np.mean([r["persistence_bins"] for r in results], axis=0).tolist()}
    Path(out_path).write_text(json.dumps(out, indent=2))
    print("EVENT_SEEDS_DONE", json.dumps(out))


if __name__ == "__main__":
    import sys
    run(sys.argv[1], sys.argv[2])
