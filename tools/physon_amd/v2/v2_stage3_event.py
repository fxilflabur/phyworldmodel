import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from amd_models import EventTransformer


def train_one(full_tokens, seed, device, epochs=8, horizon=12):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EventTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    starts = np.arange(0, full_tokens.shape[1] - 16 - horizon + 1)
    for ep in range(epochs):
        p_ss = 0.4 * ep / max(epochs - 1, 1)
        model.train()
        losses = []
        # Randomly draw 16 batches of 64 windows per epoch from training scenes (0..63)
        for _ in range(16):
            sc = rng.choice(np.arange(64), size=64)
            st = rng.choice(starts, size=64)
            context = torch.tensor(np.stack([full_tokens[sc[i], st[i]:st[i] + 16] for i in range(64)]), dtype=torch.float32, device=device)
            targets = torch.tensor(np.stack([[full_tokens[sc[i], st[i] + 16 + t] for t in range(horizon)] for i in range(64)]), dtype=torch.float32, device=device)
            total_loss = 0.0
            for t in range(horizon):
                logits, pay = model(context)
                ty = targets[:, t]
                step_loss = F.cross_entropy(logits, ty[:, :2].argmax(1)) + 0.2 * F.l1_loss(pay, ty[:, 2:])
                total_loss = total_loss + step_loss
                pred_tok = torch.cat([torch.softmax(logits, dim=-1), pay], dim=-1)
                use_pred = (torch.rand(context.shape[0], 1, device=device) < p_ss).float()
                next_tok = use_pred * pred_tok.detach() + (1.0 - use_pred) * ty
                context = torch.cat([context[:, 1:], next_tok[:, None, :]], dim=1)
            total_loss = total_loss / horizon
            opt.zero_grad(); total_loss.backward(); opt.step()
            losses.append(float(total_loss.detach()))
        print(f"EVENT_V2 seed={seed} ep={ep + 1} p_ss={p_ss:.2f} loss={np.mean(losses):.4f}", flush=True)

    model.eval()
    bins, base_bins = [[], [], []], [[], [], []]
    tf_accs = []
    with torch.no_grad():
        for tokens in full_tokens[-16:]:
            ctx = torch.tensor(tokens[:16][None], dtype=torch.float32, device=device)
            preds = []
            for _ in range(48):
                logits, pay = model(ctx)
                tok = torch.cat([torch.softmax(logits, dim=-1), pay], dim=-1)
                preds.append(tok[0].cpu().numpy())
                ctx = torch.cat([ctx[:, 1:], tok[:, None, :]], dim=1)
            preds = np.asarray(preds)
            truth = tokens[16:64]
            pt, tt = preds[:, :2].argmax(1), truth[:, :2].argmax(1)
            bt = np.repeat(tokens[15:16, :2], 48, axis=0).argmax(1)
            for bi, (a, b) in enumerate([(0, 16), (16, 32), (32, 48)]):
                bins[bi].append(float((pt[a:b] == tt[a:b]).mean()))
                base_bins[bi].append(float((bt[a:b] == tt[a:b]).mean()))
        seq = torch.tensor(full_tokens[-16:, 0:16], dtype=torch.float32, device=device)
        y = torch.tensor(full_tokens[-16:, 16:17], dtype=torch.float32, device=device)
        logits, _ = model(seq)
        tf_accs.append(float((logits.argmax(1) == y[:, 0, :2].argmax(1)).float().mean()))
    return {
        "seed": seed,
        "teacher_forced_sample_accuracy": float(np.mean(tf_accs)),
        "rollout_bins": [float(np.mean(b)) for b in bins],
        "persistence_bins": [float(np.mean(b)) for b in base_bins],
        "collapsed_far": bool(np.mean(bins[2]) < 0.15),
    }


def main(dataset_npz, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    d = dict(np.load(dataset_npz))
    full = d["ev_full_tokens"]
    results = [train_one(full, s, device) for s in (1, 7, 42, 101, 2026)]
    r_arr = np.asarray([r["rollout_bins"] for r in results])
    summary = {
        "per_seed": results,
        "rollout_mean": r_arr.mean(0).tolist(),
        "rollout_std": r_arr.std(0).tolist(),
        "collapse_count_out_of_5": sum(int(r["collapsed_far"]) for r in results),
        "persistence_mean": np.mean([r["persistence_bins"] for r in results], axis=0).tolist(),
        "v1_reference_from_prior_5_seeds": {"rollout_mean": [0.875, 0.54765625, 0.4171875], "rollout_std": [0.1734480571, 0.0955683034, 0.4025098262], "collapse_count_out_of_5": 3},
    }
    (out_dir / "stage3_event_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("STAGE3_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2])
