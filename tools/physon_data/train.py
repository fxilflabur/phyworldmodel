import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .sim_backend import MODES


class Scaler:
    def fit(self, x):
        self.mean = x.mean(axis=0, keepdims=True)
        self.std = np.maximum(x.std(axis=0, keepdims=True), 1e-5)
        return self

    def transform(self, x):
        return ((x - self.mean) / self.std).astype("float32")


def macro_f1(y_true, y_pred, classes=3):
    scores = []
    for c in range(classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        scores.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(scores))


def confusion_matrix(y_true, y_pred, classes=3):
    m = np.zeros((classes, classes), dtype=int)
    for a, b in zip(y_true, y_pred):
        if 0 <= int(a) < classes and 0 <= int(b) < classes:
            m[int(a), int(b)] += 1
    return {MODES[i]: {MODES[j]: int(m[i, j]) for j in range(classes)} for i in range(classes)}


def stratified_split(labels, seed=123):
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for c in range(3):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        nt = max(1, int(n * 0.625))
        nv = max(1, int(n * 0.125))
        train.extend(idx[:nt].tolist())
        val.extend(idx[nt:nt + nv].tolist())
        test.extend(idx[nt + nv:].tolist())
    return np.array(train), np.array(val), np.array(test)


def fit_model(x, y, split, kind="classification", seed=42):
    torch.manual_seed(seed)
    train_idx, val_idx, _ = split
    scaler = Scaler().fit(x[train_idx])
    xs = scaler.transform(x)
    input_dim = xs.shape[1]
    out_dim = 3 if kind == "classification" else 1
    net = nn.Sequential(
        nn.Linear(input_dim, 48), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, out_dim),
    )
    xt = torch.tensor(xs[train_idx])
    yt = torch.tensor(y[train_idx], dtype=torch.long if kind == "classification" else torch.float32)
    xv = torch.tensor(xs[val_idx])
    yv = torch.tensor(y[val_idx], dtype=torch.long if kind == "classification" else torch.float32)
    loader = DataLoader(TensorDataset(xt, yt), batch_size=16, shuffle=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    loss_fn = nn.CrossEntropyLoss() if kind == "classification" else nn.SmoothL1Loss()
    best_loss = float("inf")
    best_state = None
    history = []
    for epoch in range(240):
        net.train()
        losses = []
        for bx, by in loader:
            opt.zero_grad()
            loss = loss_fn(net(bx), by if kind == "classification" else by[:, None])
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():
            pred = net(xv)
            val_loss = float(loss_fn(pred, yv if kind == "classification" else yv[:, None]))
        history.append(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    net.eval()
    return net, scaler, {"best_val_loss": best_loss, "final_val_loss": history[-1]}


@torch.no_grad()
def predict(net, scaler, x):
    net.eval()
    return net(torch.tensor(scaler.transform(x))).numpy()


def run_classification(samples, out_dir):
    labels = np.array([s["link_truth"]["mode_index"] for s in samples])
    split = stratified_split(labels)
    _, _, test = split
    features = {
        "vlm_full": np.array([
            s["vlm_observation"]["gap_m"] +
            [1.0 if s["vlm_observation"]["mode_hint"] == m else 0.0 for m in MODES] +
            [s["vlm_observation"]["confidence"]]
            for s in samples
        ], dtype=float),
        "cv_gaps_only": np.array([s["cv_observation"]["cv_gaps_m"] for s in samples], dtype=float),
    }
    results = {}
    models = {}
    raw_hint = np.array([
        MODES.index(s["vlm_observation"]["mode_hint"]) if s["vlm_observation"]["mode_hint"] in MODES else -1
        for s in samples
    ])
    results["kimi_zero_shot_mode_hint"] = {
        "test_accuracy": float((raw_hint[test] == labels[test]).mean()),
        "test_macro_f1": macro_f1(labels[test], raw_hint[test]),
        "test_unknown_predictions": int((raw_hint[test] < 0).sum()),
        "confusion": confusion_matrix(labels[test], raw_hint[test]),
        "note": "not trained; unknown predictions score 0 correct and are listed separately",
    }
    for name, x in features.items():
        net, scaler, info = fit_model(x, labels, split, "classification")
        pred = predict(net, scaler, x[test]).argmax(axis=1)
        results[name] = {
            "test_accuracy": float((pred == labels[test]).mean()),
            "test_macro_f1": macro_f1(labels[test], pred),
            "confusion": confusion_matrix(labels[test], pred),
            **info,
        }
        models[name] = (net, scaler, x[test], pred)
    return split, results, models


def run_stiffness_regression(samples, out_dir):
    spring = [s for s in samples if s["link_truth"]["link_type"] == "spring"]
    y_k = np.array([s["link_truth"]["stiffness_n_m"] for s in spring], dtype=float)
    y = np.log(y_k)
    split = stratified_split_binary(len(spring), seed=77)
    results = {}
    for name, x in {
        "vlm_gaps": np.array([s["vlm_observation"]["gap_m"] for s in spring], dtype=float),
        "cv_gaps": np.array([s["cv_observation"]["cv_gaps_m"] for s in spring], dtype=float),
    }.items():
        net, scaler, info = fit_model(x, y, split, "regression")
        pred_k = np.exp(predict(net, scaler, x[split[2]]).reshape(-1))
        true_k = y_k[split[2]]
        mae = float(np.abs(pred_k - true_k).mean())
        baseline = float(np.abs(np.exp(y[split[0]].mean()) - true_k).mean())
        results[name] = {
            "test_samples": int(len(true_k)),
            "test_mae_n_m": mae,
            "mean_baseline_mae_n_m": baseline,
            "test_r2": float(1.0 - ((pred_k - true_k) ** 2).sum() / max(((true_k - true_k.mean()) ** 2).sum(), 1e-8)),
            **info,
        }
    return results


def stratified_split_binary(n, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    nt = int(n * 0.625)
    nv = int(n * 0.125)
    return idx[:nt], idx[nt:nt + nv], idx[nt + nv:]


def draw_report_image(samples, split, models, path):
    from PIL import Image, ImageDraw
    test = []
    for c in range(3):
        candidates = [i for i in split[2] if samples[i]["link_truth"]["mode_index"] == c]
        test.extend(candidates[:5])
    im = Image.new("RGB", (1500, 1600), "white")
    draw = ImageDraw.Draw(im)
    draw.text((20, 12), "Link recognition pilot: ground truth (black), CV gaps (blue), Kimi gaps (orange)", fill=(20, 20, 20))
    for row, idx in enumerate(test):
        y0 = 45 + row * 94
        gt = [s["gap_m"] for s in samples[idx]["frames"]]
        cv = samples[idx]["cv_observation"]["cv_gaps_m"]
        vl = samples[idx]["vlm_observation"]["gap_m"]
        vals = gt + cv + vl
        lo, hi = min(vals), max(vals)
        scale = 100.0 / max(hi - lo, 0.1)
        draw.text((20, y0 + 28), f"{samples[idx]['sample_id']}  true={MODES[samples[idx]['link_truth']['mode_index']]}", fill=(20, 20, 20))
        for values, color in ((gt, (20, 20, 20)), (cv, (40, 110, 220)), (vl, (235, 130, 20))):
            pts = [(300 + i * 110, int(y0 + 75 - (v - lo) * scale * 0.6)) for i, v in enumerate(values)]
            draw.line(pts, fill=color, width=3)
            for x, y in pts:
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
    im.save(path)


def train(dataset_path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    samples = [s for s in samples if s.get("vlm_observation", {}).get("valid", False)]
    if len(samples) < 30:
        raise ValueError(f"Too few valid VLM samples for training: {len(samples)}")
    labels = np.array([s["link_truth"]["mode_index"] for s in samples])
    if any((labels == c).sum() < 12 for c in range(3)):
        raise ValueError(f"Each link mode needs >=12 valid samples, got {[int((labels == c).sum()) for c in range(3)]}")
    split, cls_results, cls_models = run_classification(samples, out_dir)
    stiff_results = run_stiffness_regression(samples, out_dir)
    draw_report_image(samples, split, cls_models, out_dir / "observation_comparison.png")
    true_gaps = np.array([[f["gap_m"] for f in s["frames"]] for s in samples], dtype=float)
    cv_gaps = np.array([s["cv_observation"]["cv_gaps_m"] for s in samples], dtype=float)
    vlm_gaps = np.array([s["vlm_observation"]["gap_m"] for s in samples], dtype=float)
    test = split[2]
    observation_quality = {
        "cv_gap_mae_vs_sim_truth_m": float(np.abs(cv_gaps[test] - true_gaps[test]).mean()),
        "kimi_gap_mae_vs_sim_truth_m": float(np.abs(vlm_gaps[test] - true_gaps[test]).mean()),
        "kimi_gap_mae_vs_cv_m": float(np.abs(vlm_gaps[test] - cv_gaps[test]).mean()),
        "kimi_gap_mae_by_mode_m": {
            MODES[c]: float(np.abs(vlm_gaps[(labels == c) & np.isin(np.arange(len(labels)), test)] - true_gaps[(labels == c) & np.isin(np.arange(len(labels)), test)]).mean())
            for c in range(3)
        },
    }
    source_accuracy = {}
    for source in sorted({s["proposal_source"] for s in samples}):
        mask = np.array([s["proposal_source"] == source for s in samples])
        pos = np.where(mask[test])[0]
        if not len(pos):
            continue
        entry = {"test_samples": int(len(pos))}
        for name in ("vlm_full", "cv_gaps_only"):
            pred = cls_models[name][3][pos]
            entry[name + "_accuracy"] = float((pred == labels[test][pos]).mean())
        source_accuracy[source] = entry
    observation_quality = dict(observation_quality, test_by_proposal_source=source_accuracy)
    result = {
        "dataset_samples_total_file": len(json.loads(Path(dataset_path).read_text(encoding="utf-8"))),
        "samples_used_valid_vlm": len(samples),
        "proposal_source_counts": {source: sum(s["proposal_source"] == source for s in samples) for source in sorted({s["proposal_source"] for s in samples})},
        "split": {"train": len(split[0]), "val": len(split[1]), "test": len(split[2])},
        "label_counts": {MODES[c]: int((labels == c).sum()) for c in range(3)},
        "classification": cls_results,
        "observation_quality": observation_quality,
        "spring_stiffness_regression": stiff_results,
        "provenance": "Targets are simulator truth. Kimi receives images and tracking task only, never link_truth.",
    }
    (out_dir / "training_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save({k: v[0].state_dict() for k, v in cls_models.items()}, out_dir / "classifiers.pt")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    train(args.dataset, args.out)
