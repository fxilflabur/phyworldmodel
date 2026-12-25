import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def stats_for_mask(mask):
    n = int(mask.sum())
    if n < 20:
        return None, n
    xs = np.where(mask)[1].astype(float)
    ys = np.where(mask)[0].astype(float)
    return (float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max()), float(xs.mean()), float(ys.mean())), n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    a = p.parse_args()
    root = Path(a.root)
    out = {}
    for rec_path in sorted((root / "records").glob("*.json")):
        rec = json.loads(rec_path.read_text())
        features = []
        failures = 0
        for ip in rec["images"]:
            arr = np.asarray(Image.open(ip).convert("RGB"), dtype=np.float32)
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            mx = np.maximum(np.maximum(r, g), b)
            mn = np.minimum(np.minimum(r, g), b)
            colored = ((mx - mn) > 38) & (mx > 80)
            blue = (b > 85) & (b > r * 1.18) & (b > g * 1.04)
            red = (r > 95) & (r > g * 1.35) & (r > b * 1.35)
            obj_mask = colored if rec["kind"] == "rope" else blue
            s, ns = stats_for_mask(obj_mask)
            if s is None:
                failures += 1
                s = (0, 0, 0, 0, 0, 0)
            a_s, na = stats_for_mask(blue)
            b_s, nb = stats_for_mask(red)
            if a_s is None:
                a_s = (0, 0, 0, 0, 0, 0)
            if b_s is None:
                b_s = (0, 0, 0, 0, 0, 0)
            features.extend([
                (s[1] - s[0]) / 480.0,
                (s[3] - s[2]) / 360.0,
                s[4] / 480.0,
                s[5] / 360.0,
                s[2] / 360.0,
                s[3] / 360.0,
                a_s[4] / 480.0 if na >= 20 else -1.0,
                a_s[5] / 360.0 if na >= 20 else -1.0,
                b_s[4] / 480.0 if nb >= 20 else -1.0,
                b_s[5] / 360.0 if nb >= 20 else -1.0,
            ])
        out[rec["sample_id"]] = {
            "features": features,
            "detection_failures": failures,
            "source": "RGB threshold segmentation directly on Blender-rendered PNG files",
        }
    (root / "cv_features.json").write_text(json.dumps(out), encoding="utf-8")
    print("CV_FEATURES_DONE", len(out))


if __name__ == "__main__":
    main()
