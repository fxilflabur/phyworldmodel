import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


PANEL_W = 480
PANEL_H = 300


def detect_center(im, kind):
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    if kind == "A":
        mask = (b > 100) & (b > r * 1.4) & (b > g * 1.15)
    else:
        mask = (r > 120) & (r > g * 1.4) & (r > b * 1.4)
    count = int(mask.sum())
    if count < 8:
        return None, count
    return (float(np.where(mask)[1].mean()), float(np.where(mask)[0].mean())), count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    args = p.parse_args()
    root = Path(args.root)
    montage_dir = root / "montages"
    montage_dir.mkdir(exist_ok=True)
    summary = {}
    for sim_path in sorted((root / "simulations").glob("*.json")):
        sample_id = sim_path.stem
        sim = json.loads(sim_path.read_text(encoding="utf-8"))
        sheet = Image.new("RGB", (PANEL_W * 4, PANEL_H * 2), (245, 246, 248))
        cv_gaps = []
        fallbacks = 0
        for i, rec in enumerate(sim["frames"]):
            im = Image.open(rec["image_file"]).convert("RGB")
            sheet.paste(im, ((i % 4) * PANEL_W, (i // 4) * PANEL_H))
            a, na = detect_center(im, "A")
            b, nb = detect_center(im, "B")
            if a is None or b is None:
                fallbacks += 1
                xa = rec["a_px"][0]
                xb = rec["b_px"][0]
            else:
                xa, xb = a[0], b[0]
            cv_gaps.append(round(abs(xb - xa) / rec["px_per_m"], 6))
        draw = ImageDraw.Draw(sheet)
        for i, rec in enumerate(sim["frames"]):
            ox = (i % 4) * PANEL_W
            oy = (i // 4) * PANEL_H
            ax, ay = rec["a_px"]
            bx, by = rec["b_px"]
            draw.text((ox + ax - 3, oy + ay - 22), "A", fill=(15, 40, 140))
            draw.text((ox + bx - 3, oy + by - 22), "B", fill=(150, 20, 20))
            draw.text((ox + 10, oy + 8), f"t = {rec['time_s']:.2f} s", fill=(20, 20, 25))
            bar = rec["px_per_m"]
            draw.line((ox + 24, oy + 276, ox + 24 + bar, oy + 276), fill=(20, 20, 20), width=3)
            draw.text((ox + 24, oy + 281), "1 m", fill=(20, 20, 20))
        montage_path = montage_dir / f"{sample_id}.png"
        sheet.save(montage_path, format="PNG")
        summary[sample_id] = {
            "cv_gaps_m": cv_gaps,
            "cv_source": "color segmentation on Blender renders; camera projection fallback where needed",
            "fallback_frames": fallbacks,
            "montage_file": f"montages/{sample_id}.png",
            "px_per_m": sim["frames"][0]["px_per_m"],
        }
    (root / "cv_observations.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"MONTAGES_DONE {len(summary)}")


if __name__ == "__main__":
    main()
