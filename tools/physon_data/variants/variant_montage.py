import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    a = p.parse_args()
    root = Path(a.root)
    out = root / "montages"
    out.mkdir(exist_ok=True)
    for rec_path in sorted((root / "records").glob("*.json")):
        rec = json.loads(rec_path.read_text())
        sheet = Image.new("RGB", (1920, 720), "white")
        for i, ip in enumerate(rec["images"]):
            im = Image.open(ip).convert("RGB")
            sheet.paste(im, ((i % 4) * 480, (i // 4) * 360))
        d = ImageDraw.Draw(sheet)
        bar = rec["px_per_m"]
        for i in range(8):
            ox, oy = (i % 4) * 480, (i // 4) * 360
            times = [1, 14, 27, 40, 53, 66, 79, 92] if rec["kind"] != "fluid" else [1, 8, 16, 24, 32, 40, 46, 48]
            t = (times[i] - 1) / 60.0
            d.text((ox + 12, oy + 10), f"t = {t:.2f} s", fill=(20, 20, 20))
            d.line((ox + 25, oy + 334, ox + 25 + bar, oy + 334), fill=(20, 20, 20), width=3)
            d.text((ox + 25, oy + 339), "1 m", fill=(20, 20, 20))
        name = rec["sample_id"] + ".png"
        sheet.save(out / name, format="PNG")
        rec["montage_file"] = "montages/" + name
        rec_path.write_text(json.dumps(rec, indent=2))
    print("VARIANT_MONTAGE_DONE", len(list(out.glob('*.png'))))


if __name__ == "__main__":
    main()
