import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


PANEL_W = 480
PANEL_H = 300
BLUE = (40, 110, 230)
RED = (220, 50, 50)


def render_sequence(frames, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rel_positions = []
    for f in frames:
        mid = 0.5 * (f["x_a_m"] + f["x_b_m"])
        rel_positions.append((f["x_a_m"] - mid, f["x_b_m"] - mid))
    max_abs = max(max(abs(a), abs(b)) for a, b in rel_positions)
    span = max(4.5, 2.0 * max_abs + 1.0)
    px_per_m = PANEL_W * 0.84 / span
    panels = []
    cv_gaps = []
    for f in frames:
        im = Image.new("RGB", (PANEL_W, PANEL_H), (247, 248, 250))
        draw = ImageDraw.Draw(im)
        mid = 0.5 * (f["x_a_m"] + f["x_b_m"])
        xa = PANEL_W * 0.5 + (f["x_a_m"] - mid) * px_per_m
        xb = PANEL_W * 0.5 + (f["x_b_m"] - mid) * px_per_m
        for gx in np.arange(-span, span + 0.01, 1.0):
            px = PANEL_W * 0.5 + gx * px_per_m
            draw.line((px, 35, px, PANEL_H - 35), fill=(230, 233, 238), width=1)
        draw.text((12, 10), f"t = {f['time_s']:.2f} s   |   slots A / B", fill=(30, 35, 45))
        y = 150
        r = 0.16 * px_per_m
        draw.rectangle((xa - r, y - r, xa + r, y + r), fill=BLUE, outline=(15, 40, 100))
        draw.ellipse((xb - r, y - r, xb + r, y + r), fill=RED, outline=(100, 15, 15))
        draw.text((xa - 4, y - 7), "A", fill="white")
        draw.text((xb - 4, y - 7), "B", fill="white")
        bar_x = 26
        draw.line((bar_x, 270, bar_x + px_per_m, 270), fill=(20, 20, 20), width=3)
        draw.text((bar_x, 275), "1 m scale", fill=(20, 20, 20))
        arr = np.asarray(im)
        blue_mask = (arr[:, :, 0] == BLUE[0]) & (arr[:, :, 1] == BLUE[1]) & (arr[:, :, 2] == BLUE[2])
        red_mask = (arr[:, :, 0] == RED[0]) & (arr[:, :, 1] == RED[1]) & (arr[:, :, 2] == RED[2])
        xa_px = float(np.where(blue_mask)[1].mean())
        xb_px = float(np.where(red_mask)[1].mean())
        cv_gaps.append(round((xb_px - xa_px) / px_per_m, 6))
        panels.append(im)
    sheet = Image.new("RGB", (PANEL_W * 4, PANEL_H * 2), "white")
    for i, panel in enumerate(panels):
        sheet.paste(panel, ((i % 4) * PANEL_W, (i // 4) * PANEL_H))
    sheet.save(path, format="PNG")
    return {"pixel_per_m": px_per_m, "cv_gaps_m": cv_gaps, "cv_source": "color_centroid_from_rendered_images"}


def image_data_url(path):
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return "data:image/png;base64," + encoded
