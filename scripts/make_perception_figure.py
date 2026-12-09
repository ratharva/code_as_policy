"""Draw the 'what the policy sees' figure for the project page from a real demo frame.

    .venv/bin/python scripts/make_perception_figure.py [task] [demo] [step]

Uses the skill library's own perception (skills/library_v1): HSV colour mask -> top face ->
back-projection onto the top-face plane -> x, y, yaw. Writes site/assets/policy_vision.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills"))
from library_v1.geometry import CUBE_SIZE, CUBE_TOP_Z, world_to_pixel  # noqa: E402
from library_v1.perception import COLORS, color_mask, detect_cube, top_face  # noqa: E402

task = sys.argv[1] if len(sys.argv) > 1 else "swap_cubes"
demo = sys.argv[2] if len(sys.argv) > 2 else "demo_0000"
step = int(sys.argv[3]) if len(sys.argv) > 3 else 0

with h5py.File(ROOT / "data" / "agent" / f"{task}.hdf5", "r") as f:
    img = f[demo]["head_rgb"][step]

# zoom on the cubes: a 4:3 window around both colour blobs, shared by all panels
_m = color_mask(img, COLORS["red"]) | color_mask(img, COLORS["green"])
_ys, _xs = np.nonzero(_m)
cw = int(max(_xs.max() - _xs.min() + 90, (_ys.max() - _ys.min() + 70) * 4 / 3, 160))
ch = int(cw * 3 / 4)
cx0 = int(np.clip((_xs.min() + _xs.max()) / 2 - cw / 2, 0, 320 - cw))
cy0 = int(np.clip((_ys.min() + _ys.max()) / 2 - ch / 2, 0, 240 - ch))
W, H = 640, 480
S = W / cw  # display pixels per camera pixel
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    SMALL = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19)
except OSError:
    FONT = SMALL = ImageFont.load_default()

big = lambda a: Image.fromarray(np.ascontiguousarray(a[cy0:cy0 + ch, cx0:cx0 + cw])).resize((W, H), Image.NEAREST)  # noqa: E731

# panel 2: colour masks, top face brighter
v = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2HSV)[..., 2]
mask_img = np.full_like(img, 24)
dets = {}
for name, rgb_blob, rgb_top in (("red", (120, 40, 40), (240, 80, 80)), ("green", (35, 110, 50), (90, 220, 110))):
    m = color_mask(img, COLORS[name])
    tm, _ = top_face(m, v)
    mask_img[m] = rgb_blob
    if tm is not None:
        mask_img[tm] = rgb_top
    dets[name] = detect_cube(img, name)

# panel 3: detected top faces drawn back onto the image, with the measured pose
p3 = big(img)
d3 = ImageDraw.Draw(p3)
labels = []
for name, col in (("red", (255, 230, 60)), ("green", (255, 230, 60))):
    det = dets[name]
    if det is None:
        continue
    a = np.deg2rad(det.yaw_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    half = CUBE_SIZE / 2
    corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]]) @ R.T + [det.x, det.y]
    P = np.c_[corners, np.full(4, CUBE_TOP_Z)]
    uv = (np.array([world_to_pixel(p) for p in P]).reshape(4, 2) - [cx0, cy0]) * S
    d3.polygon([tuple(q) for q in uv], outline=col, width=4)
    cu, cv_ = (world_to_pixel(np.array([det.x, det.y, CUBE_TOP_Z])).reshape(2) - [cx0, cy0]) * S
    d3.ellipse([cu - 5, cv_ - 5, cu + 5, cv_ + 5], fill=col)
    labels.append((name, det, (cu, cv_)))
for name, det, (cu, cv_) in labels:
    txt = f"{name}: x {det.x:.3f} m, y {det.y:+.3f} m, yaw {det.yaw_deg:+.0f}°"
    tw = d3.textlength(txt, font=SMALL)
    tx = min(max(8, cu - tw / 2), W - tw - 8)
    ty = cv_ + 60 if name == "red" else cv_ - 95
    d3.rectangle([tx - 6, ty - 3, tx + tw + 6, ty + 25], fill=(20, 20, 24))
    d3.text((tx, ty), txt, font=SMALL, fill=(255, 255, 255))

# assemble
gap, top, bottom = 14, 52, 14
canvas = Image.new("RGB", (3 * W + 2 * gap, H + top + bottom), (255, 254, 249))
d = ImageDraw.Draw(canvas)
titles = ["1  Head camera (zoomed): what the policy gets", "2  Colour mask; brightest = top face", "3  Top face cast to 3D: cube position and angle"]
for k, (panel, t) in enumerate(zip([big(img), big(mask_img), p3], titles)):
    x0 = k * (W + gap)
    canvas.paste(panel, (x0, top))
    d.text((x0 + 2, 14), t, font=FONT, fill=(32, 51, 47))
out = ROOT / "site" / "assets" / "policy_vision.png"
canvas.save(out, optimize=True)
print("wrote", out, canvas.size, {k: (round(v.x, 3), round(v.y, 3), round(v.yaw_deg, 1), v.method) for k, v in dets.items() if v})
