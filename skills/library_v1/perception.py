"""Head-camera cube perception (classical CV).

All positions are metres in the robot base frame; yaw is degrees, canonical range [-45, 45)
(cubes are 90-degree symmetric).  Images are uint8 RGB (H, W, 3), as in ``obs['head_rgb']``.

Main entry points
-----------------
* :func:`detect_cube`        - HSV + top-face-by-brightness detector with silhouette fallback.
* :func:`detect_cube_exact`  - flat-shade (exact RGB) top-face detector with blob fallback.
* :func:`cube_visibility`    - visible / occluded assessment of a detection.
* :func:`expected_pixel_area`- pixel area a cube would have at a given pose.
* :func:`wrist_blob`         - colour blob statistics in the wrist image (optional refinement).

A colour is a :class:`ColorSpec`; ``RED`` and ``GREEN`` are provided and :func:`make_color`
builds any other HSV range.  Nothing else in the library assumes a colour.
"""
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import cv2

from .geometry import pixel_to_world, world_to_pixel, CUBE_SIZE, CUBE_TOP_Z, CUBE_MID_Z


@dataclass(frozen=True)
class ColorSpec:
    """Colour definition.

    hue_ranges: tuple of (lo, hi) inclusive OpenCV hues (0..179); several allow red wrap-around.
    s_min, v_min: pixel counts if S > s_min and V > v_min (0..255).
    top_rgb: exact RGB of the flat-shaded top face under the fixed lighting (or None).
    dominant: optional (channel, min_value, margin) RGB rule used for the blob fallback:
        channel > min_value and channel - other channels > margin.
    """
    name: str
    hue_ranges: tuple
    s_min: int = 100
    v_min: int = 50
    top_rgb: Optional[Tuple[int, int, int]] = None
    dominant: Optional[Tuple[int, int, int]] = None


RED = ColorSpec("red", ((0, 7), (173, 179)), 120, 60, (212, 78, 80), (0, 120, 60))
GREEN = ColorSpec("green", ((41, 84),), 100, 50, (78, 200, 97), (1, 70, 40))
COLORS = {"red": RED, "green": GREEN}


def make_color(name, hue_ranges, s_min=100, v_min=50, top_rgb=None, dominant=None):
    """Build a :class:`ColorSpec` for any hue range, e.g. ``make_color('blue', [(100, 130)])``."""
    return ColorSpec(name, tuple((int(a), int(b)) for a, b in hue_ranges), s_min, v_min,
                     None if top_rgb is None else tuple(top_rgb), dominant)


def as_color(color):
    """Accept a ColorSpec or a registered name ('red', 'green') and return a ColorSpec."""
    if isinstance(color, ColorSpec):
        return color
    return COLORS[str(color).lower()]


def color_mask(img, color):
    """Boolean (H, W) mask of pixels matching ``color`` in HSV."""
    c = as_color(color)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hm = np.zeros(h.shape, bool)
    for lo, hi in c.hue_ranges:
        hm |= (h >= lo) & (h <= hi)
    return hm & (s > c.s_min) & (v > c.v_min)


def blob_mask(img, color):
    """Looser colour mask: RGB dominance rule if the colour has one, else the HSV mask."""
    c = as_color(color)
    if c.dominant is None:
        return color_mask(img, c)
    ch, mn, mg = c.dominant
    im = img.astype(np.int16)
    others = [i for i in range(3) if i != ch]
    return (im[..., ch] > mn) & ((im[..., ch] - im[..., others[0]]) > mg) & \
           ((im[..., ch] - im[..., others[1]]) > mg)


@dataclass
class CubeDetection:
    """Result of a cube detector.

    x, y: cube centre (m, base frame; for top-face methods this is the top-face centre, i.e.
          the cube axis), yaw_deg in [-45, 45), area = pixels of the whole colour blob,
    top_area = pixels used for the pose (top face), w/h = fitted top-face sides (m, may be 0),
    method = 'top' | 'silhouette' | 'exact' | 'fallback'.
    """
    x: float
    y: float
    yaw_deg: float
    area: int
    top_area: int
    w: float = 0.0
    h: float = 0.0
    method: str = "top"

    @property
    def xy(self):
        return np.array([self.x, self.y])

    def reliable(self, min_top_area=60, max_area=400):
        """True if the top face is big enough and the blob is not implausibly large."""
        return self.top_area >= min_top_area and self.area < max_area


def top_face(mask, v, min_pixels=8):
    """Pick the top face of a cube blob: the brightness (V) level whose pixels sit highest
    in the image.  Returns (top_mask or None, blob_area)."""
    n = int(mask.sum())
    if n < min_pixels:
        return None, n
    best = None
    for lv in np.unique(v[mask]):
        mm = mask & (v == lv)
        if mm.sum() < min_pixels:
            continue
        r = np.nonzero(mm)[0].mean()
        if best is None or r < best[0]:
            best = (r, mm)
    if best is None:
        return None, n
    return best[1], n


def pose_from_mask(mask, z=CUBE_TOP_Z, pixel_center=0.5):
    """(x, y, yaw_deg [-45,45), w, h) of a horizontal face mask, back-projected onto plane z."""
    ys, xs = np.nonzero(mask)
    P = pixel_to_world(np.c_[xs, ys].astype(float), z, pixel_center)[:, :2].astype(np.float32)
    (_, _), (w, h), ang = cv2.minAreaRect(P)
    c = P.mean(0)
    return float(c[0]), float(c[1]), float(wrap90_scalar(ang)), float(w), float(h)


def wrap90_scalar(a):
    return ((a + 45.0) % 90.0) - 45.0


def _raster_cube(corners_xy, c, h, w, x0, y0):
    pts = [np.c_[corners_xy + c, np.full(4, z)] for z in (0.0, CUBE_SIZE)]
    uv = world_to_pixel(np.vstack(pts)) - np.array([x0, y0])
    hull = cv2.convexHull(uv.astype(np.float32))
    canvas = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(canvas, np.round(hull.reshape(-1, 2)).astype(np.int32), 1)
    return canvas


def silhouette_fit(mask, yaw_step=3):
    """Fit a projected cube silhouette to a whole-blob mask (use when the top face is
    merged with a side face or is a sliver).  Search over yaw, centre by moment matching.
    Returns (iou, x, y, yaw_deg [0, 90)) or None.  Accuracy ~4 mm / ~4 deg."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    mc = np.array([xs.mean() + .5, ys.mean() + .5])
    c0 = pixel_to_world(mc, CUBE_MID_Z, 0.0)[:2]
    x0, y0 = int(xs.min()) - 6, int(ys.min()) - 6
    w, h = int(xs.max()) - x0 + 7, int(ys.max()) - y0 + 7
    sub = mask[max(y0, 0):y0 + h, max(x0, 0):x0 + w]
    x0, y0 = max(x0, 0), max(y0, 0)
    mm = np.zeros((h, w), np.uint8)
    mm[:sub.shape[0], :sub.shape[1]] = sub
    s = CUBE_SIZE / 2
    base = np.array([[-s, -s], [s, -s], [s, s], [-s, s]])
    best = None
    for yaw in range(0, 90, yaw_step):
        a = np.radians(yaw)
        Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        corners = base @ Rm.T
        c = c0.copy()
        for _ in range(2):
            canvas = _raster_cube(corners, c, h, w, x0, y0)
            cy_, cx_ = np.nonzero(canvas)
            if len(cx_) == 0:
                break
            hc = np.array([cx_.mean() + .5 + x0, cy_.mean() + .5 + y0])
            c = c + (c0 - pixel_to_world(hc, CUBE_MID_Z, 0.0)[:2])
        canvas = _raster_cube(corners, c, h, w, x0, y0)
        inter = (canvas & mm).sum()
        union = (canvas | mm).sum()
        iou = inter / max(union, 1)
        if best is None or iou > best[0]:
            best = (iou, c[0], c[1], yaw)
    return best


def detect_cube(img, color, top_z=CUBE_TOP_Z, min_blob=120, top_frac=(0.25, 0.75),
                min_iou=0.7, use_silhouette=True):
    """Detect one cube of ``color`` in the head image.

    Method: HSV colour mask -> top face = brightness level highest in the image -> back-project
    to plane ``top_z`` -> minAreaRect gives x, y, yaw (<1 mm, ~1 deg).  If the top face is not a
    sane fraction ``top_frac`` of the blob (merged with a side face / sliver) and the blob has
    >= ``min_blob`` pixels, fit a projected cube silhouette instead (method 'silhouette').

    top_z: height of the top face (0.045 for a cube on the table; 0.09 for one stacked on
           another cube - use it to localise a cube that is being carried/stacked).
    Returns CubeDetection or None if the colour is absent.
    """
    img = np.ascontiguousarray(img)
    m = color_mask(img, color)
    v = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 2]
    tm, area = top_face(m, v)
    if tm is None:
        return None
    ta = int(tm.sum())
    if use_silhouette and area >= min_blob and (ta < top_frac[0] * area or ta > top_frac[1] * area):
        f = silhouette_fit(m)
        if f is not None and f[0] > min_iou:
            return CubeDetection(float(f[1]), float(f[2]), float(wrap90_scalar(f[3])), int(area),
                                 int(area), CUBE_SIZE, CUBE_SIZE, "silhouette")
    x, y, yaw, w, h = pose_from_mask(tm, top_z)
    return CubeDetection(x, y, yaw, int(area), ta, w, h, "top")


def detect_cubes(img, colors, **kw):
    """Dict name -> CubeDetection|None for several colours."""
    return {as_color(c).name: detect_cube(img, c, **kw) for c in colors}


def detect_cube_exact(img, color, top_z=CUBE_TOP_Z, exact_tol=3, min_top=15, max_top=150,
                      min_blob=30, fallback_yaw_deg=-8.0, fallback_bias=(0.0028, 0.0040),
                      pixel_center=0.0):
    """Flat-shade detector: the top face is rendered with one exact RGB (``color.top_rgb``).

    Pixels within ``exact_tol`` (L1) of top_rgb are the top face; the largest component is
    back-projected to ``top_z``.  If it has more than ``max_top`` pixels (merged with a side face)
    or fewer than ``min_top``, falls back to the whole colour blob at mid-cube height with a fixed
    bias and yaw ``fallback_yaw_deg`` (method 'fallback').  Requires ``color.top_rgb``.
    Returns CubeDetection (top_area = #pixels used) or None.
    """
    c = as_color(color)
    if c.top_rgb is None:
        raise ValueError("colour %r has no top_rgb; use detect_cube" % c.name)
    im = img.astype(np.int16)
    m = (np.abs(im - np.array(c.top_rgb)).sum(-1) <= exact_tol).astype(np.uint8)
    n = int(m.sum())
    if min_top <= n <= max_top:
        _, lab, st, _ = cv2.connectedComponentsWithStats(m)
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        ys, xs = np.nonzero(lab == k)
        P = pixel_to_world(np.c_[xs, ys].astype(float), top_z, pixel_center)[:, :2].astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(P)
        return CubeDetection(float(cx), float(cy), float(wrap90_scalar(ang)), n, int(len(xs)),
                             float(w), float(h), "exact")
    bm = blob_mask(img, c).astype(np.uint8)
    if bm.sum() < min_blob:
        return None
    _, lab, st, _ = cv2.connectedComponentsWithStats(bm)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(lab == k)
    P = pixel_to_world(np.c_[xs, ys].astype(float), CUBE_MID_Z, pixel_center)[:, :2]
    cen = P.mean(0)
    return CubeDetection(float(cen[0] + fallback_bias[0]), float(cen[1] + fallback_bias[1]),
                         float(fallback_yaw_deg), int(len(xs)), 100, 0.0, 0.0, "fallback")


# ----------------------------------------------------------------------------- visibility
def expected_pixel_area(x, y, yaw_deg=0.0, z0=0.0, size=CUBE_SIZE):
    """Head-image pixel area of a cube of edge ``size`` with centre (x, y), yaw (deg), resting
    on a surface at height ``z0`` (convex hull of the projected corners)."""
    s = size / 2
    a = np.radians(yaw_deg)
    Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    base = np.array([[-s, -s], [s, -s], [s, s], [-s, s]]) @ Rm.T + [x, y]
    P = np.vstack([np.c_[base, np.full(4, z0)], np.c_[base, np.full(4, z0 + size)]])
    uv = world_to_pixel(P).astype(np.float32)
    return float(cv2.contourArea(cv2.convexHull(uv)))


def cube_visibility(img, color, x=None, y=None, yaw_deg=0.0, z0=0.0, min_pixels=25):
    """Is the cube visible, and how much of it is hidden?

    Without (x, y): returns (visible, pixel_count, None).
    With a known/expected cube pose: returns (visible, pixel_count, occluded_fraction) where the
    fraction is 1 - observed_blob / expected_area clipped to [0, 1] (0 = fully visible).
    visible = observed pixels >= min_pixels.
    """
    n = int(color_mask(img, color).sum())
    vis = n >= min_pixels
    if x is None:
        return vis, n, None
    exp = expected_pixel_area(x, y, yaw_deg, z0)
    return vis, n, float(np.clip(1.0 - n / max(exp, 1.0), 0.0, 1.0))


def cube_moved(prev_xy, new_xy, tol=0.012):
    """True if two xy estimates (m) differ by more than ``tol``."""
    return bool(np.hypot(new_xy[0] - prev_xy[0], new_xy[1] - prev_xy[1]) > tol)


# ----------------------------------------------------------------------------- wrist camera
def wrist_blob(wrist_img, color, min_pixels=30):
    """Colour blob statistics in the wrist image (uint8 RGB 240x320).

    Returns dict(cx, cy, area, bbox=(u0, v0, u1, v1), touches_border) for the largest blob of
    ``color`` or None.  The wrist camera is mounted off-axis and its intrinsics are not
    calibrated in this library, so only pixel-space quantities are returned; use them for
    presence checks ('is the cube between the fingers?') and fine centring via
    :func:`wrist_centering_error`.
    """
    m = color_mask(np.ascontiguousarray(wrist_img), color).astype(np.uint8)
    if m.sum() < min_pixels:
        return None
    _, lab, st, cen = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    u0, v0, w, h, a = st[k]
    H, W = m.shape
    return dict(cx=float(cen[k][0]), cy=float(cen[k][1]), area=int(a),
                bbox=(int(u0), int(v0), int(u0 + w), int(v0 + h)),
                touches_border=bool(u0 <= 0 or v0 <= 0 or u0 + w >= W or v0 + h >= H))


def wrist_centering_error(blob, target_px=(160.0, 120.0)):
    """Pixel offset (du, dv) of a :func:`wrist_blob` from ``target_px`` (the image point where
    a cube between the fingers appears; calibrate it from a demo's grasp frame)."""
    return float(blob["cx"] - target_px[0]), float(blob["cy"] - target_px[1])


def refine_xy_with_wrist(xy_head, blob, target_px, metres_per_px, yaw_deg=0.0):
    """Correct a head-camera xy estimate with a wrist-image offset.

    Rotates the pixel offset (du, dv) by the gripper yaw, scales by ``metres_per_px`` (depends on
    the hand height - measure it) and adds it to ``xy_head``.  Optional and uncalibrated: the
    source policies did not use the wrist camera.  Returns a new (2,) array.
    """
    du, dv = wrist_centering_error(blob, target_px)
    a = np.radians(yaw_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.asarray(xy_head, float) + R @ np.array([dv, du]) * metres_per_px
