"""Hand-written reference policy for lift_red: fit step.

Learns from demo actions only (no privileged state):
  - grasp / approach / lift heights and carry speed
  - how many steps the gripper is held closed before lifting
  - a ridge correction from the head-camera red-centroid ray/table intersection to the demo grasp xy
"""

import json

import numpy as np

from forge.data import HEAD_K, T_WORLD_HEADCAM
from skills.move.primitives import RidgeRegressor

PLANE_Z = 0.0225  # cube centre height on the table


def red_centroid(img):
    im = img.astype(int)
    m = (im[..., 0] > 120) & (im[..., 0] > 2 * im[..., 1]) & (im[..., 0] > 2 * im[..., 2])
    v, u = np.nonzero(m)
    return (float(u.mean()), float(v.mean())) if len(u) > 5 else None


def ray_to_plane(u, v, z=PLANE_Z):
    d_cam = np.linalg.inv(HEAD_K) @ np.array([u, v, 1.0])
    R, o = T_WORLD_HEADCAM[:3, :3], T_WORLD_HEADCAM[:3, 3]
    d = R @ d_cam
    s = (z - o[2]) / d[2]
    return (o + s * d)[:2]


def fit(demos, out_dir):
    X, Y, grasp_z, approach_z, lift_z, wait, speed = [], [], [], [], [], [], []
    for d in demos:
        a = d.actions
        closes = [t for t, e in d.gripper_events if e == "close"]
        if not closes:
            continue
        tc = closes[0]
        c = red_centroid(d.head_rgb(0))
        if c is None:
            continue
        X.append(ray_to_plane(*c))
        Y.append(a[tc, :2])
        grasp_z.append(a[tc, 2])
        near = np.flatnonzero(np.linalg.norm(a[:tc, :2] - a[tc, :2], axis=1) < 0.005)
        approach_z.append(a[near[0], 2] if len(near) else a[tc, 2] + 0.1)
        lift_z.append(a[-1, 2])
        rise = np.flatnonzero(a[tc:, 2] > a[tc, 2] + 0.003)
        wait.append(int(rise[0]) if len(rise) else 10)
        step = np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1)
        speed.append(np.median(step[step > 0.001]))
    reg = RidgeRegressor(alpha=1e-4).fit(np.array(X), np.array(Y))
    params = {
        "W": reg.W.tolist(), "mu": reg.mu.tolist(), "sd": reg.sd.tolist(),
        "grasp_z": float(np.median(grasp_z)), "approach_z": float(np.median(approach_z)),
        "lift_z": float(np.median(lift_z)), "close_wait": int(np.median(wait)), "speed": float(np.median(speed)),
        "fit_residual_mm": float(1000 * np.mean(np.linalg.norm(reg.predict(np.array(X)) - np.array(Y), axis=1))),
    }
    with open(f"{out_dir}/params.json", "w") as f:
        json.dump(params, f, indent=1)
