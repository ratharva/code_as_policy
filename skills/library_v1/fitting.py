"""Fit helpers: estimate small constants from demonstrations (used inside a task's fit.py).

``demos`` are the harness demo objects: ``.head_rgb(i)``, ``.actions`` (T, 8), ``.gripper``,
``.gripper_events`` (list of (step, 'close'|'open')).
"""
import json
import os
import numpy as np

from .grasp import default_detector


def save_params(out_dir, params):
    """Write a JSON dict (numpy values converted) to ``out_dir/params.json``."""
    os.makedirs(out_dir, exist_ok=True)

    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    with open(os.path.join(out_dir, "params.json"), "w") as f:
        json.dump(params, f, default=conv)


def load_params(params_dir, default=None):
    """Read ``params_dir/params.json``; return ``default`` ({}) if missing/unreadable."""
    try:
        with open(os.path.join(params_dir, "params.json")) as f:
            return json.load(f)
    except Exception:
        return {} if default is None else default


def fit_grasp_offset(demos, color, detector=None, event_index=0, skip_methods=("fallback",),
                     default_event=30):
    """Median (dx, dy) between the commanded tip xy at the grasp (gripper-close event) and the
    detector's cube xy in the first head frame.  Returns (2,) array in metres (zeros if no
    usable demo).  Fallback detections are skipped because they carry their own bias."""
    det = detector or default_detector(color)
    D = []
    for d in demos:
        r = det(d.head_rgb(0))
        if r is None or r.method in skip_methods:
            continue
        ev = d.gripper_events[event_index][0] if len(d.gripper_events) > event_index else default_event
        a = d.actions[min(int(ev), len(d.actions) - 1)]
        D.append((a[0] - r.x, a[1] - r.y))
    return np.median(np.array(D), 0) if D else np.zeros(2)
