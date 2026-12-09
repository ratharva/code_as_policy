"""The interface every code policy implements, and how the evaluators load one.

A policy directory contains:
    policy.py   defines ``class Policy`` (below)
    fit.py      defines ``fit(demos, out_dir)``: fits numerical parameters from demos and saves
                them under ``out_dir``. ``demos`` is a list of ``forge.data.AgentDemo``.
    params/     whatever ``fit`` wrote (created by the harness)

class Policy:
    def __init__(self, params_dir: str): ...   # load what fit() saved
    def reset(self) -> None: ...                # new episode
    def predict(self, obs: dict) -> np.ndarray: # (H, 8) action chunk, 1 <= H <= 16

obs (no privileged state):
    head_rgb   uint8 (240, 320, 3)    fixed camera across the table, facing the robot
    wrist_rgb  uint8 (240, 320, 3)    camera on the hand, looking along the fingers
    hand_pos   (3,)  panda_hand position, robot base frame (metres)
    hand_quat  (4,)  panda_hand orientation, wxyz
    gripper    float opening in [0, 1] (1 = fully open)
    joint_pos  (9,)  7 arm joints + 2 fingers

action row: [x, y, z, qw, qx, qy, qz, g]
    fingertip-centre target pose in the robot base frame (0.107 m beyond panda_hand along its z)
    g > 0.5 opens the gripper, otherwise it closes.
Control runs at 15 Hz. The harness calls ``predict`` every EXEC_STEPS steps and executes the
first EXEC_STEPS rows of the chunk (fewer if the chunk is shorter). Targets are rate-limited to
5 cm per step and clamped to the workspace by the safety layer.
"""

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path

import numpy as np

HORIZON = 16
EXEC_STEPS = 4


def load_policy_class(policy_dir: str | Path):
    """Import ``policy.py`` from ``policy_dir`` under a unique module name and return its Policy class."""
    policy_dir = Path(policy_dir).resolve()
    name = f"_policy_{uuid.uuid4().hex[:8]}"
    spec = importlib.util.spec_from_file_location(name, policy_dir / "policy.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(policy_dir))  # let policy.py import helpers next to it
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(policy_dir))
    return mod.Policy


def load_fit_fn(policy_dir: str | Path):
    policy_dir = Path(policy_dir).resolve()
    spec = importlib.util.spec_from_file_location(f"_fit_{uuid.uuid4().hex[:8]}", policy_dir / "fit.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(policy_dir))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(policy_dir))
    return mod.fit


def check_chunk(chunk) -> np.ndarray:
    a = np.asarray(chunk, dtype=np.float64)
    if a.ndim == 1:
        a = a[None]
    if a.ndim != 2 or a.shape[1] != 8 or not (1 <= len(a) <= HORIZON):
        raise ValueError(f"predict() must return (H, 8) with 1 <= H <= {HORIZON}; got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("predict() returned non-finite values")
    return a
