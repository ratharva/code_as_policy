"""Motion primitives: action rows/chunks and rate-limited moves.

Action row = ``[x, y, z, qw, qx, qy, qz, g]``: fingertip-centre target (m, base frame), gripper
orientation quaternion [w, x, y, z], gripper command g (> 0.5 open, 0 close).  A chunk is an
``(H, 8)`` array of consecutive rows (control at 15 Hz).
"""
import numpy as np

from .geometry import quat_yaw

H_DEFAULT = 8


def make_row(pos, quat, g):
    """One action row from tip position (3,), quaternion (4,), gripper g (float)."""
    return np.concatenate([np.asarray(pos, float), np.asarray(quat, float), [float(g)]])


def hold_chunk(pos, quat, g, n=H_DEFAULT):
    """``n`` identical rows (stay where you are / keep the gripper command)."""
    return np.tile(make_row(pos, quat, g), (n, 1))


def step_toward(cur, tgt, vmax):
    """Move ``cur`` toward ``tgt`` by at most ``vmax`` (m, Euclidean).  Returns a new array."""
    cur = np.asarray(cur, float)
    tgt = np.asarray(tgt, float)
    d = tgt - cur
    n = np.linalg.norm(d)
    if n <= vmax:
        return tgt.copy()
    return cur + d / n * vmax


def rows_toward(start, goal, quat, g, speed, n=H_DEFAULT):
    """Chunk of ``n`` rows moving from ``start`` toward ``goal`` at <= ``speed`` m per row.

    start/goal: (3,) tip positions (m); quat constant over the chunk; g constant.
    """
    rows = []
    cur = np.asarray(start, float).copy()
    goal = np.asarray(goal, float)
    for _ in range(n):
        d = goal - cur
        nn = np.linalg.norm(d)
        if nn > speed:
            d = d / nn * speed
        cur = cur + d
        rows.append(make_row(cur, quat, g))
    return np.array(rows)


def step_yaw(cur_deg, target_deg, max_step_deg):
    """Rate-limited yaw update (degrees)."""
    return cur_deg + float(np.clip(target_deg - cur_deg, -max_step_deg, max_step_deg))


class CommandedPose:
    """Internal commanded tip pose (xyz in m, yaw in deg) advanced by rate-limited steps.

    Policies that track their own command (rather than the measured hand) stay smooth even if the
    arm lags.  ``chunk`` produces ``n`` rows, each advanced by one ``advance`` call.
    """

    def __init__(self, xyz, yaw_deg=0.0):
        self.xyz = np.asarray(xyz, float).copy()
        self.yaw = float(yaw_deg)

    def advance(self, target_xyz=None, target_yaw=None, speed=0.02, yaw_rate=6.0):
        """One control step toward target (any may be None = keep).  Returns self."""
        if target_xyz is not None:
            self.xyz = step_toward(self.xyz, target_xyz, speed)
        if target_yaw is not None:
            self.yaw = step_yaw(self.yaw, target_yaw, yaw_rate)
        return self

    def row(self, g):
        return make_row(self.xyz, quat_yaw(self.yaw), g)

    def chunk(self, n, g, target_xyz=None, target_yaw=None, speed=0.02, yaw_rate=6.0):
        rows = []
        for _ in range(n):
            self.advance(target_xyz, target_yaw, speed, yaw_rate)
            rows.append(self.row(g))
        return np.array(rows)


def reached(cur, target, tol_xy=0.004, tol_z=0.004):
    """True if tip ``cur`` is within ``tol_xy`` horizontally and ``tol_z`` vertically of target."""
    cur = np.asarray(cur, float)
    target = np.asarray(target, float)
    return bool(np.linalg.norm(cur[:2] - target[:2]) < tol_xy and abs(cur[2] - target[2]) < tol_z)
