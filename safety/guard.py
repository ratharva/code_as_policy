"""Safety layer around generated policies.

Every action chunk coming out of a generated policy passes through ``ActionGuard``
before it reaches the simulator. Bad chunks are clamped when that is safe and
rejected (raising ``UnsafeAction``) when they are not.

Action layout (single arm, absolute end-effector targets), one row per step:
    [x, y, z, qw, qx, qy, qz, gripper]   gripper in [0, 1]
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ACTION_DIM = 8


class UnsafeAction(RuntimeError):
    """Raised when a chunk cannot be made safe by clamping."""


@dataclass
class Workspace:
    lo: np.ndarray = field(default_factory=lambda: np.array([0.2, -0.45, 0.0]))
    hi: np.ndarray = field(default_factory=lambda: np.array([0.8, 0.45, 0.6]))


@dataclass
class ActionGuard:
    workspace: Workspace = field(default_factory=Workspace)
    horizon: int = 16
    max_step: float = 0.05  # metres between consecutive targets
    reports: list[str] = field(default_factory=list)

    def check(self, chunk, current_pos=None) -> np.ndarray:
        a = np.asarray(chunk, dtype=np.float64)
        if a.ndim == 1:
            a = a[None]
        if a.ndim != 2 or a.shape[1] != ACTION_DIM:
            raise UnsafeAction(f"bad action shape {a.shape}, want (H, {ACTION_DIM})")
        if a.shape[0] == 0 or a.shape[0] > self.horizon:
            raise UnsafeAction(f"chunk length {a.shape[0]} outside 1..{self.horizon}")
        if not np.all(np.isfinite(a)):
            raise UnsafeAction("non-finite values in action chunk")
        a = a.copy()

        clipped = np.clip(a[:, :3], self.workspace.lo, self.workspace.hi)
        if not np.allclose(clipped, a[:, :3]):
            self.reports.append("position clamped to workspace")
        a[:, :3] = clipped

        q = a[:, 3:7]
        n = np.linalg.norm(q, axis=1, keepdims=True)
        if np.any(n < 1e-6):
            raise UnsafeAction("zero quaternion")
        a[:, 3:7] = q / n

        g = np.clip(a[:, 7], 0.0, 1.0)
        if not np.allclose(g, a[:, 7]):
            self.reports.append("gripper clamped to [0, 1]")
        a[:, 7] = g

        prev = None if current_pos is None else np.asarray(current_pos, dtype=np.float64)
        for i in range(len(a)):
            if prev is not None:
                d = a[i, :3] - prev
                dist = np.linalg.norm(d)
                if dist > self.max_step:
                    a[i, :3] = prev + d * (self.max_step / dist)
                    self.reports.append(f"step {i} rate-limited ({dist:.3f} m)")
            prev = a[i, :3]
        return a
