"""Motion primitives a code policy fits to demonstrations (after Pixel Code Policy, Sec. III-B).

- ``RidgeRegressor``: a = W^T psi(z, s), W fit by ridge regression.
- ``DemoBlender``: weighted average of demo action chunks, w_j ∝ k(||z - z_j||).
- ``rigid_retarget``: apply the rigid transform taking a demo object pose to the
  observed one, to that demo's end-effector trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RidgeRegressor:
    alpha: float = 1e-3
    W: np.ndarray | None = None
    mu: np.ndarray | None = None
    sd: np.ndarray | None = None

    def fit(self, X, Y) -> "RidgeRegressor":
        X = np.asarray(X, float)
        Y = np.asarray(Y, float).reshape(len(X), -1)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Xb = self._feat(X)
        A = Xb.T @ Xb + self.alpha * np.eye(Xb.shape[1])
        A[-1, -1] -= self.alpha  # don't regularise the bias
        self.W = np.linalg.solve(A, Xb.T @ Y)
        return self

    def _feat(self, X):
        Xn = (X - self.mu) / self.sd
        return np.hstack([Xn, np.ones((len(Xn), 1))])

    def predict(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        return self._feat(X) @ self.W


@dataclass
class DemoBlender:
    bandwidth: float = 0.05
    keys: np.ndarray | None = None      # (N, d) features per demo
    chunks: np.ndarray | None = None    # (N, H, A) action chunks

    def fit(self, keys, chunks) -> "DemoBlender":
        self.keys = np.asarray(keys, float)
        self.chunks = np.asarray(chunks, float)
        return self

    def weights(self, z) -> np.ndarray:
        d = np.linalg.norm(self.keys - np.asarray(z, float), axis=1)
        logw = -0.5 * (d / self.bandwidth) ** 2
        w = np.exp(logw - logw.max())
        return w / w.sum()

    def predict(self, z) -> np.ndarray:
        w = self.weights(z)
        return np.tensordot(w, self.chunks, axes=1)


def _quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _mat_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        v = np.zeros(3)
        v[i] = 0.25 * s
        v[j] = (R[j, i] + R[i, j]) / s
        v[k] = (R[k, i] + R[i, k]) / s
        q = [(R[k, j] - R[j, k]) / s, *v]
    q = np.array(q)
    return q if q[0] >= 0 else -q


def pose_to_mat(pos, quat_wxyz) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _quat_to_mat(np.asarray(quat_wxyz, float))
    T[:3, 3] = pos
    return T


def rigid_retarget(traj, demo_obj_pose, obs_obj_pose) -> np.ndarray:
    """Map a demo EE trajectory (H, 8: xyz, wxyz, grip) into the observed object frame.

    Poses are 4x4 matrices of the object in the world frame.
    """
    traj = np.asarray(traj, float)
    T = np.asarray(obs_obj_pose) @ np.linalg.inv(np.asarray(demo_obj_pose))
    out = traj.copy()
    for i, row in enumerate(traj):
        P = T @ pose_to_mat(row[:3], row[3:7])
        out[i, :3] = P[:3, 3]
        out[i, 3:7] = _mat_to_quat(P[:3, :3])
    return out
