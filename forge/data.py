"""What the coding agent and its policies may see: demos with privileged state stripped.

The agent gets what Pixel Code Policy's agent got: RGB from both cameras, robot state and
expert actions. It does NOT get cube poses or the scripted expert's stage labels. Those stay in
data/demos/ for evaluation only. ``export_agent_demos`` writes a priv-free copy to data/agent/.

    demos = load_agent_demos("lift_red")
    d = demos[0]; d.head_rgb(0); d.actions; d.gripper_events
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "data" / "agent"
OBS_KEYS = ("hand_pos", "hand_quat", "gripper", "joint_pos")
FIT_HELD_SEED = 0
N_HELD = 10

# Head camera calibration (from the simulator). Pinhole, 320x240, no distortion.
# T_WORLD_CAM maps points from the camera's optical frame (+z forward, +x right, +y down) to the
# robot base frame.
HEAD_K = np.array([[274.875, 0.0, 160.0], [0.0, 274.875, 120.0], [0.0, 0.0, 1.0]])
_q = np.array([0.2989, -0.6408, -0.6408, 0.2988])  # wxyz, ROS optical convention
_q = _q / np.linalg.norm(_q)
_w, _x, _y, _z = _q
_R = np.array([
    [1 - 2 * (_y * _y + _z * _z), 2 * (_x * _y - _z * _w), 2 * (_x * _z + _y * _w)],
    [2 * (_x * _y + _z * _w), 1 - 2 * (_x * _x + _z * _z), 2 * (_y * _z - _x * _w)],
    [2 * (_x * _z - _y * _w), 2 * (_y * _z + _x * _w), 1 - 2 * (_x * _x + _y * _y)],
])
T_WORLD_HEADCAM = np.eye(4)
T_WORLD_HEADCAM[:3, :3] = _R
T_WORLD_HEADCAM[:3, 3] = [1.25, 0.0, 0.7]


def project_head(points_world: np.ndarray) -> np.ndarray:
    """Project (N, 3) robot-frame points to (N, 2) head-camera pixels (u right, v down)."""
    p = np.atleast_2d(points_world)
    T = np.linalg.inv(T_WORLD_HEADCAM)
    pc = (T[:3, :3] @ p.T).T + T[:3, 3]
    uvw = (HEAD_K @ pc.T).T
    return uvw[:, :2] / uvw[:, 2:3]


@dataclass
class AgentDemo:
    name: str
    path: Path
    hand_pos: np.ndarray      # (T, 3)   hand (panda_hand) position, robot base frame
    hand_quat: np.ndarray     # (T, 4)   wxyz
    gripper: np.ndarray       # (T,)     opening in [0, 1] (1 = open)
    joint_pos: np.ndarray     # (T, 9)
    actions: np.ndarray       # (T, 8)   [x, y, z, qw, qx, qy, qz, g] fingertip-centre target, g: 1 open / 0 close
    attrs: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.actions)

    def _img(self, key, t):
        import h5py

        with h5py.File(self.path, "r") as f:
            ds = f[self.name][key]
            return ds[t] if t is not None else ds[:]

    def head_rgb(self, t=None) -> np.ndarray:
        """uint8 (240, 320, 3) for an int t, (T, 240, 320, 3) for t=None, or a slice."""
        return self._img("head_rgb", t)

    def wrist_rgb(self, t=None) -> np.ndarray:
        return self._img("wrist_rgb", t)

    def obs(self, t: int) -> dict:
        """The observation dict a policy receives at step t (same keys as at run time)."""
        return {
            "head_rgb": self.head_rgb(t), "wrist_rgb": self.wrist_rgb(t),
            "hand_pos": self.hand_pos[t], "hand_quat": self.hand_quat[t],
            "gripper": float(self.gripper[t]), "joint_pos": self.joint_pos[t],
        }

    @property
    def gripper_events(self) -> list[tuple[int, str]]:
        g = self.actions[:, 7] > 0.5
        return [(int(t), "open" if g[t] else "close") for t in np.flatnonzero(g[1:] != g[:-1]) + 1]


def export_agent_demos(task: str) -> Path:
    """Copy data/demos/<task>.hdf5 to data/agent/<task>.hdf5 without priv/ or stage."""
    import h5py

    src = ROOT / "data" / "demos" / f"{task}.hdf5"
    dst = AGENT_DIR / f"{task}.hdf5"
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(src, "r") as fi, h5py.File(dst, "w") as fo:
        fo.attrs.update(task=fi.attrs["task"], instruction=fi.attrs["instruction"])
        for name in sorted(k for k in fi if k.startswith("demo_")):
            g = fo.create_group(name)
            for k in (*OBS_KEYS, "actions", "head_rgb", "wrist_rgb"):
                fi.copy(fi[name][k], g, name=k)
            g.attrs["length"] = int(fi[name].attrs["length"])
    return dst


def agent_dir() -> Path:
    """Where agent demos are read from. A run limited to fewer demos points SKILLFORGE_AGENT_DIR at a folder
    holding only its subset, so the agent's own scripts cannot see the rest."""
    return Path(os.environ.get("SKILLFORGE_AGENT_DIR", AGENT_DIR))


def export_demo_subset(task: str, n: int, out_dir: Path) -> Path:
    """Copy the first n agent demos of a task into out_dir/<task>.hdf5."""
    import h5py

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{task}.hdf5"
    with h5py.File(AGENT_DIR / f"{task}.hdf5", "r") as fi, h5py.File(dst, "w") as fo:
        fo.attrs.update(dict(fi.attrs))
        names = sorted(k for k in fi if k.startswith("demo_"))[:n]
        if len(names) < n:
            raise ValueError(f"{task} has only {len(names)} demos")
        for name in names:
            fi.copy(fi[name], fo, name=name)
    return dst


def load_agent_demos(task: str, root: Path | None = None) -> list[AgentDemo]:
    import h5py

    path = Path(root or agent_dir()) / f"{task}.hdf5"
    out = []
    with h5py.File(path, "r") as f:
        for name in sorted(k for k in f if k.startswith("demo_")):
            g = f[name]
            assert "priv" not in g and "stage" not in g, "agent demos must not contain privileged data"
            out.append(AgentDemo(name, path, *(g[k][:] for k in (*OBS_KEYS, "actions")), attrs=dict(g.attrs)))
    return out


def fit_held_split(demos: list, n_held: int | None = None, seed: int = FIT_HELD_SEED):
    """The fixed split ``validate`` uses: fit on the first list, score on the held-out second list.
    10 held out of 50; with fewer demos, a fifth (at least 2)."""
    if n_held is None:
        n_held = N_HELD if len(demos) >= 50 else max(2, len(demos) // 5)
    idx = np.random.default_rng(seed).permutation(len(demos))
    held = set(idx[:n_held].tolist())
    return [d for i, d in enumerate(demos) if i not in held], [d for i, d in enumerate(demos) if i in held]
