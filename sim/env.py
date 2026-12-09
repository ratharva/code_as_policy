"""Thin wrapper over the Isaac Lab tabletop env: the only simulator interface the rest of SkillForge uses.

Conventions at this boundary (everything outside ``sim/`` uses them):
    quaternions   (w, x, y, z)
    positions     metres, robot base frame (= env frame; the robot sits at the env origin)
    action row    [x, y, z, qw, qx, qy, qz, gripper]  fingertip-centre target, gripper opening in [0, 1]
    images        uint8 (H, W, 3)

Every action chunk passes through ``safety.ActionGuard`` before it reaches the simulator.

    with TabletopSim(num_envs=8) as sim:
        obs = sim.reset(seed=0)
        obs = sim.step_chunk(chunks)      # chunks: (num_envs, H, 8)
"""

from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from safety.guard import ActionGuard, UnsafeAction

TASK_ID = "SkillForge-Tabletop-v0"
GPU_SLOTS = int(os.environ.get("SKILLFORGE_GPU_SLOTS", "3"))
LOCK_DIR = Path(__file__).resolve().parents[1] / "runs" / ".gpu_locks"


@contextlib.contextmanager
def gpu_slot(poll_s: float = 5.0):
    """Hold one of GPU_SLOTS machine-wide slots while a simulator is open, so parallel agent runs
    cannot open more simulators than fit in GPU memory. Slots are released when the process exits."""
    import fcntl

    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        for k in range(GPU_SLOTS):
            f = open(LOCK_DIR / f"slot{k}.lock", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            try:
                yield k
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
            return
        time.sleep(poll_s)


def xyzw_to_wxyz(q):
    q = np.asarray(q)
    return np.concatenate([q[..., 3:4], q[..., :3]], axis=-1)


def wxyz_to_xyzw(q):
    q = np.asarray(q)
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)


@dataclass
class StepInfo:
    unsafe: list[str | None]          # per env: rejection reason, or None
    guard_reports: list[list[str]]    # per env: clamping notes


class TabletopSim:
    def __init__(self, num_envs: int = 8, device: str = "cuda:0", episode_length_s: float | None = None):
        self.num_envs = num_envs
        self.device = device
        self.episode_length_s = episode_length_s
        self.guards = [ActionGuard() for _ in range(num_envs)]
        self._stack = contextlib.ExitStack()
        self.env = None
        self.obs = None
        self._init = None   # cube positions at episode start (after any task init), per cube name
        self._maxz = None   # highest centre height of each cube since episode start

    # ---- lifecycle ----
    def __enter__(self):
        import gymnasium as gym
        from isaaclab.app.sim_launcher import launch_simulation
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        import sim.tabletop  # noqa: F401  (registers the task)

        self._stack.enter_context(gpu_slot())
        cfg = parse_env_cfg(TASK_ID, device=self.device, num_envs=self.num_envs)
        if self.episode_length_s is not None:
            cfg.episode_length_s = self.episode_length_s
        self._stack.enter_context(launch_simulation(cfg, {"headless": True}))
        self.env = gym.make(TASK_ID, cfg=cfg)
        self._stack.callback(self.env.close)
        return self

    def __exit__(self, *exc):
        self._stack.close()
        return False

    # ---- conversion ----
    def _np_obs(self, obs) -> dict:
        p, q = obs["policy"], obs["privileged"]
        ee = p["ee_pose"].cpu().numpy()
        out = {
            "head_rgb": p["head_rgb"].cpu().numpy().astype(np.uint8),
            "wrist_rgb": p["wrist_rgb"].cpu().numpy().astype(np.uint8),
            "hand_pos": ee[:, :3],
            "hand_quat": xyzw_to_wxyz(ee[:, 3:7]),
            "joint_pos": p["joint_pos"].cpu().numpy(),
            "gripper": np.clip(p["joint_pos"].cpu().numpy()[:, 7] / 0.04, 0, 1),
            # privileged: for scripted experts and success checks only, never given to policies
            "priv": {
                "cube_red_pos": q["cube_red"].cpu().numpy(),
                "cube_red_quat": xyzw_to_wxyz(q["cube_red_quat"].cpu().numpy()),
                "cube_green_pos": q["cube_green"].cpu().numpy(),
                "cube_green_quat": xyzw_to_wxyz(q["cube_green_quat"].cpu().numpy()),
            },
        }
        self._add_episode_state(out["priv"])
        return out

    CUBES = ("red", "green")

    def _add_episode_state(self, priv):
        """priv cube_<c>_init (start position) and cube_<c>_maxz (highest centre height so far)."""
        if self._init is None:
            return
        for c in self.CUBES:
            self._maxz[c] = np.maximum(self._maxz[c], priv[f"cube_{c}_pos"][:, 2])
            priv[f"cube_{c}_init"] = self._init[c]
            priv[f"cube_{c}_maxz"] = self._maxz[c].copy()

    def _to_isaac(self, rows: np.ndarray):
        import torch

        a = np.empty((len(rows), 8), dtype=np.float32)
        a[:, :3] = rows[:, :3]
        a[:, 3:7] = wxyz_to_xyzw(rows[:, 3:7])
        a[:, 7] = np.where(rows[:, 7] > 0.5, 1.0, -1.0)  # binary gripper: +1 open, -1 close
        return torch.as_tensor(a, device=self.env.unwrapped.device)

    # ---- API ----
    def reset(self, seed: int | None = None, init=None) -> dict:
        """Reset all envs. ``init(sim, obs, seed) -> obs`` sets a task's start state (e.g. a stack)."""
        obs, _ = self.env.reset(seed=seed)
        for g in self.guards:
            g.reports.clear()
        self._init = None
        self.obs = self._np_obs(obs)
        if init is not None:
            self.obs = init(self, self.obs, seed)
        pr = self.obs["priv"]
        self._init = {c: pr[f"cube_{c}_pos"].copy() for c in self.CUBES}
        self._maxz = {c: pr[f"cube_{c}_pos"][:, 2].copy() for c in self.CUBES}
        self._add_episode_state(pr)
        return self.obs

    def hold_action(self) -> np.ndarray:
        """(num_envs, 8): stay at the current fingertip pose with the current gripper state."""
        from skills.move.primitives import _quat_to_mat

        rows = np.zeros((self.num_envs, 8))
        for i in range(self.num_envs):
            R = _quat_to_mat(self.obs["hand_quat"][i])
            rows[i, :3] = self.obs["hand_pos"][i] + R @ np.array([0.0, 0.0, 0.107])
            rows[i, 3:7] = self.obs["hand_quat"][i]
            rows[i, 7] = self.obs["gripper"][i]
        return rows

    def set_object_pose(self, name: str, env_ids, pos, quat_wxyz):
        """Teleport a rigid object (e.g. "cube_red") in the given envs and zero its velocity.

        pos is in the env frame (n, 3), quat_wxyz (n, 4). Used by eval-time perturbations only.
        """
        import torch

        env = self.env.unwrapped
        obj = env.scene[name]
        ids = torch.as_tensor(np.asarray(env_ids), device=env.device, dtype=torch.long)
        origins = env.scene.env_origins
        origins = origins.torch if hasattr(origins, "torch") else origins
        p = torch.as_tensor(np.asarray(pos), dtype=torch.float32, device=env.device) + origins[ids]
        q = torch.as_tensor(wxyz_to_xyzw(np.asarray(quat_wxyz)), dtype=torch.float32, device=env.device)
        obj.write_root_pose_to_sim_index(root_pose=torch.cat([p, q], -1), env_ids=ids)
        obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(ids), 6, device=env.device), env_ids=ids)

    def step_chunk(self, chunks, record: list | None = None):
        """Execute action chunks (num_envs, H, 8). Unsafe chunks are replaced by holding still.

        Returns (obs, StepInfo). If ``record`` is a list, each step's obs is appended to it.
        """
        chunks = np.asarray(chunks, dtype=np.float64)
        n, H = chunks.shape[:2]
        assert n == self.num_envs, (n, self.num_envs)
        hold = self.hold_action()
        safe = np.empty_like(chunks)
        unsafe: list[str | None] = [None] * n
        for i in range(n):
            try:
                safe[i] = self.guards[i].check(chunks[i], current_pos=hold[i, :3])
            except UnsafeAction as e:
                unsafe[i] = str(e)
                safe[i] = np.repeat(hold[i : i + 1], H, axis=0)
        for t in range(H):
            obs, *_ = self.env.step(self._to_isaac(safe[:, t]))
            self.obs = self._np_obs(obs)
            if record is not None:
                record.append(self.obs)
        return self.obs, StepInfo(unsafe, [list(g.reports) for g in self.guards])
