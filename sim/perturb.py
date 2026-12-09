"""Eval-time perturbations: things the demos never show, applied mid-episode.

Demos are clean. These perturbations test whether a policy reacts to what it sees instead of
replaying a plan made from the first frame:

    nudge   once, before the grasp (step 8..20), the cube slides 4-8 cm and turns 20-45 deg (if it
            started on the other cube, it falls off onto the table). Skipped if the cube is in the
            hand or has already moved.
    drop    the first time the cube is held 3 cm above where it started, it "slips": it reappears
            on the table 7-10 cm from the fingers, and the fingers close on nothing.

Each perturbation fires at most once per episode. Triggers read privileged state; policies only
see the consequences through their cameras and gripper. Sampling is seeded per (seed, env).
"""

from __future__ import annotations

import numpy as np

from sim.tasks import CUBE, REST_Z

KINDS = ("nudge", "drop")
X_RANGE, Y_RANGE = (0.35, 0.68), (-0.28, 0.28)
MIN_GAP = 0.08  # metres between the cube centres after a move


def _yaw(q_wxyz):
    w, x, y, z = q_wxyz
    return 2 * np.arctan2(z, w)


def _yaw_quat(psi):
    return np.array([np.cos(psi / 2), 0.0, 0.0, np.sin(psi / 2)])


def _tip(hand_pos, hand_quat):
    from skills.move.primitives import _quat_to_mat

    return hand_pos + _quat_to_mat(hand_quat) @ np.array([0.0, 0.0, 0.107])


class Perturber:
    def __init__(self, kinds, num_envs: int, seed: int, obj: str = "red", other: str = "green"):
        bad = set(kinds) - set(KINDS)
        if bad:
            raise ValueError(f"unknown perturbation(s) {sorted(bad)}; choose from {KINDS}")
        self.kinds = tuple(kinds)
        self.obj, self.other = obj, other
        self.n = num_envs
        self.rng = [np.random.default_rng([int(seed), i, 7]) for i in range(num_envs)]
        self.t_nudge = np.array([r.integers(8, 21) for r in self.rng])
        self.fired = {k: np.zeros(num_envs, bool) for k in self.kinds}
        self.events: list[list[dict]] = [[] for _ in range(num_envs)]

    def _place(self, i, centre, r_lo, r_hi, green_xy):
        rng = self.rng[i]
        for _ in range(100):
            a = rng.uniform(0, 2 * np.pi)
            p = centre[:2] + rng.uniform(r_lo, r_hi) * np.array([np.cos(a), np.sin(a)])
            if (X_RANGE[0] <= p[0] <= X_RANGE[1] and Y_RANGE[0] <= p[1] <= Y_RANGE[1]
                    and np.linalg.norm(p - green_xy) >= MIN_GAP):
                return p
        return None

    def apply(self, sim, obs, t: int, active) -> list[int]:
        """Call after each executed chunk; t = steps executed so far. Returns envs that were changed."""
        moves = []  # (env, pos, quat, event)
        pr = obs["priv"]
        for i in range(self.n):
            if not active[i]:
                continue
            red, green = pr[f"cube_{self.obj}_pos"][i], pr[f"cube_{self.other}_pos"][i]  # moved cube, other cube
            yaw = _yaw(pr[f"cube_{self.obj}_quat"][i])
            # relative to where the cube started (it may start on top of the other cube)
            start = pr.get(f"cube_{self.obj}_init", np.array([[np.nan, np.nan, REST_Z]] * self.n))[i]
            held = red[2] > start[2] + 0.03 and obs["gripper"][i] < 0.9
            tip = _tip(obs["hand_pos"][i], obs["hand_quat"][i])
            at_start = abs(red[2] - start[2]) < 0.005 and (np.isnan(start[0]) or np.linalg.norm(red[:2] - start[:2]) < 0.01)
            in_hand = np.linalg.norm(tip - red) < 0.035 and obs["gripper"][i] < 0.9
            if "nudge" in self.kinds and not self.fired["nudge"][i] and t >= self.t_nudge[i]:
                self.fired["nudge"][i] = True
                if not at_start or in_hand:
                    self.events[i].append({"kind": "nudge", "step": t, "skipped": "cube already grasped or moved"})
                    continue
                p = self._place(i, red, 0.04, 0.08, green[:2])
                if p is not None:
                    dpsi = self.rng[i].uniform(np.radians(20), np.radians(45)) * self.rng[i].choice([-1, 1])
                    moves.append((i, [p[0], p[1], REST_Z], _yaw_quat(yaw + dpsi),
                                  {"kind": "nudge", "step": t, "moved_m": round(float(np.linalg.norm(p - red[:2])), 3),
                                   "turned_deg": round(float(np.degrees(dpsi)), 1)}))
            elif "drop" in self.kinds and not self.fired["drop"][i] and held:
                self.fired["drop"][i] = True
                tip = _tip(obs["hand_pos"][i], obs["hand_quat"][i])
                p = self._place(i, tip, 0.07, 0.10, green[:2])
                if p is not None:
                    psi = yaw + self.rng[i].uniform(-np.pi / 4, np.pi / 4)
                    moves.append((i, [p[0], p[1], REST_Z], _yaw_quat(psi),
                                  {"kind": "drop", "step": t, "held_at_z": round(float(red[2]), 3)}))
        if moves:
            ids = [m[0] for m in moves]
            sim.set_object_pose(f"cube_{self.obj}", ids, np.array([m[1] for m in moves]), np.array([m[2] for m in moves]))
            for i, *_, ev in moves:
                self.events[i].append(ev)
        return [m[0] for m in moves]


__all__ = ["Perturber", "KINDS", "CUBE"]
