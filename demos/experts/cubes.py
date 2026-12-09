"""Scripted, state-based expert for the cube tasks. Vectorised over parallel envs.

It reads privileged cube poses (the policies it produces demos for never do). It moves the
commanded fingertip target toward stage waypoints at a capped speed, so the recorded motion is
smooth and demo-like rather than a step change.

A task is a plan: a sequence of legs, run one after another.
    ("lift", cube)                     approach -> descend -> close -> lift
    ("place", cube, target)            approach -> descend -> close -> lift -> transfer -> lower -> open -> retreat
        target = ("on", other) | ("beside", other) | ("table", fn(priv_init, i) -> xy)
    ("push", cube, other)              pre -> down -> push -> retreat   (gripper closed, cube never lifted)
"""

from __future__ import annotations

import numpy as np

from sim.tasks import BESIDE_OFFSET, CUBE, PUSH_CONTACT, REST_Z, TASKS

HAND_TO_TIP = 0.107
DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # wxyz, gripper pointing down
PUSH_Z = 0.02          # fingertip-centre height while pushing (cube centre is at 0.0225)
PUSH_BACKOFF = 0.03    # start this far behind the cube's near face

SWAP_TEMP = np.array([0.0, -0.10])   # swap_cubes: red waits here, relative to its start
INVERT_SPOT = np.array([0.0, -0.10])  # invert_stack: red goes here, relative to the green cube's start


def _at_init(cube, offset=np.zeros(2)):
    return lambda init, i: init[f"cube_{cube}_init"][i][:2] + offset


PLANS = {
    "lift_red": [("lift", "red")],
    "lift_green": [("lift", "green")],
    "stack_red_on_green": [("place", "red", ("on", "green"))],
    "stack_green_on_red": [("place", "green", ("on", "red"))],
    "place_red_beside_green": [("place", "red", ("beside", "green"))],
    "invert_stack": [("place", "red", ("table", _at_init("green", INVERT_SPOT))),
                     ("place", "green", ("on", "red"))],
    "swap_cubes": [("place", "red", ("table", _at_init("red", SWAP_TEMP))),
                   ("place", "green", ("table", _at_init("red"))),
                   ("place", "red", ("table", _at_init("green")))],
    "push_red_to_green": [("push", "red", "green")],
}
LEG_STAGES = {
    "lift": ["approach", "descend", "close", "lift"],
    "place": ["approach", "descend", "close", "lift", "transfer", "lower", "open", "retreat"],
    "push": ["pre", "down", "push", "retreat"],
}


def _flat(plan):
    out = []
    for j, leg in enumerate(plan):
        for s in LEG_STAGES[leg[0]]:
            out.append((j, s))
    return out + [(len(plan) - 1, "done")]


def stage_names(task):
    flat = _flat(PLANS[task])
    multi = len(PLANS[task]) > 1
    return [f"{j}:{s}" if multi and s != "done" else s for j, s in flat]


STAGES = {t: stage_names(t) for t in PLANS}
WAIT_STEPS = {"close": 10, "open": 8}
STAGE_TIMEOUT = 90  # steps


def quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_of(q) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def down_with_yaw(psi: float) -> np.ndarray:
    """Gripper pointing down, rotated by psi about world z: qz(psi) * qx(pi) = (0, cos psi/2, sin psi/2, 0)."""
    return np.array([0.0, np.cos(psi / 2), np.sin(psi / 2), 0.0])


def fold90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def grasp_yaw(cube_quat) -> float:
    """Gripper yaw aligned with the cube's faces, folded into [-pi/4, pi/4] (a cube is 90-degree symmetric)."""
    return fold90(yaw_of(cube_quat))


def tip_pos(obs, i) -> np.ndarray:
    return obs["hand_pos"][i] + quat_to_mat(obs["hand_quat"][i]) @ np.array([0, 0, HAND_TO_TIP])


class CubeExpert:
    def __init__(self, task: str, num_envs: int, rng: np.random.Generator | None = None,
                 fast: float = 0.025, slow: float = 0.008, tol: float = 0.008, grasp_dz: float = -0.008,
                 carry: float = 0.012, yaw_rate: float = 0.05, push_speed: float = 0.005):
        self.task, self.n = task, num_envs
        self.plan = PLANS[task]
        self.flat = _flat(self.plan)
        self.stages = STAGES[task]
        self.obj, self.other = TASKS[task].obj, TASKS[task].other
        self.rng = rng or np.random.default_rng()
        self.fast, self.slow, self.tol = fast, slow, tol
        self.grasp_dz = grasp_dz  # fingertip-centre target relative to the cube centre (negative = deeper grasp)
        self.carry = carry        # max speed while holding the cube (m/step); faster makes it pivot in the grasp
        self.yaw_rate = yaw_rate  # max gripper yaw change per step (rad)
        self.push_speed = push_speed

    def reset(self, obs):
        self.k = np.zeros(self.n, int)
        self.t = np.zeros(self.n, int)
        self.failed = np.zeros(self.n, bool)
        self.cmd = np.stack([tip_pos(obs, i) for i in range(self.n)])
        self.psi = np.zeros(self.n)       # commanded gripper yaw
        self.psi_goal = np.zeros(self.n)
        self.grip = np.ones(self.n)
        self.push_dir = np.zeros((self.n, 2))
        self.lift_z = np.zeros(self.n)
        self.push_start = np.zeros((self.n, 2))
        # small per-episode variation so demos are not identical
        self.approach_h = self.rng.uniform(0.07, 0.12, self.n)
        self.lift_h = self.rng.uniform(0.15, 0.22, self.n)

    def stage(self, i) -> str:
        return self.flat[self.k[i]][1]

    def leg(self, i):
        return self.plan[self.flat[self.k[i]][0]]

    @property
    def done(self) -> np.ndarray:
        return np.array([self.stage(i) == "done" for i in range(self.n)]) | self.failed

    def _place_xyz(self, obs, i, target, clearance):
        """Where the held cube's centre should go."""
        pr = obs["priv"]
        kind = target[0]
        if kind == "on":
            o = pr[f"cube_{target[1]}_pos"][i]
            return np.array([o[0], o[1], o[2] + CUBE + clearance])
        if kind == "beside":
            xy = pr[f"cube_{target[1]}_pos"][i][:2] + BESIDE_OFFSET
        else:
            xy = target[1](pr, i)
        return np.array([xy[0], xy[1], REST_Z + clearance])

    def _waypoint(self, obs, i):
        s, leg = self.stage(i), self.leg(i)
        pr = obs["priv"]
        cube = pr[f"cube_{leg[1]}_pos"][i]
        if s in ("close", "open", "done"):
            return self.cmd[i], self.slow
        if leg[0] == "push":
            d = self.push_dir[i]
            if s == "pre":
                return np.array([*self.push_start[i], PUSH_Z + 0.08]), self.fast
            if s == "down":
                return np.array([*self.push_start[i], PUSH_Z]), self.slow
            if s == "push":
                other = pr[f"cube_{leg[2]}_pos"][i][:2]
                goal = other - d * (CUBE + 0.004)            # cube centre just short of contact
                return np.array([*(goal - d * (CUBE / 2 + 0.010)), PUSH_Z]), self.push_speed
            if s == "retreat":
                return np.array([*self.push_start[i], PUSH_Z + 0.12]), self.slow
        if s == "approach":
            return cube + [0, 0, self.approach_h[i]], self.fast
        if s == "descend":
            return cube + [0, 0, self.grasp_dz], self.slow
        if s == "lift":
            return np.array([self.cmd[i][0], self.cmd[i][1], self.lift_z[i]]), self.slow
        if s in ("transfer", "lower"):
            # Closed loop on the held cube: correct for where it actually sits in the grasp.
            in_hand = cube - tip_pos(obs, i)
            target = self._place_xyz(obs, i, leg[2], 0.05 if s == "transfer" else 0.004)
            return target - in_hand, (self.carry if s == "transfer" else self.slow)
        if s == "retreat":
            # leave slowly until the fingers are clear of the cube, then speed up
            return (np.array([self.cmd[i][0], self.cmd[i][1], cube[2] + CUBE / 2 + 0.12]),
                    self.slow if self.t[i] < 6 else self.fast)
        raise KeyError(s)

    def _enter(self, obs, i):
        """Set per-stage goals when a stage starts."""
        s, leg = self.stage(i), self.leg(i)
        pr = obs["priv"]
        if s == "lift":
            # lift to the episode's lift height, or higher if the cube started on another cube
            self.lift_z[i] = max(self.lift_h[i], pr[f"cube_{leg[1]}_pos"][i][2] + 0.12)
        if s == "approach":
            self.psi_goal[i] = self.psi[i] + fold90(grasp_yaw(pr[f"cube_{leg[1]}_quat"][i]) - self.psi[i])
        elif s == "transfer":
            tgt = leg[2]
            if tgt[0] == "on":
                # turn the held cube so its faces line up with the cube below
                d = grasp_yaw(pr[f"cube_{tgt[1]}_quat"][i]) - grasp_yaw(pr[f"cube_{leg[1]}_quat"][i])
                self.psi_goal[i] = self.psi[i] + fold90(d)
        elif s == "pre":
            red, other = pr[f"cube_{leg[1]}_pos"][i][:2], pr[f"cube_{leg[2]}_pos"][i][:2]
            d = (other - red) / max(np.linalg.norm(other - red), 1e-6)
            self.push_dir[i] = d
            self.push_start[i] = red - d * (CUBE / 2 + PUSH_BACKOFF)
            # closed fingers' wide side faces the push direction; the gripper is 180-degree symmetric
            phi = np.arctan2(d[1], d[0])
            self.psi_goal[i] = self.psi[i] + ((phi - self.psi[i] + np.pi / 2) % np.pi - np.pi / 2)
        elif s == "retreat" and leg[0] == "push":
            self.push_start[i] = self.cmd[i][:2] - self.push_dir[i] * 0.03  # back off, then up

    def act(self, obs) -> np.ndarray:
        rows = np.zeros((self.n, 8))
        for i in range(self.n):
            if self.failed[i]:
                rows[i] = [*self.cmd[i], *down_with_yaw(self.psi[i]), self.grip[i]]
                continue
            s, leg = self.stage(i), self.leg(i)
            if self.t[i] == 0:
                self._enter(obs, i)
            self.psi[i] += np.clip(self.psi_goal[i] - self.psi[i], -self.yaw_rate, self.yaw_rate)
            wp, vmax = self._waypoint(obs, i)
            d = wp - self.cmd[i]
            dist = np.linalg.norm(d)
            self.cmd[i] = wp if dist <= vmax else self.cmd[i] + d * (vmax / dist)

            if s == "close" or s == "pre":
                self.grip[i] = 0.0
            elif s == "open":
                self.grip[i] = 1.0

            # stage transitions
            self.t[i] += 1
            reached = (dist <= vmax and np.linalg.norm(tip_pos(obs, i) - wp) < self.tol
                       and abs(self.psi_goal[i] - self.psi[i]) < 1e-6)
            if s in WAIT_STEPS:
                reached = self.t[i] >= WAIT_STEPS[s]
            if s == "push":
                pr = obs["priv"]
                gap = np.linalg.norm(pr[f"cube_{leg[1]}_pos"][i][:2] - pr[f"cube_{leg[2]}_pos"][i][:2])
                reached = gap < PUSH_CONTACT - 0.005 or reached
            if s != "done":
                if reached:
                    self.k[i] += 1
                    self.t[i] = 0
                elif self.t[i] > STAGE_TIMEOUT:
                    self.failed[i] = True
            rows[i] = [*self.cmd[i], *down_with_yaw(self.psi[i]), self.grip[i]]
        return rows
