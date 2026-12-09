"""Hand-written reference policy for lift_red: locate -> approach -> descend -> close -> lift."""

import json

import numpy as np
from fit import ray_to_plane, red_centroid

from skills.move.primitives import RidgeRegressor

DOWN = np.array([0.0, 1.0, 0.0, 0.0])
HAND_TO_TIP = 0.107
H = 16


def _tip(obs):
    w, x, y, z = obs["hand_quat"]
    zaxis = np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])
    return obs["hand_pos"] + HAND_TO_TIP * zaxis


class Policy:
    def __init__(self, params_dir):
        with open(f"{params_dir}/params.json") as f:
            self.p = json.load(f)
        self.reg = RidgeRegressor(W=np.array(self.p["W"]), mu=np.array(self.p["mu"]), sd=np.array(self.p["sd"]))

    def reset(self):
        self.stage, self.xy, self.t_stage, self.cmd = "locate", None, 0, None

    def _towards(self, goal, grip, exec_steps=4):
        """Plan from the last *commanded* position (the arm lags it), advance it by the executed rows."""
        rows = np.zeros((H, 8))
        p = self.cmd.copy()
        for k in range(H):
            d = goal - p
            n = np.linalg.norm(d)
            p = goal if n <= self.p["speed"] else p + d * self.p["speed"] / n
            rows[k] = [*p, *DOWN, grip]
        self.cmd = rows[exec_steps - 1, :3].copy()
        return rows

    def predict(self, obs):
        tip = _tip(obs)
        if self.cmd is None:
            self.cmd = tip.copy()
        if self.stage == "locate":
            c = red_centroid(obs["head_rgb"])
            if c is None:
                return self._towards(self.cmd, 1.0)
            self.xy = self.reg.predict(ray_to_plane(*c))[0]
            self.stage = "approach"
        x, y = self.xy
        goals = {
            "approach": (np.array([x, y, self.p["approach_z"]]), 1.0),
            "descend": (np.array([x, y, self.p["grasp_z"]]), 1.0),
            "close": (np.array([x, y, self.p["grasp_z"]]), 0.0),
            "lift": (np.array([x, y, self.p["lift_z"]]), 0.0),
        }
        goal, grip = goals[self.stage]
        self.t_stage += 1
        arrived = np.linalg.norm(self.cmd - goal) < 1e-6 and np.linalg.norm(tip - goal) < 0.02
        if self.stage in ("approach", "descend") and arrived:
            self.stage, self.t_stage = {"approach": "descend", "descend": "close"}[self.stage], 0
            goal, grip = goals[self.stage]
        elif self.stage == "close" and self.t_stage * 4 >= self.p["close_wait"]:
            self.stage, self.t_stage = "lift", 0
            goal, grip = goals["lift"]
        return self._towards(goal, grip)
