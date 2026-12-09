"""Synthetic scene rendering + a tiny kinematic simulator for unit tests (no physics engine).

``render_head(cubes)`` draws flat-shaded cubes into a head-camera image with the library camera
model; ``MiniSim`` moves a fingertip to commanded targets, grips/carries/drops cubes and
produces observations in the harness format.  Intended for tests and quick policy sanity checks,
not for tuning (no occlusion by the arm, no contact physics).
"""
from dataclasses import dataclass
import numpy as np
import cv2

from .geometry import world_to_pixel, quat_yaw, quat_to_R, CUBE_SIZE, TIP_OFFSET, hand_from_tip

TABLE_RGB = (172, 152, 137)
# (top, side shades) per colour name; top matches ColorSpec.top_rgb
SHADES = {
    "red": ((212, 78, 80), [(160, 55, 58), (128, 42, 45), (150, 50, 52), (120, 38, 40)]),
    "green": ((78, 200, 97), [(56, 150, 70), (45, 120, 58), (52, 140, 66), (40, 110, 52)]),
    "blue": ((70, 90, 210), [(50, 65, 160), (40, 52, 128), (46, 60, 150), (36, 48, 118)]),
}


@dataclass
class SimCube:
    color: str
    x: float
    y: float
    yaw_deg: float = 0.0
    z0: float = 0.0    # height of the bottom face


def _fill(img, uv, color):
    pts = np.round(np.asarray(uv) * 16).astype(np.int32)
    cv2.fillConvexPoly(img, pts, color, lineType=cv2.LINE_8, shift=4)


def render_head(cubes, shape=(240, 320), table=TABLE_RGB):
    """Render cubes (list of SimCube) to a uint8 RGB head image."""
    img = np.zeros(shape + (3,), np.uint8)
    img[:] = table
    s = CUBE_SIZE / 2
    base = np.array([[-s, -s], [s, -s], [s, s], [-s, s]])
    for cb in sorted(cubes, key=lambda c: -c.x):   # far (small x is far from camera at x=1.25)
        top_rgb, sides = SHADES[cb.color]
        a = np.radians(cb.yaw_deg)
        Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        corners = base @ Rm.T + [cb.x, cb.y]
        cam = np.array([1.25, 0.0])
        for i in range(4):
            p0, p1 = corners[i], corners[(i + 1) % 4]
            mid = 0.5 * (p0 + p1)
            n = mid - np.array([cb.x, cb.y])
            if np.dot(n, cam - mid) <= 0:
                continue
            quad = np.array([[*p0, cb.z0], [*p1, cb.z0], [*p1, cb.z0 + CUBE_SIZE], [*p0, cb.z0 + CUBE_SIZE]])
            _fill(img, world_to_pixel(quad), sides[i])
        top = np.c_[corners, np.full(4, cb.z0 + CUBE_SIZE)]
        _fill(img, world_to_pixel(top), top_rgb)
    return img


class MiniSim:
    """Kinematic stand-in for the simulator.

    The fingertip jumps to each commanded row (max ``max_step`` m per row).  A close command with
    the tip within 1.2 cm (xy) and 3 cm (z) of a cube grabs it (opening settles at 0.5); closing on
    nothing gives opening 0.  Opening the gripper drops the cube onto a cube below it or the table.

    Hooks: ``nudge_at_call=(n, dx, dy)`` moves the first cube; ``drop_at_call=n`` forces the held
    cube out once while lifting.
    """

    def __init__(self, cubes, tip0=(0.45, 0.0, 0.36), max_step=0.05, nudge=None, drop_at_call=None,
                 grasp_z=0.014):
        self.cubes = list(cubes)
        self.tip = np.array(tip0, float)
        self.quat = quat_yaw(0.0)
        self.opening = 1.0
        self.held = None
        self.max_step = max_step
        self.nudge = nudge
        self.drop_at_call = drop_at_call
        self.calls = 0
        self.grasp_z = grasp_z
        self.dropped_once = False

    def cube(self, color):
        return next(c for c in self.cubes if c.color == color)

    def obs(self):
        hand = hand_from_tip(self.tip, self.quat)
        return {"head_rgb": render_head(self.cubes), "wrist_rgb": np.zeros((240, 320, 3), np.uint8),
                "hand_pos": hand, "hand_quat": self.quat.copy(), "gripper": float(self.opening),
                "joint_pos": np.zeros(9)}

    def _support_z(self, cb):
        z = 0.0
        for o in self.cubes:
            if o is not cb and np.hypot(o.x - cb.x, o.y - cb.y) < 0.03 and o.z0 + CUBE_SIZE > z and o.z0 < cb.z0 + 0.01:
                z = max(z, o.z0 + CUBE_SIZE)
        return z

    def step(self, chunk):
        self.calls += 1
        if self.nudge and self.calls == self.nudge[0]:
            c = self.cubes[0]
            c.x += self.nudge[1]
            c.y += self.nudge[2]
        for row in chunk:
            tgt = row[:3]
            d = tgt - self.tip
            n = np.linalg.norm(d)
            self.tip = tgt.copy() if n <= self.max_step else self.tip + d / n * self.max_step
            self.quat = row[3:7].copy()
            yaw = np.degrees(np.arctan2(quat_to_R(self.quat)[1, 0], quat_to_R(self.quat)[0, 0]))
            g = row[7]
            if g > 0.5:
                self.opening = min(1.0, self.opening + 0.3)
                if self.held is not None:
                    self.held.z0 = self._support_z(self.held)
                    self.held = None
            else:
                if self.held is None and self.opening > 0.5 - 1e-9 and self.opening >= 0.99:
                    for cb in self.cubes:
                        if (np.hypot(cb.x - self.tip[0], cb.y - self.tip[1]) < 0.012
                                and self.tip[2] < self.grasp_z + 0.016):
                            self.held = cb
                            break
                self.opening = max(0.5 if self.held is not None else 0.0, self.opening - 0.3)
            if self.held is not None:
                self.held.x, self.held.y = self.tip[0], self.tip[1]
                self.held.z0 = self.tip[2] - self.grasp_z
                self.held.yaw_deg = yaw
        if (self.drop_at_call is not None and not self.dropped_once and self.calls >= self.drop_at_call
                and self.held is not None and self.tip[2] > 0.06):
            self.held.z0 = self._support_z(self.held)
            self.held.x += 0.01
            self.held = None
            self.opening = 0.0
            self.dropped_once = True
