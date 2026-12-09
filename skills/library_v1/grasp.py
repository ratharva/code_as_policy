"""Grasping: approach -> descend -> close -> verify -> lift, with re-detection and retry.

Port of the reactive grasper of ``lift_red__p4h-sim-r2`` (32/32 clean / nudge / drop), made
colour- and parameter-agnostic.  It works from the MEASURED tip pose each call (no internal
state besides phase and the last cube estimate), so it is robust to the arm lagging.

Units: metres, degrees, base frame, tip = fingertip centre (see geometry.py).
"""
from dataclasses import dataclass, field
from typing import Callable, Optional
import numpy as np

from .geometry import tip_from_hand, quat_to_R, quat_yaw, nearest_equivalent_yaw
from .motion import rows_toward, hold_chunk, H_DEFAULT
from .perception import as_color, detect_cube, detect_cube_exact, CubeDetection


# ----------------------------------------------------------------------------- verification
def grasp_verdict(opening, miss_below=0.25, held_below=1.01):
    """Classify the gripper opening (obs['gripper'], 0..1) AFTER the close command settled.

    'miss'    : opening < miss_below  (fingers closed on nothing)
    'held'    : miss_below <= opening < held_below (a cube blocks the fingers)
    'closing' : opening >= held_below (not closed yet; wait)
    """
    if opening < miss_below:
        return "miss"
    if opening < held_below:
        return "held"
    return "closing"


def slip_detected(opening, hold_below=0.25):
    """True if, while carrying a cube, the opening dropped below ``hold_below`` (cube slipped out)."""
    return opening < hold_below


def default_detector(color, **kw):
    """Detector callable ``img -> CubeDetection|None`` for ``color``: exact flat-shade detector
    when the colour has a ``top_rgb``, else the HSV top-face detector."""
    c = as_color(color)
    if c.top_rgb is not None:
        return lambda img: detect_cube_exact(img, c, **kw)
    return lambda img: detect_cube(img, c, **kw)


@dataclass
class GraspParams:
    """Tunable numbers of :class:`GraspController` (m, deg, m/row)."""
    hover_z: float = 0.13        # tip height while aligning above the cube
    grasp_z: float = 0.014       # tip height at which the fingers close
    lift_z: float = 0.30         # tip height to lift to
    safe_z: float = 0.20         # travel height when far from the cube
    approach_speed: float = 0.025
    descend_speed: float = 0.011
    lift_speed: float = 0.012
    retreat_speed: float = 0.02
    xy_tol: float = 0.012        # xy error to start descending / to close
    abort_xy: float = 0.025      # xy error while descending that sends it back to hover
    yaw_tol: float = 6.0         # deg, yaw error allowed to start descending
    yaw_hold_tol: float = 10.0   # deg, above this do not descend below 5 cm
    yaw_limit: float = 50.0      # |yaw| limit for the chosen grasp yaw (deg)
    close_calls: int = 3         # calls to hold the close command before verifying
    miss_below: float = 0.25     # opening below this after closing = missed grasp / slip
    freeze_z: float = 0.04       # below this tip height the (occluded) cube estimate is frozen
    track_z: float = 0.06        # below this height only small estimate changes are accepted
    track_jump: float = 0.03     # m, largest accepted estimate change when tracking low
    min_top_area: int = 40       # min detection top_area to accept
    max_retries: Optional[int] = None   # None = retry forever
    search_xy: tuple = (0.47, -0.08)    # where to go if the cube has never been seen
    search_z: float = 0.15
    xy_offset: tuple = (0.0, 0.0)       # fitted detector -> grasp-point offset (m)


class GraspController:
    """Reactive pick controller for one cube colour.

    Parameters
    ----------
    color : 'red' | 'green' | ColorSpec          cube to pick
    params : GraspParams
    detector : callable img -> CubeDetection|None (default: :func:`default_detector`)

    Use::

        ctl = GraspController("red", GraspParams(xy_offset=fitted))
        chunk = ctl.predict(obs)   # (8, 8) action rows

    Attributes: ``phase`` in {'approach','descend','close','lift'}, ``cube`` (x, y, yaw_deg) or
    None, ``retries``, and ``lifted`` (True once the tip reached ``lift_z`` - 5 mm holding a cube).
    Recovery: while the tip is above ``freeze_z`` the cube is re-detected every call (handles a
    nudged cube); closing on nothing or losing the cube while lifting re-opens, rises and
    re-detects (handles a dropped cube).
    """

    def __init__(self, color, params=None, detector: Optional[Callable] = None, horizon=H_DEFAULT):
        self.color = as_color(color)
        self.p = params or GraspParams()
        self.detect = detector or default_detector(self.color)
        self.H = horizon
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.cube = None
        self.phase = "approach"
        self.close_calls = 0
        self.lift_calls = 0
        self.retries = 0
        self.lifted = False
        self.max_tip_z = 0.0

    @property
    def holding(self):
        """True while in the lift phase (a verified grasp)."""
        return self.phase == "lift"

    def _update_cube(self, img, tip):
        p = self.p
        r = self.detect(img)
        if r is None or r.top_area < p.min_top_area:
            return
        x, y, yaw = r.x + p.xy_offset[0], r.y + p.xy_offset[1], r.yaw_deg
        if self.cube is not None and tip[2] < p.track_z:
            yaw = self.cube[2]
            if tip[2] < p.freeze_z:
                return
            if np.hypot(x - self.cube[0], y - self.cube[1]) > p.track_jump:
                return
        self.cube = (x, y, yaw)

    def _retry(self):
        self.retries += 1

    def _give_up(self):
        return self.p.max_retries is not None and self.retries > self.p.max_retries

    # ------------------------------------------------------------------ main
    def predict(self, obs):
        p = self.p
        hp = np.asarray(obs["hand_pos"], float)
        hq = np.asarray(obs["hand_quat"], float)
        R = quat_to_R(hq)
        tip = tip_from_hand(hp, hq)
        grip = float(obs["gripper"])

        if self.phase in ("approach", "descend"):
            self._update_cube(obs["head_rgb"], tip)

        if self.cube is None:
            q = np.array([0, 1, 0.025, 0.0])
            q /= np.linalg.norm(q)
            return rows_toward(tip, [p.search_xy[0], p.search_xy[1], p.search_z], q, 1.0,
                               p.approach_speed, self.H)

        cx, cy, yaw = self.cube
        hyaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        yaw = nearest_equivalent_yaw(yaw, hyaw, 90.0, p.yaw_limit)
        yerr = abs(hyaw - yaw)
        quat = quat_yaw(yaw)
        cube_xy = np.array([cx, cy])
        err = np.linalg.norm(tip[:2] - cube_xy)
        hover = np.array([cx, cy, p.hover_z])

        if self.phase == "approach":
            if err < p.xy_tol and tip[2] < p.hover_z + 0.03 and yerr < p.yaw_tol:
                self.phase = "descend"
            else:
                goal = hover.copy()
                if tip[2] > p.safe_z and err > 0.05:
                    goal[2] = p.safe_z
                return rows_toward(tip, goal, quat, 1.0, p.approach_speed, self.H)

        if self.phase == "descend":
            if err > p.abort_xy and tip[2] > 0.05:
                self.phase = "approach"
                return rows_toward(tip, hover, quat, 1.0, p.approach_speed, self.H)
            goal = np.array([cx, cy, p.grasp_z])
            if yerr > p.yaw_hold_tol and tip[2] > 0.05:
                goal[2] = tip[2]
            if tip[2] < p.grasp_z + 0.008 and err < p.xy_tol:
                self.phase = "close"
                self.close_calls = 0
            else:
                return rows_toward(tip, goal, quat, 1.0, p.descend_speed, self.H)

        if self.phase == "close":
            self.close_calls += 1
            if self.close_calls >= p.close_calls:
                if grasp_verdict(grip, p.miss_below) == "miss":
                    self._retry()
                    self.phase = "approach"
                    return rows_toward(tip, hover, quat, 1.0, p.approach_speed, self.H)
                self.phase = "lift"
                self.lift_calls = 0
            else:
                return hold_chunk([cx, cy, p.grasp_z], quat, 0.0, self.H)

        if self.phase == "lift":
            self.lift_calls += 1
            self.max_tip_z = max(self.max_tip_z, tip[2])
            if slip_detected(grip, p.miss_below) and self.lift_calls > 1:
                self._retry()
                self.phase = "approach"
                self.cube = None
                return rows_toward(tip, [tip[0], tip[1], max(tip[2], p.safe_z)], quat, 1.0,
                                   p.retreat_speed, self.H)
            goal = np.array([tip[0], tip[1], p.lift_z])
            if tip[2] < 0.05:
                goal[:2] = cube_xy
            self.lifted = tip[2] >= p.lift_z - 0.005
            return rows_toward(tip, goal, quat, 0.0, p.lift_speed, self.H)

        return rows_toward(tip, hover, quat, 1.0, p.approach_speed, self.H)
