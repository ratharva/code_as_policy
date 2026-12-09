"""Stage machine: sequences approach / grasp / carry / place / retreat for one or more tasks.

:class:`PickPlaceMachine` is the generalised ``stack_red_on_green__p4h-sim-r1`` policy (32/32 in
clean, nudge and drop).  It keeps its own commanded tip pose (``CommandedPose``) and returns
``rows_per_call`` rows per ``predict``.  Which cube to pick and where to put it are parameters
(:class:`Task`); give a list of tasks for longer sequences (e.g. stack A on B, then C on A).

Phases: approach -> descend -> close -> lift -> transport -> place -> place_open -> retreat
(-> next task).  Recoveries: nudged cube (re-detect while hovering and only descend once the
estimate is stable), missed grasp / dropped cube (reopen, raise to see, re-approach), failed
placement (verify after retreat, re-grasp up to ``max_verify_retries`` times).
Units: metres, degrees, base frame, tip = fingertip centre.
"""
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

from .geometry import nearest_equivalent_yaw
from .grasp import grasp_verdict, slip_detected
from .motion import CommandedPose, step_toward
from .perception import as_color, detect_cube
from .place import (PlaceTarget, place_tip_z, transport_tip_z, release_xy, release_yaw)


class StageMachine:
    """Minimal phase bookkeeping: ``phase``, ``timer`` (calls since entering), ``history``."""

    def __init__(self, first):
        self.first_phase = first
        self.phase = first
        self.timer = 0
        self.history = [first]

    def enter(self, phase):
        self.phase = phase
        self.timer = 0
        self.history.append(phase)

    def tick(self):
        self.timer += 1


@dataclass
class Task:
    """One pick-and-place step: pick the cube of colour ``pick`` and put it per ``place``."""
    pick: object = "red"
    place: PlaceTarget = field(default_factory=lambda: PlaceTarget.on_cube("green"))
    pick_top_z: float = 0.045     # top-face height of the cube to pick (0.045 on the table)


@dataclass
class PickPlaceParams:
    """All numbers of :class:`PickPlaceMachine` (m, deg; speeds are m or deg per control row)."""
    hover_z: float = 0.118
    grasp_z: float = 0.014
    carry_z: float = 0.164
    place_clearance: float = 0.001
    transport_margin: float = 0.05
    transport_min_z: float = 0.11
    retreat_z: float = 0.18
    init_cmd: tuple = (0.45, 0.0, 0.36)
    search_z: float = 0.30           # rise to this height when the pick cube is not visible
    search_step: float = 0.015
    approach_speed: float = 0.03
    descend_speed: float = 0.008
    descend_xy_speed: float = 0.01
    lift_speed: float = 0.008
    transport_speed: float = 0.0125
    place_xy_speed: float = 0.005
    place_down_speed: float = 0.008
    retreat_speed: float = 0.01
    yaw_rate: float = 6.0            # deg/row while approaching / descending
    carry_yaw_rate: float = 4.0
    approach_tol: float = 0.004      # xy / z tolerance to leave approach
    yaw_tol: float = 3.0
    stable_tol: float = 0.006        # estimate change counted as 'stable'
    moved_tol: float = 0.012         # estimate change counted as 'moved'
    abort_xy: float = 0.012
    close_calls: int = 10
    miss_below: float = 0.3
    held_below: float = 0.7
    open_calls: int = 6
    verify_tol: float = 0.025
    verify_min_z: float = 0.15
    verify_calls: int = 3
    max_verify_retries: int = 3
    min_top_pick: int = 60
    min_top_target: int = 25
    max_area: int = 400
    target_merge: float = 0.02
    freeze_z: float = 0.05           # above this the pick estimate keeps updating
    rows_per_call: int = 4


class PickPlaceMachine:
    """Colour- and target-parameterised pick-and-place policy.

    Parameters
    ----------
    tasks : Task | list[Task]     executed in order; the machine resets perception between them
    params : PickPlaceParams

    Example::

        m = PickPlaceMachine(Task("red", PlaceTarget.on_cube("green")))
        m.reset(); chunk = m.predict(obs)      # (4, 8)

    ``done`` becomes True when the last task has been verified (stack seen on target, or lift
    height reached for PlaceTarget.hold).  Keep calling ``predict`` afterwards: it holds and
    keeps verifying/recovering.
    """

    def __init__(self, tasks, params=None):
        self.tasks = [tasks] if isinstance(tasks, Task) else list(tasks)
        self.p = params or PickPlaceParams()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.sm = StageMachine("approach")
        self.cmd = None
        self.t = 0
        self.g = 1.0
        self.task_idx = 0
        self.done = False
        self._reset_task()

    def _reset_task(self):
        self.pick_est = None      # (x, y, yaw_deg) of the cube to pick
        self.pick_stable = 0
        self.target_est = None    # (x, y, yaw_deg) of the support cube / fixed target
        self.vcount = 0
        self.retries = 0
        self.verified = False
        task = self.task
        if task.place.kind == "xy":
            x, y = task.place.xy
            self.target_est = np.array([x, y, np.nan])

    @property
    def task(self):
        return self.tasks[self.task_idx]

    @property
    def phase(self):
        return self.sm.phase

    @property
    def yaw(self):
        return self.cmd.yaw if self.cmd is not None else 0.0

    def _go(self, phase):
        self.sm.enter(phase)

    # ------------------------------------------------------------------ perception
    def _pick_equiv(self, d):
        y = d.yaw_deg
        return np.array([d.x, d.y, y + 90.0 * np.round((self.yaw - y) / 90.0)])

    def _perceive(self, obs):
        p, task = self.p, self.task
        if self.phase == "retreat":
            self._verify(obs)
            return
        img = obs["head_rgb"]
        if self.phase in ("approach", "descend"):
            r = detect_cube(img, task.pick, top_z=task.pick_top_z)
            if r is not None and r.reliable(p.min_top_pick, p.max_area):
                new = self._pick_equiv(r)
                if self.pick_est is not None:
                    dxy = np.linalg.norm(new[:2] - self.pick_est[:2])
                    self.pick_stable = self.pick_stable + 1 if dxy < p.stable_tol else 0
                    moved = dxy > p.moved_tol
                else:
                    self.pick_stable = 0
                    moved = False
                # while the fingers are low they occlude the cube: freeze the estimate
                if self.cmd.xyz[2] > p.freeze_z or self.pick_est is None or moved:
                    self.pick_est = new
        if task.place.kind == "cube" and self.phase not in ("place_open", "retreat"):
            g = detect_cube(img, task.place.color, top_z=task.place.support_top_z)
            if g is not None and g.reliable(p.min_top_target, p.max_area):
                gn = np.array([g.x, g.y, g.yaw_deg])
                if self.target_est is None:
                    self.target_est = gn
                elif np.linalg.norm(gn[:2] - self.target_est[:2]) < p.target_merge:
                    self.target_est = 0.5 * self.target_est + 0.5 * gn
                elif self.phase == "approach":
                    self.target_est = gn

    def _verify(self, obs):
        """After the retreat: is the cube where it should be?  Retry the pick if not."""
        p, task = self.p, self.task
        if task.place.kind == "hold" or self.cmd.xyz[2] < p.verify_min_z:
            return
        self.vcount += 1
        if self.vcount < p.verify_calls or self.target_est is None:
            return
        top = task.place.support_top_z + 0.045
        r = detect_cube(obs["head_rgb"], task.pick, top_z=top)
        if r is None or not r.reliable(p.min_top_pick, p.max_area):
            return
        d = np.hypot(r.x - self.target_est[0], r.y - self.target_est[1])
        if d <= p.verify_tol:
            self.verified = True
            self._task_complete()
        elif self.retries < p.max_verify_retries:
            self.retries += 1
            r2 = detect_cube(obs["head_rgb"], task.pick, top_z=task.pick_top_z)
            if r2 is None:
                return
            self.pick_est = self._pick_equiv(r2)
            self.pick_stable = 0
            self._go("approach")
            self.g = 1.0

    def _task_complete(self):
        if self.task_idx + 1 < len(self.tasks):
            self.task_idx += 1
            self._reset_task()
            self._go("approach")
            self.g = 1.0
        else:
            self.done = True

    # ------------------------------------------------------------------ control
    def _dropped(self):
        self._go("approach")
        self.g = 1.0
        self.pick_est = None
        self.pick_stable = 0

    def _target_pose(self):
        """(tip xy for release, release yaw) for the current task."""
        task = self.task
        te = self.target_est
        yaw = None if te is None or np.isnan(te[2]) else te[2]
        xy = release_xy(task.place, te[:2])
        return xy, release_yaw(task.place, yaw, self.yaw)

    def _advance(self, obs):
        p, c, task = self.p, self.cmd, self.task
        pl = task.place
        ph = self.phase
        grip = float(obs["gripper"])
        place_z = place_tip_z(pl, p.grasp_z, p.place_clearance)
        carry_z = pl.lift_z if pl.kind == "hold" else p.carry_z
        if ph == "approach":
            self.g = 1.0
            if self.pick_est is None:
                c.xyz[2] = min(p.search_z, c.xyz[2] + p.search_step)
                return
            tgt = np.array([self.pick_est[0], self.pick_est[1], p.hover_z])
            c.advance(tgt, self.pick_est[2], p.approach_speed, p.yaw_rate)
            if (np.linalg.norm(c.xyz[:2] - tgt[:2]) < p.approach_tol
                    and abs(c.xyz[2] - p.hover_z) < p.approach_tol
                    and self.pick_stable >= 1 and abs(self.pick_est[2] - c.yaw) < p.yaw_tol):
                self._go("descend")
        elif ph == "descend":
            self.g = 1.0
            txy = self.pick_est[:2]
            c.yaw = c.yaw + float(np.clip(self.pick_est[2] - c.yaw, -p.yaw_rate, p.yaw_rate))
            c.xyz[:2] = step_toward(c.xyz[:2], txy, p.descend_xy_speed)
            if c.xyz[2] > 0.05 and np.linalg.norm(c.xyz[:2] - txy) > p.abort_xy:
                self._go("approach")
                return
            c.xyz[2] = max(p.grasp_z, c.xyz[2] - p.descend_speed)
            if c.xyz[2] <= p.grasp_z + 1e-6:
                self._go("close")
        elif ph == "close":
            self.g = 0.0
            self.sm.tick()
            if self.sm.timer >= p.close_calls:
                v = grasp_verdict(grip, p.miss_below, p.held_below)
                if v == "miss":
                    self._go("approach")  # missed: re-approach
                    self.pick_stable = 0
                elif v == "held":
                    self._go("lift")
        elif ph == "lift":
            self.g = 0.0
            if slip_detected(grip, p.miss_below):
                self._dropped()
                return
            c.xyz[2] = min(carry_z, c.xyz[2] + p.lift_speed)
            if c.xyz[2] >= carry_z - 1e-6:
                if pl.kind == "hold":
                    self._go("hold")
                    self.done = self.task_idx + 1 >= len(self.tasks)
                    if not self.done:
                        self._task_complete()
                else:
                    self._go("transport")
        elif ph == "hold":
            self.g = 0.0
            if slip_detected(grip, p.miss_below):
                self.done = False
                self._dropped()
        elif ph == "transport":
            self.g = 0.0
            if slip_detected(grip, p.miss_below):
                self._dropped()
                return
            if self.target_est is None:
                return
            xy, pyaw = self._target_pose()
            c.yaw = c.yaw + float(np.clip(pyaw - c.yaw, -p.carry_yaw_rate, p.carry_yaw_rate))
            tz = transport_tip_z(place_z, p.transport_margin, p.transport_min_z)
            c.xyz = step_toward(c.xyz, np.array([xy[0], xy[1], tz]), p.transport_speed)
            if np.linalg.norm(c.xyz[:2] - xy) < p.approach_tol and abs(c.yaw - pyaw) < 1.0:
                self._go("place")
        elif ph == "place":
            self.g = 0.0
            if slip_detected(grip, p.miss_below):
                self._dropped()
                return
            xy, _ = self._target_pose()
            c.xyz[:2] = step_toward(c.xyz[:2], xy, p.place_xy_speed)
            c.xyz[2] = max(place_z, c.xyz[2] - p.place_down_speed)
            if c.xyz[2] <= place_z + 1e-6:
                self._go("place_open")
        elif ph == "place_open":
            self.g = 1.0
            self.sm.tick()
            if self.sm.timer >= p.open_calls:
                self._go("retreat")
                self.vcount = 0
        elif ph == "retreat":
            self.g = 1.0
            c.xyz[2] = min(p.retreat_z, c.xyz[2] + p.retreat_speed)
            if pl.kind == "hold":
                pass

    # ------------------------------------------------------------------ API
    def predict(self, obs):
        """obs -> (rows_per_call, 8) action chunk (tip target, quaternion, gripper)."""
        if self.cmd is None:
            self.cmd = CommandedPose(self.p.init_cmd, 0.0)
        self._perceive(obs)
        rows = []
        for _ in range(self.p.rows_per_call):
            self._advance(obs)
            rows.append(self.cmd.row(self.g))
        self.t += self.p.rows_per_call
        return np.array(rows)
