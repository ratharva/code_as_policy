"""Placing: where to put a carried cube and how to check it landed.

Targets
-------
* ``PlaceTarget.on_cube('green')``   - stack on another cube (xy from head-camera detection).
* ``PlaceTarget.on_table(x, y)``     - put it down on the table at a fixed xy (m).
* ``PlaceTarget.hold(lift_z)``       - no placing: lift to ``lift_z`` and hold (lift task).

Heights are FINGERTIP-CENTRE heights in the base frame (m).  The fingertips grip the cube
``grasp_z`` (= 0.014 m) above its bottom face, so the release height on a support whose top face
is at ``support_top_z`` is ``support_top_z + grasp_z + clearance`` (0.060 for a 4.5 cm cube on a
4.5 cm cube).
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np

from .geometry import CUBE_TOP_Z, nearest_equivalent_yaw
from .perception import detect_cube


@dataclass
class PlaceTarget:
    """Where a carried cube goes.

    kind: 'cube' | 'xy' | 'hold'
    color: colour of the support cube (kind 'cube').
    xy: (x, y) table position in m (kind 'xy').
    support_top_z: height (m) of the surface the cube is put on (0.045 on a cube, 0 table).
    dx, dy: constant release offset added to the target xy (m); stacking uses dx=0.0045 which
        compensates the detector's top-face bias.
    yaw_deg: release yaw (deg) for kind 'xy'; None keeps the grasp yaw.  For kind 'cube' the
        release yaw is the support cube's yaw (equivalent mod 90 nearest the grasp yaw).
    lift_z: carry/hold height (m) for kind 'hold'.
    """
    kind: str = "cube"
    color: Optional[object] = None
    xy: Optional[tuple] = None
    support_top_z: float = CUBE_TOP_Z
    dx: float = 0.0
    dy: float = 0.0
    yaw_deg: Optional[float] = None
    lift_z: float = 0.30

    @classmethod
    def on_cube(cls, color, dx=0.0045, dy=0.0, support_top_z=CUBE_TOP_Z):
        return cls("cube", color=color, support_top_z=support_top_z, dx=dx, dy=dy)

    @classmethod
    def on_table(cls, x, y, yaw_deg=None, dx=0.0, dy=0.0):
        return cls("xy", xy=(float(x), float(y)), support_top_z=0.0, dx=dx, dy=dy, yaw_deg=yaw_deg)

    @classmethod
    def hold(cls, lift_z=0.30):
        return cls("hold", support_top_z=0.0, lift_z=lift_z)


def place_tip_z(target, grasp_z=0.014, clearance=0.001):
    """Tip height (m) at which to release over ``target``."""
    return target.support_top_z + grasp_z + clearance


def transport_tip_z(place_z, margin=0.05, min_z=0.11):
    """Tip height (m) for carrying toward the target: ``max(place_z + margin, min_z)`` so the carried
    cube clears cubes lying on the table (top at 0.045)."""
    return max(place_z + margin, min_z)


def release_xy(target, support_xy=None):
    """Tip xy (m, (2,)) for release: the target xy plus (dx, dy).  ``support_xy`` is the detected
    support-cube xy for kind 'cube'; kind 'xy' uses ``target.xy``."""
    base = target.xy if target.kind == "xy" else support_xy
    return np.array([base[0] + target.dx, base[1] + target.dy], float)


def release_yaw(target, support_yaw_deg, current_yaw_deg):
    """Yaw (deg) to release at: support-cube yaw for kind 'cube' (nearest equivalent to the current
    yaw), ``target.yaw_deg`` for kind 'xy' if given, else the current yaw."""
    if target.kind == "cube" and support_yaw_deg is not None:
        return nearest_equivalent_yaw(support_yaw_deg, current_yaw_deg, 90.0)
    if target.kind == "xy" and target.yaw_deg is not None:
        return nearest_equivalent_yaw(target.yaw_deg, current_yaw_deg, 90.0)
    return current_yaw_deg


def verify_placed(img, pick_color, target_xy, support_top_z=CUBE_TOP_Z, tol=0.025,
                  min_top_area=60, max_area=400):
    """Check from the head image that the placed cube sits over ``target_xy``.

    The placed cube's top face is at ``support_top_z + 0.045``; it is back-projected on that
    plane.  Returns True (within ``tol`` m), False (clearly elsewhere) or None (cube not reliably
    visible, e.g. still occluded by the arm - decide later).  Call it after the gripper retreated.
    """
    r = detect_cube(img, pick_color, top_z=support_top_z + CUBE_TOP_Z)
    if r is None or not r.reliable(min_top_area, max_area):
        return None
    return bool(np.hypot(r.x - target_xy[0], r.y - target_xy[1]) <= tol)
