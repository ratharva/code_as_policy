"""Geometry helpers: camera model, pose conversions, yaw arithmetic.

Frames and units
----------------
* World frame = robot base frame, metres, z up, table surface at z = 0.
* Quaternions are ``[w, x, y, z]``.
* "Tip" = fingertip centre = hand origin + 0.107 m along the hand z axis.  Action rows
  command the tip, observations report the hand frame (``hand_pos``/``hand_quat``).
* Yaw is the heading of the gripper about the world z axis, in DEGREES, for a gripper pointing
  straight down (quaternion ``[0, cos(yaw/2), sin(yaw/2), 0]``).  A cube is 90-degree symmetric,
  so cube yaws are only defined modulo 90.
* Head camera: pinhole, ``K``/``T_WORLD_CAM`` below (camera looks along +z of its own frame).
"""
import numpy as np

K = np.array([[274.875, 0.0, 160.0], [0.0, 274.875, 120.0], [0.0, 0.0, 1.0]])
T_WORLD_CAM = np.array([[0.0001, 0.6427, -0.7661, 1.25],
                        [1.0, 0.0001, 0.0001, 0.0],
                        [0.0001, -0.7661, -0.6427, 0.7],
                        [0.0, 0.0, 0.0, 1.0]])
TIP_OFFSET = 0.107      # m, hand frame origin -> fingertip centre along hand z
CUBE_SIZE = 0.045       # m, cube edge
CUBE_TOP_Z = CUBE_SIZE  # m, height of the top face of a cube lying on the table
CUBE_MID_Z = CUBE_SIZE / 2

_KI = np.linalg.inv(K)
_RAYM = T_WORLD_CAM[:3, :3] @ _KI
_TINV = np.linalg.inv(T_WORLD_CAM)


def pixel_to_world(uv, z, pixel_center=0.5):
    """Back-project pixels onto the horizontal plane ``z = z`` (metres).

    uv: (N, 2) array of (u, v) pixel coordinates (u = column, v = row), or a single (2,).
    pixel_center: added to integer pixel indices (0.5 = use pixel centres).
    Returns (N, 3) world points (or (3,) for a single pixel).
    """
    uv = np.asarray(uv, float)
    single = uv.ndim == 1
    uv = np.atleast_2d(uv) + pixel_center
    rays = (_RAYM @ np.c_[uv, np.ones(len(uv))].T).T
    o = T_WORLD_CAM[:3, 3]
    s = (z - o[2]) / rays[:, 2]
    out = o + s[:, None] * rays
    return out[0] if single else out


def world_to_pixel(P):
    """Project world points (N, 3) (or (3,)) to head-camera pixels (u, v) -> (N, 2) (or (2,))."""
    P = np.asarray(P, float)
    single = P.ndim == 1
    P = np.atleast_2d(P)
    pc = _TINV[:3, :3] @ P.T + _TINV[:3, 3:4]
    uv = K @ pc
    out = (uv[:2] / uv[2]).T
    return out[0] if single else out


def quat_to_R(q):
    """3x3 rotation matrix from quaternion [w, x, y, z]."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_yaw(yaw_deg):
    """Quaternion [w, x, y, z] of a downward-pointing gripper with heading ``yaw_deg`` (degrees)."""
    a = np.radians(yaw_deg) / 2.0
    return np.array([0.0, np.cos(a), np.sin(a), 0.0])


def yaw_from_quat(q):
    """Heading (degrees) of a downward-pointing gripper from quaternion [w, x, y, z]."""
    R = quat_to_R(np.asarray(q, float))
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def tip_from_hand(hand_pos, hand_quat, tip_offset=TIP_OFFSET):
    """Fingertip centre (3,) in the base frame from hand pose (obs['hand_pos'], obs['hand_quat'])."""
    R = quat_to_R(np.asarray(hand_quat, float))
    return np.asarray(hand_pos, float) + R[:, 2] * tip_offset


def hand_from_tip(tip, hand_quat, tip_offset=TIP_OFFSET):
    """Inverse of :func:`tip_from_hand`."""
    R = quat_to_R(np.asarray(hand_quat, float))
    return np.asarray(tip, float) - R[:, 2] * tip_offset


def wrap90(deg):
    """Wrap an angle (degrees) to [-45, 45): the canonical yaw of a 90-degree symmetric cube."""
    return (np.asarray(deg, float) + 45.0) % 90.0 - 45.0


def nearest_equivalent_yaw(yaw_deg, ref_deg, period=90.0, limit=None):
    """Yaw equivalent to ``yaw_deg`` (mod ``period``) that is closest to ``ref_deg``.

    limit: if given, candidates must satisfy |yaw| <= limit (deg); if none do, ``yaw_deg`` is
    returned unchanged.  Use ref = current gripper yaw to avoid unnecessary wrist rotation.
    """
    k0 = np.round((ref_deg - yaw_deg) / period)
    cands = [yaw_deg + period * k for k in range(int(k0) - 2, int(k0) + 3)]
    if limit is not None:
        cands = [c for c in cands if abs(c) <= limit]
        if not cands:
            return float(yaw_deg)
    return float(min(cands, key=lambda c: abs(c - ref_deg)))
