import numpy as np
from skilllib import (make_row, hold_chunk, step_toward, rows_toward, step_yaw, CommandedPose,
                      reached, quat_yaw)


def test_make_row_and_hold():
    r = make_row([0.4, 0.1, 0.2], quat_yaw(0), 1)
    assert r.shape == (8,) and r[7] == 1.0
    assert hold_chunk([0, 0, 0.1], quat_yaw(0), 0, 5).shape == (5, 8)


def test_step_toward_limits():
    out = step_toward([0, 0, 0], [0.1, 0, 0], 0.03)
    assert np.allclose(out, [0.03, 0, 0])
    assert np.allclose(step_toward([0, 0, 0], [0.01, 0, 0], 0.03), [0.01, 0, 0])


def test_rows_toward_monotone_and_rate():
    rows = rows_toward([0.3, 0, 0.3], [0.5, 0, 0.1], quat_yaw(10), 1.0, 0.02, 8)
    assert rows.shape == (8, 8)
    steps = np.linalg.norm(np.diff(np.vstack([[0.3, 0, 0.3], rows[:, :3]]), axis=0), axis=1)
    assert np.all(steps <= 0.02 + 1e-9)
    assert np.allclose(rows[:, 3:7], quat_yaw(10))


def test_step_yaw():
    assert step_yaw(0, 20, 6) == 6 and step_yaw(0, -20, 6) == -6 and step_yaw(0, 2, 6) == 2


def test_commanded_pose_chunk_converges():
    c = CommandedPose([0.4, 0, 0.3], 0)
    for _ in range(10):
        rows = c.chunk(4, 1.0, [0.5, 0.1, 0.1], 30, speed=0.03, yaw_rate=6)
    assert np.allclose(c.xyz, [0.5, 0.1, 0.1]) and np.isclose(c.yaw, 30)
    assert np.allclose(rows[-1, :3], c.xyz)


def test_reached():
    assert reached([0.5, 0, 0.1], [0.502, 0, 0.101])
    assert not reached([0.5, 0, 0.1], [0.51, 0, 0.1])
