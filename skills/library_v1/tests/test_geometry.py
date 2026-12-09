import numpy as np
from skilllib import (pixel_to_world, world_to_pixel, quat_yaw, yaw_from_quat, quat_to_R,
                      tip_from_hand, hand_from_tip, wrap90, nearest_equivalent_yaw)


def test_pixel_world_roundtrip():
    P = np.array([[0.5, -0.1, 0.045], [0.45, 0.12, 0.0], [0.6, 0.0, 0.09]])
    uv = world_to_pixel(P)
    back = np.array([pixel_to_world(uv[i], P[i, 2], pixel_center=0.0) for i in range(3)])
    assert np.allclose(back, P, atol=1e-6)


def test_table_point_projects_inside_image():
    uv = world_to_pixel(np.array([0.5, 0.0, 0.0]))
    assert 0 < uv[0] < 320 and 0 < uv[1] < 240


def test_quat_yaw_roundtrip_and_points_down():
    for yaw in (-80, -30, 0, 12.5, 45, 100):
        q = quat_yaw(yaw)
        assert np.isclose(np.linalg.norm(q), 1.0)
        assert np.isclose(yaw_from_quat(q), yaw, atol=1e-6)
        assert np.allclose(quat_to_R(q)[:, 2], [0, 0, -1], atol=1e-9)


def test_tip_hand_roundtrip():
    q = quat_yaw(30)
    hand = np.array([0.5, 0.1, 0.3])
    tip = tip_from_hand(hand, q)
    assert np.isclose(tip[2], 0.3 - 0.107)          # gripper points down
    assert np.allclose(hand_from_tip(tip, q), hand)


def test_wrap90():
    assert np.isclose(wrap90(50), -40)
    assert np.isclose(wrap90(-45), -45)
    assert np.isclose(wrap90(45), -45)
    assert np.isclose(wrap90(135), -45)


def test_nearest_equivalent_yaw():
    assert np.isclose(nearest_equivalent_yaw(40, -40), -50)
    assert np.isclose(nearest_equivalent_yaw(-40, 50), 50)
    assert np.isclose(nearest_equivalent_yaw(10, 0), 10)
    # limit
    assert np.isclose(nearest_equivalent_yaw(40, 85, limit=50), 40)
    assert np.isclose(nearest_equivalent_yaw(44, 0, limit=10), 44)   # nothing within limit
