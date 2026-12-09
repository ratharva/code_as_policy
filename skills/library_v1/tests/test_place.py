import numpy as np
from skilllib import (PlaceTarget, place_tip_z, transport_tip_z, release_xy, release_yaw,
                      verify_placed)
from skilllib.synth import SimCube, render_head


def test_heights():
    assert np.isclose(place_tip_z(PlaceTarget.on_cube("green")), 0.060)
    assert np.isclose(place_tip_z(PlaceTarget.on_table(0.5, 0.0)), 0.015)
    assert np.isclose(place_tip_z(PlaceTarget.on_cube("red", support_top_z=0.09)), 0.105)
    assert np.isclose(transport_tip_z(0.06), 0.11)
    assert np.isclose(transport_tip_z(0.105), 0.155)


def test_release_xy_and_yaw():
    t = PlaceTarget.on_cube("green", dx=0.0045)
    assert np.allclose(release_xy(t, [0.5, 0.1]), [0.5045, 0.1])
    assert np.isclose(release_yaw(t, 80.0, 0.0), -10.0)
    t2 = PlaceTarget.on_table(0.4, -0.1, yaw_deg=30)
    assert np.allclose(release_xy(t2), [0.4, -0.1])
    assert np.isclose(release_yaw(t2, None, 100.0), 120.0)
    assert np.isclose(release_yaw(PlaceTarget.on_table(0.4, 0), None, 17.0), 17.0)
    assert PlaceTarget.hold(0.25).kind == "hold"


def test_verify_placed():
    img = render_head([SimCube("green", 0.5, 0.1, 0), SimCube("red", 0.5, 0.1, 0, z0=0.045)])
    assert verify_placed(img, "red", (0.5, 0.1)) is True
    assert verify_placed(img, "red", (0.5, 0.2)) is False
    img2 = render_head([SimCube("green", 0.5, 0.1, 0)])
    assert verify_placed(img2, "red", (0.5, 0.1)) is None
