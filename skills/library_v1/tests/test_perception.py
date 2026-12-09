import numpy as np
import pytest
from skilllib import (detect_cube, detect_cubes, detect_cube_exact, make_color, RED, GREEN,
                      cube_visibility, expected_pixel_area, wrist_blob, wrist_centering_error,
                      refine_xy_with_wrist, as_color, color_mask, silhouette_fit, wrap90)
from skilllib.synth import SimCube, render_head

BLUE = make_color("blue", [(100, 130)], 100, 50, top_rgb=(70, 90, 210))


def yaw_err(a, b):
    return abs(float(wrap90(a - b)))


@pytest.mark.parametrize("color,x,y,yaw", [("red", 0.50, -0.08, 20), ("green", 0.55, 0.12, -10),
                                           ("red", 0.44, 0.0, 0), ("green", 0.58, -0.15, 40),
                                           ("blue", 0.48, 0.05, 33)])
def test_detect_cube_pose(color, x, y, yaw):
    col = BLUE if color == "blue" else color
    img = render_head([SimCube(color, x, y, yaw)])
    d = detect_cube(img, col)
    assert d is not None and d.method in ("top", "silhouette")
    assert np.hypot(d.x - x, d.y - y) < 0.008
    assert yaw_err(d.yaw_deg, yaw) < 5
    assert -45 <= d.yaw_deg < 45


@pytest.mark.parametrize("color,x,y,yaw", [("red", 0.50, -0.08, 20), ("green", 0.55, 0.12, -10)])
def test_detect_cube_exact(color, x, y, yaw):
    img = render_head([SimCube("red", 0.5, -0.08, 20), SimCube("green", 0.55, 0.12, -10)])
    d = detect_cube_exact(img, color)
    assert d.method == "exact"
    assert np.hypot(d.x - x, d.y - y) < 0.006
    assert yaw_err(d.yaw_deg, yaw) < 4


def test_exact_requires_top_rgb():
    with pytest.raises(ValueError):
        detect_cube_exact(render_head([]), make_color("x", [(0, 5)]))


def test_exact_fallback_when_shade_missing():
    img = render_head([SimCube("red", 0.5, -0.08, 20)])
    img[(img == np.array([212, 78, 80])).all(-1)] = (160, 55, 58)   # destroy flat top shade
    d = detect_cube_exact(img, "red")
    assert d is not None and d.method == "fallback"
    assert np.hypot(d.x - 0.5, d.y + 0.08) < 0.02


def test_absent_colour_returns_none():
    img = render_head([SimCube("red", 0.5, 0.0, 0)])
    assert detect_cube(img, "green") is None
    assert detect_cube_exact(img, "green") is None
    assert detect_cube(img, BLUE) is None


def test_detect_cubes_dict_and_two_colours():
    img = render_head([SimCube("red", 0.5, -0.1, 0), SimCube("green", 0.5, 0.1, 0)])
    out = detect_cubes(img, ["red", "green"])
    assert out["red"].y < 0 < out["green"].y


def test_stacked_cube_uses_top_z():
    img = render_head([SimCube("green", 0.5, 0.1, 0), SimCube("red", 0.5, 0.1, 0, z0=0.045)])
    d = detect_cube(img, "red", top_z=0.09)
    assert np.hypot(d.x - 0.5, d.y - 0.1) < 0.008


def test_silhouette_fit_recovers_pose():
    img = render_head([SimCube("red", 0.5, -0.05, 30)])
    f = silhouette_fit(color_mask(img, "red"))
    assert f[0] > 0.7
    assert np.hypot(f[1] - 0.5, f[2] + 0.05) < 0.01
    assert yaw_err(f[3], 30) < 6


def test_as_color():
    assert as_color("red") is RED and as_color("GREEN") is GREEN
    assert as_color(BLUE) is BLUE


def test_visibility_and_occlusion():
    cube = SimCube("red", 0.5, -0.05, 0)
    img = render_head([cube])
    vis, n, occ = cube_visibility(img, "red", 0.5, -0.05, 0)
    assert vis and occ < 0.25
    img2 = img.copy()
    d = detect_cube(img, "red")
    u, v = [int(t) for t in __import__("skilllib").world_to_pixel(np.array([d.x, d.y, 0.03]))]
    img2[v - 20:v + 20, u - 3:u + 20] = (240, 240, 240)       # arm hides the right part
    vis2, n2, occ2 = cube_visibility(img2, "red", 0.5, -0.05, 0)
    assert occ2 > occ + 0.3
    img3 = img.copy(); img3[:] = (172, 152, 137)
    vis3, n3, occ3 = cube_visibility(img3, "red")
    assert not vis3 and n3 == 0 and occ3 is None


def test_expected_area_matches_render():
    img = render_head([SimCube("red", 0.5, -0.05, 25)])
    n = int(color_mask(img, "red").sum())
    exp = expected_pixel_area(0.5, -0.05, 25)
    assert abs(n - exp) / exp < 0.25


def test_wrist_blob_and_refine():
    img = np.full((240, 320, 3), (172, 152, 137), np.uint8)
    img[100:140, 200:250] = (212, 78, 80)
    b = wrist_blob(img, "red")
    assert abs(b["cx"] - 224.5) < 1 and abs(b["cy"] - 119.5) < 1 and not b["touches_border"]
    assert wrist_centering_error(b, (160, 120))[0] > 60
    xy = refine_xy_with_wrist([0.5, 0.0], b, (224.5, 119.5), 0.001)
    assert np.allclose(xy, [0.5, 0.0], atol=1e-3)
    assert wrist_blob(img, "green") is None
    img[:, :60] = (212, 78, 80)
    assert wrist_blob(img, "red")["touches_border"]
