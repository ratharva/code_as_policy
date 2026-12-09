import numpy as np
import pytest
from skilllib import GraspController, GraspParams, grasp_verdict, slip_detected
from skilllib.synth import SimCube, MiniSim


def test_verdicts():
    assert grasp_verdict(0.05) == "miss"
    assert grasp_verdict(0.5) == "held"
    assert grasp_verdict(0.5, held_below=0.4) == "closing"
    assert slip_detected(0.1) and not slip_detected(0.5)


def run_lift(color, cond, other="green", max_calls=80, seed=0, params=None):
    rng = np.random.default_rng(seed)
    target = SimCube(color, rng.uniform(.44, .56), rng.uniform(-.16, -.03), rng.uniform(-45, 45))
    oth = SimCube(other, rng.uniform(.44, .56), rng.uniform(.06, .16), rng.uniform(-45, 45))
    if color == "green":
        target.y, oth.y = -target.y, -oth.y
    sim = MiniSim([target, oth], max_step=0.02,
                  nudge=(5, 0.015, -0.01) if cond == "nudge" else None,
                  drop_at_call=1 if cond == "drop" else None)
    ctl = GraspController(color, params)
    for i in range(max_calls):
        sim.step(ctl.predict(sim.obs()))
        if sim.held is target and target.z0 > 0.2:
            return True, ctl, sim
    return False, ctl, sim


@pytest.mark.parametrize("color,other", [("red", "green"), ("green", "red")])
@pytest.mark.parametrize("cond", ["clean", "nudge", "drop"])
def test_lift_any_colour_with_recovery(color, other, cond):
    for seed in range(3):
        ok, ctl, sim = run_lift(color, cond, other, seed=seed)
        assert ok, (color, cond, seed, ctl.phase)
    if cond == "drop":
        assert ctl.retries >= 1


def test_missed_grasp_retries_and_cap():
    # cube far from where fingers close -> perception-fed controller still succeeds; here force a miss
    ctl = GraspController("red", GraspParams(max_retries=1))
    ctl.cube = (0.5, 0.0, 0.0)
    ctl.phase = "close"
    ctl.close_calls = 2
    obs = {"head_rgb": np.zeros((240, 320, 3), np.uint8), "hand_pos": np.array([0.5, 0, 0.12]),
           "hand_quat": np.array([0, 1, 0, 0.0]), "gripper": 0.0}
    ch = ctl.predict(obs)
    assert ctl.phase == "approach" and ctl.retries == 1 and ch[0, 7] == 1.0


def test_search_when_cube_unseen():
    ctl = GraspController("red")
    obs = {"head_rgb": np.full((240, 320, 3), (172, 152, 137), np.uint8),
           "hand_pos": np.array([0.4, 0.0, 0.45]), "hand_quat": np.array([0, 1, 0, 0.0]), "gripper": 1.0}
    ch = ctl.predict(obs)
    assert ch.shape == (8, 8) and ch[-1, 2] < 0.45 - 0.01 and ch[0, 7] == 1.0
