import numpy as np
import pytest
from skilllib import PickPlaceMachine, Task, PlaceTarget, PickPlaceParams, make_color, StageMachine
from skilllib.synth import SimCube, MiniSim

BLUE = make_color("blue", [(100, 130)], 100, 50, top_rgb=(70, 90, 210))


def run(machine, sim, calls=200, until=None):
    machine.reset()
    for i in range(calls):
        sim.step(machine.predict(sim.obs()))
        if machine.done and (until is None or until()):
            return i
    return None


def stacked(top, bottom, z0=0.045, tol=0.012):
    return abs(top.z0 - z0) < 1e-3 and np.hypot(top.x - bottom.x, top.y - bottom.y) < tol


@pytest.mark.parametrize("pick,base", [("red", "green"), ("green", "red")])
@pytest.mark.parametrize("cond", ["clean", "nudge", "drop"])
def test_stack_either_way(pick, base, cond):
    for seed in range(3):
        rng = np.random.default_rng(seed)
        a = SimCube(pick, rng.uniform(.44, .56), rng.uniform(-.16, -.03), rng.uniform(-45, 45))
        b = SimCube(base, rng.uniform(.44, .56), rng.uniform(.06, .16), rng.uniform(-45, 45))
        sim = MiniSim([a, b], max_step=0.02, nudge=(5, 0.012, -0.01) if cond == "nudge" else None,
                      drop_at_call=1 if cond == "drop" else None)
        m = PickPlaceMachine(Task(pick, PlaceTarget.on_cube(base)))
        assert run(m, sim) is not None, (pick, cond, seed, m.phase)
        assert stacked(a, b, tol=0.015), (a, b)


def test_place_on_table_xy():
    a = SimCube("red", 0.5, -0.1, 20)
    b = SimCube("green", 0.5, 0.12, 0)
    sim = MiniSim([a, b], max_step=0.02)
    m = PickPlaceMachine(Task("red", PlaceTarget.on_table(0.45, 0.0)))
    assert run(m, sim) is not None
    assert np.hypot(a.x - 0.45, a.y - 0.0) < 0.012 and a.z0 < 1e-3 and sim.held is None


def test_two_task_sequence():
    r = SimCube("red", 0.48, -0.1, 15)
    g = SimCube("green", 0.52, 0.1, -20)
    b = SimCube("blue", 0.45, 0.0, 5)
    sim = MiniSim([r, g, b], max_step=0.02)
    m = PickPlaceMachine([Task("red", PlaceTarget.on_cube("green")),
                          Task(BLUE, PlaceTarget.on_cube("red", support_top_z=0.09))])
    assert run(m, sim, calls=400) is not None
    assert m.task_idx == 1
    assert stacked(r, g, tol=0.015)
    assert abs(b.z0 - 0.09) < 1e-3 and np.hypot(b.x - r.x, b.y - r.y) < 0.02


def test_lift_only_holds():
    a = SimCube("red", 0.5, -0.08, 10)
    b = SimCube("green", 0.5, 0.1, 0)
    sim = MiniSim([a, b], max_step=0.02)
    m = PickPlaceMachine(Task("red", PlaceTarget.hold(0.25)))
    assert run(m, sim) is not None
    assert sim.held is a and a.z0 > 0.2


def test_reset_and_state_machine_basics():
    m = PickPlaceMachine(Task("red", PlaceTarget.on_cube("green")))
    assert m.phase == "approach" and not m.done
    sm = StageMachine("a")
    sm.enter("b"); sm.tick()
    assert sm.phase == "b" and sm.timer == 1 and sm.history == ["a", "b"]
    m.cmd = None
    m.reset()
    assert m.cmd is None and m.task_idx == 0


def test_chunk_shape_and_quaternion_norm():
    a = SimCube("red", 0.5, -0.08, 10)
    sim = MiniSim([a, SimCube("green", 0.5, 0.1, 0)])
    m = PickPlaceMachine(Task("red", PlaceTarget.on_cube("green")), PickPlaceParams(rows_per_call=6))
    ch = m.predict(sim.obs())
    assert ch.shape == (6, 8) and np.allclose(np.linalg.norm(ch[:, 3:7], axis=1), 1)
