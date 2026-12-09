"""Perturbation sampling and triggers, with a stand-in sim (no Isaac Lab)."""

import numpy as np
import pytest

from sim.perturb import Perturber
from sim.tasks import REST_Z


class FakeSim:
    def __init__(self):
        self.calls = []

    def set_object_pose(self, name, ids, pos, quat):
        self.calls.append((name, list(ids), np.asarray(pos), np.asarray(quat)))


def obs(n, red_z=REST_Z, grip=1.0):
    red = np.tile([0.5, -0.1, red_z], (n, 1))
    return {"gripper": np.full(n, grip), "hand_pos": np.tile([0.5, -0.1, 0.2], (n, 1)),
            "hand_quat": np.tile([0.0, 1.0, 0.0, 0.0], (n, 1)),
            "priv": {"cube_red_pos": red, "cube_red_quat": np.tile([1.0, 0, 0, 0], (n, 1)),
                     "cube_green_pos": np.tile([0.5, 0.12, REST_Z], (n, 1))}}


def test_nudge_fires_once_in_window():
    n, sim = 8, FakeSim()
    p = Perturber(["nudge"], n, seed=3)
    assert ((p.t_nudge >= 8) & (p.t_nudge <= 20)).all()
    active = np.ones(n, bool)
    for t in range(4, 40, 4):
        p.apply(sim, obs(n), t, active)
    moved = [i for c in sim.calls for i in c[1]]
    assert sorted(moved) == list(range(n))  # every env exactly once
    for _, _, pos, quat in sim.calls:
        d = np.linalg.norm(pos[:, :2] - [0.5, -0.1], axis=1)
        assert ((d >= 0.04 - 1e-9) & (d <= 0.08 + 1e-9)).all()
        assert (np.linalg.norm(pos[:, :2] - [0.5, 0.12], axis=1) >= 0.08).all()
        assert np.allclose(np.linalg.norm(quat, axis=1), 1)
    # same seed, same perturbation
    p2, sim2 = Perturber(["nudge"], n, seed=3), FakeSim()
    for t in range(4, 40, 4):
        p2.apply(sim2, obs(n), t, active)
    assert all(np.allclose(a[2], b[2]) for a, b in zip(sim.calls, sim2.calls))


def test_drop_only_when_held():
    n, sim = 4, FakeSim()
    p = Perturber(["drop"], n, seed=0)
    p.apply(sim, obs(n), 20, np.ones(n, bool))                       # on the table: nothing
    p.apply(sim, obs(n, red_z=REST_Z + 0.05, grip=1.0), 24, np.ones(n, bool))  # open gripper: nothing
    assert not sim.calls
    p.apply(sim, obs(n, red_z=REST_Z + 0.05, grip=0.55), 28, np.ones(n, bool))
    p.apply(sim, obs(n, red_z=REST_Z + 0.05, grip=0.55), 32, np.ones(n, bool))  # no second drop
    assert len(sim.calls) == 1 and sim.calls[0][1] == list(range(n))
    assert all(e[0]["kind"] == "drop" for e in p.events)


def test_unknown_kind():
    with pytest.raises(ValueError):
        Perturber(["shake"], 2, 0)
