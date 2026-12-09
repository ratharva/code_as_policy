import numpy as np
import pytest

from safety.guard import ActionGuard, UnsafeAction
from skills.move.primitives import DemoBlender, RidgeRegressor, pose_to_mat, rigid_retarget
from skills.plan.stages import Stage, StageMachine

Q = [1.0, 0, 0, 0]


def chunk(pos, n=4, g=1.0):
    return np.array([[*pos, *Q, g]] * n)


# ---------- safety ----------
def test_guard_passes_good_chunk():
    a = ActionGuard().check(chunk([0.5, 0.0, 0.2]), current_pos=[0.5, 0, 0.2])
    assert np.allclose(a, chunk([0.5, 0.0, 0.2]))


@pytest.mark.parametrize("bad", [np.full((4, 8), np.nan), np.zeros((4, 7)), np.zeros((0, 8)), np.zeros((40, 8))])
def test_guard_rejects_malformed(bad):
    with pytest.raises(UnsafeAction):
        ActionGuard().check(bad)


def test_guard_rejects_zero_quaternion():
    a = chunk([0.5, 0, 0.2])
    a[:, 3:7] = 0
    with pytest.raises(UnsafeAction):
        ActionGuard().check(a)


def test_guard_clamps_workspace_gripper_and_rate():
    g = ActionGuard()
    a = g.check(chunk([5.0, 0, 0.2], g=3.0), current_pos=[0.5, 0, 0.2])
    assert np.all(a[:, 0] <= 0.8) and np.all(a[:, 7] == 1.0)
    assert np.linalg.norm(a[0, :3] - [0.5, 0, 0.2]) <= g.max_step + 1e-9
    assert g.reports


def test_guard_fuzz_never_emits_unsafe():
    rng = np.random.default_rng(0)
    g = ActionGuard()
    for _ in range(500):
        a = rng.normal(0, 3, (16, 8))
        try:
            out = g.check(a, current_pos=[0.5, 0, 0.2])
        except UnsafeAction:
            continue
        assert np.all(np.isfinite(out))
        assert np.all(out[:, :3] >= g.workspace.lo - 1e-9) and np.all(out[:, :3] <= g.workspace.hi + 1e-9)
        assert np.allclose(np.linalg.norm(out[:, 3:7], axis=1), 1)
        assert np.all((out[:, 7] >= 0) & (out[:, 7] <= 1))


# ---------- move ----------
def test_ridge_recovers_linear_map():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    Y = X @ np.array([[1.0, -2], [0.5, 0], [0, 3]]) + 0.7
    r = RidgeRegressor(alpha=1e-6).fit(X, Y)
    assert np.allclose(r.predict(X), Y, atol=1e-4)


def test_blender_picks_nearest_demo():
    keys = np.array([[0.0, 0], [1.0, 1]])
    chunks = np.stack([np.zeros((16, 8)), np.ones((16, 8))])
    b = DemoBlender(bandwidth=0.1).fit(keys, chunks)
    assert np.allclose(b.predict([0.98, 1.0]), 1, atol=1e-3)
    assert np.allclose(b.predict([0.5, 0.5]), 0.5, atol=1e-6)


def test_rigid_retarget_translation_and_rotation():
    traj = np.array([[0.1, 0, 0, *Q, 0], [0.2, 0, 0, *Q, 1]])
    demo = pose_to_mat([0, 0, 0], Q)
    s = np.sqrt(0.5)
    obs = pose_to_mat([0.5, 0.1, 0], [s, 0, 0, s])  # +90 deg about z, translated
    out = rigid_retarget(traj, demo, obs)
    assert np.allclose(out[:, :3], [[0.5, 0.2, 0], [0.5, 0.3, 0]], atol=1e-9)
    assert np.allclose(np.abs(out[:, 3:7]), [s, 0, 0, s], atol=1e-9)
    assert np.allclose(out[:, 7], traj[:, 7])


# ---------- plan ----------
def test_stage_machine_advance_and_retry():
    sm = StageMachine([
        Stage("reach", act=lambda z, m: "reach", done=lambda z, m: z["near"]),
        Stage("grasp", act=lambda z, m: "grasp", done=lambda z, m: z["held"],
              failed=lambda z, m: z["dropped"], retry_to="reach", max_retries=1),
    ])
    assert sm.step({"near": False, "held": False, "dropped": False}) == "reach"
    assert sm.step({"near": True, "held": False, "dropped": False}) == "grasp"
    assert sm.step({"near": False, "held": False, "dropped": True}) == "reach"
    assert sm.retries == {"grasp": 1}
    assert sm.step({"near": True, "held": True, "dropped": False}) is None
    assert sm.finished
