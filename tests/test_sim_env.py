"""Simulator integration test (slow: starts Isaac Lab). Run with: pytest -m sim"""

import numpy as np
import pytest

pytestmark = pytest.mark.sim


def test_reach_above_cube_and_reject_nan():
    from sim.env import TabletopSim

    with TabletopSim(num_envs=2) as sim:
        obs = sim.reset(seed=0)
        assert obs["head_rgb"].shape == (2, 240, 320, 3) and obs["head_rgb"].dtype == np.uint8
        assert obs["head_rgb"].std() > 5 and obs["wrist_rgb"].std() > 5

        target = sim.hold_action()
        target[:, :3] = obs["priv"]["cube_red_pos"] + [0, 0, 0.12]
        target[:, 3:7] = [0, 1, 0, 0]  # gripper pointing down (wxyz)
        target[:, 7] = 1.0
        for _ in range(8):  # rate limiter moves at most 5 cm per step, so approach over several chunks
            obs, info = sim.step_chunk(np.repeat(target[:, None], 16, axis=1))
        tip = sim.hold_action()[:, :3]
        assert np.allclose(tip, target[:, :3], atol=0.015), (tip, target[:, :3])

        bad = np.repeat(target[:, None], 16, axis=1)
        bad[1, 3, 0] = np.nan
        obs, info = sim.step_chunk(bad)
        assert info.unsafe[0] is None and "non-finite" in info.unsafe[1]
