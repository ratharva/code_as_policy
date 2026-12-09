import json

import h5py
import numpy as np

from demos.experts.cubes import down_with_yaw, grasp_yaw, quat_to_mat
from demos.loader import load_demos, split


def _write_fake(path, n=5, T=12):
    with h5py.File(path, "w") as f:
        f.attrs["stages"] = json.dumps(["approach", "descend", "close", "lift", "done"])
        for d in range(n):
            g = f.create_group(f"demo_{d:04d}")
            act = np.zeros((T, 8))
            act[:, 7] = 1.0
            act[6:, 7] = 0.0  # close at step 6
            g["actions"] = act
            g["stage"] = np.array([0] * 4 + [1] * 2 + [2] * 3 + [3] * 3)
            for k, shape in [("hand_pos", (3,)), ("hand_quat", (4,)), ("gripper", ()), ("joint_pos", (9,))]:
                g[k] = np.zeros((T, *shape))
            g["head_rgb"] = np.full((T, 4, 4, 3), d, np.uint8)
            g["wrist_rgb"] = np.zeros((T, 4, 4, 3), np.uint8)
            g["priv/cube_red_pos"] = np.zeros((T, 3))
            g.attrs["seed"] = d


def test_loader_events_spans_and_split(tmp_path):
    _write_fake(tmp_path / "lift_red.hdf5")
    demos = load_demos("lift_red", root=tmp_path)
    assert len(demos) == 5
    d = demos[2]
    assert d.gripper_events == [(6, "close")]
    assert d.stage_spans == [("approach", 0, 4), ("descend", 4, 6), ("close", 6, 9), ("lift", 9, 12)]
    assert d.head_rgb(0)[0, 0, 0] == 2 and d.head_rgb().shape == (12, 4, 4, 3)
    fit, held = split(demos, held_out=2)
    assert len(fit) == 3 and len(held) == 2 and not {x.name for x in fit} & {x.name for x in held}


def test_grasp_yaw_folds_and_down_quat_points_down():
    for psi in np.linspace(-3, 3, 13):
        q = np.array([np.cos(psi / 2), 0, 0, np.sin(psi / 2)])
        g = grasp_yaw(q)
        assert -np.pi / 4 - 1e-9 <= g <= np.pi / 4 + 1e-9
        assert np.isclose(np.cos(4 * (g - psi)), 1.0)  # same face family (90-degree symmetric)
        R = quat_to_mat(down_with_yaw(g))
        assert np.allclose(R @ [0, 0, 1], [0, 0, -1])  # hand z (fingers) points down
