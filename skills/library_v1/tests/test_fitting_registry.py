import json
import os
import numpy as np
import skilllib
from skilllib import fit_grasp_offset, save_params, load_params
from skilllib.synth import SimCube, render_head

HERE = os.path.dirname(os.path.abspath(__file__))


class FakeDemo:
    def __init__(self, x, y):
        self._img = render_head([SimCube("red", x, y, 10)])
        a = np.zeros((40, 8))
        a[:, 0], a[:, 1] = x + 0.002, y - 0.003
        self.actions = a
        self.gripper_events = [(20, "close")]

    def head_rgb(self, i):
        return self._img


def test_fit_grasp_offset_recovers_constant_bias():
    demos = [FakeDemo(0.45 + 0.02 * i, -0.1 + 0.02 * i) for i in range(5)]
    off = fit_grasp_offset(demos, "red")
    assert off.shape == (2,) and abs(off[0] - 0.002) < 0.004 and abs(off[1] + 0.003) < 0.004
    assert np.allclose(fit_grasp_offset([], "red"), 0)


def test_params_roundtrip(tmp_path):
    save_params(str(tmp_path / "p"), {"off": np.array([0.1, 0.2]), "n": np.int64(3)})
    assert load_params(str(tmp_path / "p")) == {"off": [0.1, 0.2], "n": 3}
    assert load_params(str(tmp_path / "missing")) == {}


def test_registry_entries_exist():
    reg = json.load(open(os.path.join(HERE, "..", "registry.json")))
    assert reg["skills"]
    for s in reg["skills"]:
        assert set(s) >= {"name", "module", "signature", "summary", "source"}
        mod = __import__("skilllib." + s["module"], fromlist=["x"])
        assert hasattr(mod, s["name"]), s["name"]
        assert hasattr(skilllib, s["name"]), s["name"]


def test_public_api_documented():
    for n in skilllib.__all__:
        obj = getattr(skilllib, n)
        if callable(obj) and not isinstance(obj, type(np.zeros)):
            assert getattr(obj, "__doc__", None), n
