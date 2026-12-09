"""Load demonstrations written by ``demos.generate``.

Low-dimensional streams are loaded eagerly; images are read lazily (a 50-demo stack file is ~2 GB
uncompressed). ``priv`` is exposed for analysis and evaluation only; code policies must never
read it.

    demos = load_demos("lift_red")
    fit, held = split(demos, held_out=10, seed=0)
    d = fit[0]; d.head_rgb(t=0); d.gripper_events; d.stage_spans
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "demos"


@dataclass
class Demo:
    name: str
    path: Path
    hand_pos: np.ndarray
    hand_quat: np.ndarray
    gripper: np.ndarray
    joint_pos: np.ndarray
    actions: np.ndarray
    stage: np.ndarray
    stage_names: list[str]
    priv: dict = field(repr=False)
    attrs: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.actions)

    def _img(self, key, t):
        import h5py

        with h5py.File(self.path, "r") as f:
            ds = f[self.name][key]
            return ds[t] if t is not None else ds[:]

    def head_rgb(self, t: int | slice | None = None) -> np.ndarray:
        return self._img("head_rgb", t)

    def wrist_rgb(self, t: int | slice | None = None) -> np.ndarray:
        return self._img("wrist_rgb", t)

    @property
    def gripper_events(self) -> list[tuple[int, str]]:
        """(step, 'close'|'open') where the commanded gripper changes."""
        g = self.actions[:, 7] > 0.5
        return [(int(t), "open" if g[t] else "close") for t in np.flatnonzero(g[1:] != g[:-1]) + 1]

    @property
    def stage_spans(self) -> list[tuple[str, int, int]]:
        """(stage name, first step, last step + 1) for each contiguous stage."""
        cuts = np.flatnonzero(np.diff(self.stage)) + 1
        starts = np.r_[0, cuts]
        ends = np.r_[cuts, len(self.stage)]
        return [(self.stage_names[self.stage[s]], int(s), int(e)) for s, e in zip(starts, ends)]


def load_demos(task: str, root: str | Path = DEFAULT_DIR) -> list[Demo]:
    import h5py

    path = Path(root) / f"{task}.hdf5"
    out = []
    with h5py.File(path, "r") as f:
        stages = json.loads(f.attrs["stages"])
        for name in sorted(k for k in f if k.startswith("demo_")):
            g = f[name]
            out.append(Demo(
                name=name, path=path,
                hand_pos=g["hand_pos"][:], hand_quat=g["hand_quat"][:], gripper=g["gripper"][:],
                joint_pos=g["joint_pos"][:], actions=g["actions"][:], stage=g["stage"][:],
                stage_names=stages, priv={k: g["priv"][k][:] for k in g["priv"]}, attrs=dict(g.attrs),
            ))
    return out


def split(demos: list[Demo], held_out: int = 10, seed: int = 0) -> tuple[list[Demo], list[Demo]]:
    """Random fit / held-out split (PCP fits on a subset and validates on held-out demos)."""
    idx = np.random.default_rng(seed).permutation(len(demos))
    held = set(idx[:held_out].tolist())
    return [d for i, d in enumerate(demos) if i not in held], [d for i, d in enumerate(demos) if i in held]
