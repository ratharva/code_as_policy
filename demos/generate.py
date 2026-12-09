"""Generate expert demonstrations for a task and save successful ones to HDF5.

    .venv/bin/python -m demos.generate --task lift_red --num 50 --num_envs 16

Layout of data/demos/<task>.hdf5 (obs at step t is paired with the action issued at step t):
    demo_0000/
        head_rgb, wrist_rgb   (T, 240, 320, 3) uint8
        hand_pos (T, 3)  hand_quat (T, 4, wxyz)  gripper (T,)  joint_pos (T, 9)
        actions  (T, 8)       [x, y, z, qw, qx, qy, qz, gripper] fingertip target
        stage    (T,) int     expert stage index (names in file attrs)
        priv/cube_*_pos, priv/cube_*_quat   (T, ...)   privileged, for analysis only
    attrs on demo: seed, env_index, length, task
    attrs on file: task, instruction, stages, expert success rate
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

HOLD_AFTER_DONE = 6


def run_batch(sim, task, expert, seed):
    """Run one parallel batch. Returns [(success, steps)] per env; a step is (obs, env_index, action, stage)."""
    obs = sim.reset(seed=seed, init=task.init)
    expert.reset(obs)
    n = sim.num_envs
    buf = [[] for _ in range(n)]
    end_t = np.full(n, -1)  # last recorded step per env (expert done + hold window)
    succ = np.zeros(n, bool)
    for t in range(task.max_steps):
        rows = expert.act(obs)
        for i in range(n):
            if end_t[i] < 0 or t <= end_t[i]:
                buf[i].append((obs, i, rows[i].copy(), int(expert.k[i])))
        obs, _ = sim.step_chunk(rows[:, None, :])
        # judge each env when its own recording ends, not when the whole batch ends
        ok_now = task.success(obs)
        closing = end_t == t
        succ[closing] = ok_now[closing] & ~expert.failed[closing]
        end_t[(end_t < 0) & expert.done] = t + HOLD_AFTER_DONE
        if np.all((end_t >= 0) & (end_t <= t)):
            break
    for i in np.flatnonzero(~succ):
        if expert.failed[i]:
            why = f"timed out in '{expert.stage(i)}'"
        elif end_t[i] < 0 or end_t[i] > t:
            why = f"ran out of steps in '{expert.stage(i)}'"
        else:
            why = "expert finished, success check false"
        print(f"  env {i}: failed ({why}); red {obs['priv']['cube_red_pos'][i].round(3)} "
              f"green {obs['priv']['cube_green_pos'][i].round(3)} grip {obs['gripper'][i]:.2f}")
    return [(bool(succ[i]), buf[i]) for i in range(n)]


def to_arrays(steps):
    def col(f):
        return np.stack([f(o, i) for (o, i, _, _) in steps])

    return {
        "head_rgb": col(lambda o, i: o["head_rgb"][i]),
        "wrist_rgb": col(lambda o, i: o["wrist_rgb"][i]),
        "hand_pos": col(lambda o, i: o["hand_pos"][i]),
        "hand_quat": col(lambda o, i: o["hand_quat"][i]),
        "gripper": col(lambda o, i: o["gripper"][i]),
        "joint_pos": col(lambda o, i: o["joint_pos"][i]),
        "actions": np.stack([a for (_, _, a, _) in steps]),
        "stage": np.array([k for (_, _, _, k) in steps]),
        "priv": {k: col(lambda o, i, k=k: o["priv"][k][i]) for k in steps[0][0]["priv"]},
    }


def contact_sheet(frames, path, cols=6):
    from PIL import Image

    idx = np.linspace(0, len(frames) - 1, cols * 2).astype(int)
    h, w = frames.shape[1:3]
    sheet = Image.new("RGB", (w * cols, h * 2))
    for j, k in enumerate(idx):
        sheet.paste(Image.fromarray(frames[k]), ((j % cols) * w, (j // cols) * h))
    sheet.save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="lift_red")
    p.add_argument("--num", type=int, default=50, help="successful demos to keep")
    p.add_argument("--num_envs", type=int, default=16)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--max_batches", type=int, default=20)
    p.add_argument("--out", default="data/demos")
    args = p.parse_args()

    import h5py

    from demos.experts.cubes import STAGES, CubeExpert
    from sim.env import TabletopSim
    from sim.tasks import TASKS

    task = TASKS[args.task]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{task.name}.hdf5"
    tried = kept = succeeded = 0
    lengths = []
    t0 = time.time()
    with TabletopSim(num_envs=args.num_envs, episode_length_s=120.0) as sim, h5py.File(path, "w") as f:
        f.attrs.update(task=task.name, instruction=task.instruction, stages=json.dumps(STAGES[task.name]))
        for b in range(args.max_batches):
            seed = args.seed + b
            expert = CubeExpert(task.name, sim.num_envs, rng=np.random.default_rng(seed))
            eps = run_batch(sim, task, expert, seed)
            for i, (ok, steps) in enumerate(eps):
                tried += 1
                succeeded += ok
                if not ok or kept >= args.num:
                    continue
                arr = to_arrays(steps)
                g = f.create_group(f"demo_{kept:04d}")
                for k, v in arr.items():
                    if k == "priv":
                        for kk, vv in v.items():
                            g.create_dataset(f"priv/{kk}", data=vv)
                    elif v.ndim == 4:
                        g.create_dataset(k, data=v, compression="lzf", chunks=(1, *v.shape[1:]))
                    else:
                        g.create_dataset(k, data=v)
                g.attrs.update(seed=seed, env_index=i, length=len(steps), task=task.name)
                if kept == 0:
                    contact_sheet(arr["head_rgb"], out / f"{task.name}_demo0_head.png")
                    contact_sheet(arr["wrist_rgb"], out / f"{task.name}_demo0_wrist.png")
                lengths.append(len(steps))
                kept += 1
            print(f"batch {b} seed {seed}: {sum(ok for ok, _ in eps)}/{len(eps)} succeeded; kept {kept}/{args.num}",
                  flush=True)
            if kept >= args.num:
                break
        f.attrs.update(expert_episodes=tried, expert_successes=succeeded, num_demos=kept)
    print(json.dumps({
        "task": task.name, "file": str(path), "kept": kept, "episodes_run": tried,
        "expert_success_rate": round(succeeded / max(tried, 1), 3),
        "mean_len": float(np.mean(lengths)) if lengths else None, "minutes": round((time.time() - t0) / 60, 1),
        "size_mb": round(path.stat().st_size / 2**20, 1),
    }))


if __name__ == "__main__":
    main()
