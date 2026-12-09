"""Closed-loop evaluation in the simulator: success rate on held-out seeds.

Seeds from TEST_SEED_BASE upward were never used for demos (demos use 1000+). One Policy instance
runs per parallel env; ``predict`` is called every EXEC_STEPS steps and its first EXEC_STEPS rows
are executed through the safety layer. An episode succeeds once the task's success check holds
for HOLD_STEPS consecutive steps.

    .venv/bin/python -m eval.rollout --policy <dir> --task lift_red --episodes 100

Failure records (per-env frames + traces) are written when --save_failures is given; Phase 4's
repair loop reads them.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

from forge.contract import EXEC_STEPS, check_chunk, load_policy_class

TEST_SEED_BASE = 5000
VAL_SEED_BASE = 3000
HOLD_STEPS = 5


def _policy_obs(obs, i):
    return {"head_rgb": obs["head_rgb"][i], "wrist_rgb": obs["wrist_rgb"][i], "hand_pos": obs["hand_pos"][i],
            "hand_quat": obs["hand_quat"][i], "gripper": float(obs["gripper"][i]), "joint_pos": obs["joint_pos"][i]}


def run_episodes(sim, Policy, params_dir, task, seed, save_dir: Path | None = None, extra_steps: int = 40,
                 keep: int | None = None, perturb: tuple = ()):
    """One batch of sim.num_envs episodes. Returns per-env dicts. Failures are saved only for the
    first ``keep`` envs, the ones the caller will count."""
    n = sim.num_envs
    obs = sim.reset(seed=seed, init=task.init)
    pols, errors = [], [None] * n
    for i in range(n):
        p = Policy(str(params_dir))
        p.reset()
        pols.append(p)
    streak = np.zeros(n, int)
    done = np.zeros(n, bool)
    t_done = np.full(n, -1)
    calls_ms = []
    frames = [[] for _ in range(n)] if save_dir else None
    max_steps = task.max_steps + extra_steps
    perturber = None
    if perturb:
        from sim.perturb import Perturber

        perturber = Perturber(perturb, n, seed, obj=task.obj, other=task.other)
    trace = [[] for _ in range(n)]
    for t0 in range(0, max_steps, EXEC_STEPS):
        hold = sim.hold_action()
        chunks = np.repeat(hold[:, None], EXEC_STEPS, axis=1)
        for i in range(n):
            if done[i] or errors[i]:
                continue
            try:
                c0 = time.perf_counter()
                c = check_chunk(pols[i].predict(_policy_obs(obs, i)))
                calls_ms.append(1000 * (time.perf_counter() - c0))
            except Exception:  # noqa: BLE001
                errors[i] = traceback.format_exc(limit=6)
                continue
            k = min(EXEC_STEPS, len(c))
            chunks[i, :k] = c[:k]
            chunks[i, k:] = c[k - 1]
        rec = [] if save_dir else None
        obs, info = sim.step_chunk(chunks, record=rec)
        if save_dir:
            for o in rec:
                for i in range(n):
                    if not done[i]:
                        frames[i].append((o["head_rgb"][i], o["wrist_rgb"][i]))
        active = ~done & np.array([e is None for e in errors])
        for i in np.flatnonzero(active):
            trace[i].append([t0 + EXEC_STEPS, round(float(obs["gripper"][i]), 3),
                             round(float(obs["hand_pos"][i][2]), 3), round(float(obs["priv"][f"cube_{task.obj}_pos"][i][2]), 3)])
        ok = task.success(obs)
        if perturber is not None:
            perturber.apply(sim, obs, t0 + EXEC_STEPS, active & ~ok)
        streak = np.where(ok, streak + EXEC_STEPS, 0)
        newly = (streak >= HOLD_STEPS) & ~done
        t_done[newly] = t0 + EXEC_STEPS
        done |= newly
        if np.all(done | np.array([e is not None for e in errors])):
            break
    results = []
    for i in range(n):
        r = {"seed": seed, "env": i, "success": bool(done[i]), "steps": int(t_done[i]) if done[i] else None,
             "error": errors[i], "final_priv": {k: np.round(v[i], 4).tolist() for k, v in obs["priv"].items()},
             "unsafe_chunks": None, "perturbations": perturber.events[i] if perturber else [],
             "trace": trace[i]}
        results.append(r)
        if save_dir and not done[i] and (keep is None or i < keep):
            _save_failure(save_dir, seed, i, frames[i], r)
    return results, calls_ms


def _save_failure(save_dir: Path, seed, i, frames, r):
    from PIL import Image

    d = save_dir / f"seed{seed}_env{i}"
    d.mkdir(parents=True, exist_ok=True)
    idx = np.linspace(0, len(frames) - 1, min(12, len(frames))).astype(int) if frames else []
    if len(idx):
        head = np.concatenate([np.concatenate([frames[k][0] for k in idx[j:j + 6]], axis=1)
                               for j in range(0, len(idx), 6) if len(idx[j:j + 6]) == 6] or
                              [np.concatenate([frames[k][0] for k in idx], axis=1)], axis=0)
        Image.fromarray(head).save(d / "head_sheet.png")
    (d / "result.json").write_text(json.dumps(r, indent=1))


def evaluate(policy_dir, task_name: str, episodes: int = 64, num_envs: int = 16, seed_base: int = TEST_SEED_BASE,
             params_dir=None, save_failures: Path | None = None, sim=None, perturb: tuple = ()) -> dict:
    from sim.env import TabletopSim
    from sim.tasks import TASKS

    task = TASKS[task_name]
    Policy = load_policy_class(policy_dir)
    params_dir = Path(params_dir or Path(policy_dir) / "params")
    out, calls = [], []

    def _run(s):
        for b in range((episodes + num_envs - 1) // num_envs):
            res, ms = run_episodes(s, Policy, params_dir, task, seed_base + b, save_failures,
                                   keep=episodes - len(out), perturb=tuple(perturb))
            out.extend(res[: episodes - len(out)])
            calls.extend(ms)

    if sim is None:
        with TabletopSim(num_envs=num_envs, episode_length_s=120.0) as s:
            _run(s)
    else:
        _run(sim)
    succ = [r["success"] for r in out]
    return {
        "task": task_name, "episodes": len(out), "success_rate": float(np.mean(succ)),
        "errors": sum(r["error"] is not None for r in out),
        "mean_steps_to_success": float(np.mean([r["steps"] for r in out if r["success"]])) if any(succ) else None,
        "ms_per_call": float(np.mean(calls)) if calls else None, "seed_base": seed_base,
        "perturb": list(perturb),
        "per_episode": out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--num_envs", type=int, default=16)
    ap.add_argument("--seed_base", type=int, default=TEST_SEED_BASE)
    ap.add_argument("--params", default=None)
    ap.add_argument("--save_failures", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--perturb", default="", help="comma-separated: nudge,drop (default: none)")
    args = ap.parse_args()
    r = evaluate(args.policy, args.task, args.episodes, args.num_envs, args.seed_base, args.params,
                 Path(args.save_failures) if args.save_failures else None,
                 perturb=tuple(k for k in args.perturb.split(",") if k))
    if args.out:
        Path(args.out).write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "per_episode"}, indent=1))


if __name__ == "__main__":
    main()
