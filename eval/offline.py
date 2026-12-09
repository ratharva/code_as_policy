"""Offline validation (Pixel Code Policy, Eq. 5): replay held-out demos through a policy.

For each held-out demo, the policy is reset and fed the demo's observations in order. It is
queried every EXEC_STEPS steps, as at run time. Each predicted chunk is compared with the demo's
next actions:
    pos_err   mean ||p_hat - p|| over the chunk's rows (metres)
    rot_err   mean angle between predicted and demo orientations (degrees)
    grip_acc  fraction of rows where the open/close command matches
Reported per demo and over time in tenths of the episode, so the agent can see *where* it drifts.

    .venv/bin/python -m eval.offline --policy runs/forge/lift_red/<run>/policy --task lift_red
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

from forge.contract import EXEC_STEPS, check_chunk, load_fit_fn, load_policy_class
from forge.data import fit_held_split, load_agent_demos


def _quat_angle_deg(q1, q2):
    d = np.abs(np.sum(q1 * q2, axis=-1)) / (np.linalg.norm(q1, axis=-1) * np.linalg.norm(q2, axis=-1))
    return np.degrees(2 * np.arccos(np.clip(d, -1, 1)))


def fit_policy(policy_dir: Path, demos, params_dir: Path | None = None) -> Path:
    policy_dir = Path(policy_dir)
    params_dir = Path(params_dir or policy_dir / "params")
    params_dir.mkdir(parents=True, exist_ok=True)
    load_fit_fn(policy_dir)(demos, str(params_dir))
    return params_dir


def evaluate_demo(Policy, params_dir: Path, demo) -> dict:
    pol = Policy(str(params_dir))
    pol.reset()
    T = len(demo)
    head, wrist = demo.head_rgb(), demo.wrist_rgb()
    rows, times = [], []
    for t in range(0, T, EXEC_STEPS):
        obs = {"head_rgb": head[t], "wrist_rgb": wrist[t], "hand_pos": demo.hand_pos[t],
               "hand_quat": demo.hand_quat[t], "gripper": float(demo.gripper[t]), "joint_pos": demo.joint_pos[t]}
        t0 = time.perf_counter()
        chunk = check_chunk(pol.predict(obs))
        times.append(time.perf_counter() - t0)
        n = min(len(chunk), T - t)
        ref = demo.actions[t : t + n]
        pred = chunk[:n]
        pos = np.linalg.norm(pred[:, :3] - ref[:, :3], axis=1)
        rot = _quat_angle_deg(pred[:, 3:7], ref[:, 3:7])
        grip = (pred[:, 7] > 0.5) == (ref[:, 7] > 0.5)
        rows.extend(zip([t] * n, pos, rot, grip))
    rows = np.array(rows, dtype=float)
    decile = np.minimum((rows[:, 0] / T * 10).astype(int), 9)
    return {
        "demo": demo.name, "length": T,
        "pos_err": float(rows[:, 1].mean()), "rot_err": float(rows[:, 2].mean()), "grip_acc": float(rows[:, 3].mean()),
        "pos_err_by_decile": [round(float(rows[decile == k, 1].mean()), 4) if np.any(decile == k) else None for k in range(10)],
        "grip_acc_by_decile": [round(float(rows[decile == k, 3].mean()), 3) if np.any(decile == k) else None for k in range(10)],
        "ms_per_call": float(1000 * np.mean(times)), "max_ms_per_call": float(1000 * np.max(times)),
    }


def validate(policy_dir: str | Path, task: str) -> dict:
    """Fit on the fixed fit split, score on the held-out split. Never raises: errors are reported."""
    policy_dir = Path(policy_dir)
    demos = load_agent_demos(task)
    fit, held = fit_held_split(demos)
    out = {"task": task, "n_fit": len(fit), "n_held": len(held)}
    try:
        t0 = time.time()
        params = fit_policy(policy_dir, fit, policy_dir / "params_val")
        out["fit_seconds"] = round(time.time() - t0, 1)
    except Exception:  # noqa: BLE001
        out["error"] = "fit.py failed:\n" + traceback.format_exc(limit=8)
        return out
    try:
        Policy = load_policy_class(policy_dir)
        per = [evaluate_demo(Policy, params, d) for d in held]
    except Exception:  # noqa: BLE001
        out["error"] = "policy failed during offline evaluation:\n" + traceback.format_exc(limit=8)
        return out
    out["per_demo"] = per
    out["summary"] = {
        k: round(float(np.mean([p[k] for p in per])), 4) for k in ("pos_err", "rot_err", "grip_acc", "ms_per_call")
    }
    out["summary"]["max_ms_per_call"] = round(max(p["max_ms_per_call"] for p in per), 2)
    out["summary"]["pos_err_by_decile"] = [
        round(float(np.mean([p["pos_err_by_decile"][k] for p in per if p["pos_err_by_decile"][k] is not None])), 4)
        for k in range(10)
    ]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--task", required=True)
    args = ap.parse_args()
    print(json.dumps(validate(args.policy, args.task), indent=1))


if __name__ == "__main__":
    main()
