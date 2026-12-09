"""Backend of the agent's ``rollout`` tool (Phase 4, sim-in-the-loop repair).

Fits the workspace policy on all demos, runs it in the simulator on VALIDATION seeds (never the
test seeds), and prints one JSON line: success per condition plus a compact record of each
failure (perturbation events, a subsampled trace, and a contact sheet saved in the workspace).

    python -m eval.sim_tool <workspace> <task> <conditions,comma,separated> <episodes>
"""

from __future__ import annotations

import json
import shutil
import sys
import traceback
from pathlib import Path

from eval.rollout import VAL_SEED_BASE, evaluate
from sim.tasks import TASKS

MAX_FAILURES_LISTED = 6


def _trace_summary(trace, every=3):
    """[step, gripper, hand_z, red_z] rows -> a short string; runs of unchanged rows are collapsed."""
    rows = trace[::every] + ([trace[-1]] if trace and (len(trace) - 1) % every else [])
    parts, i = [], 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1][1:] == rows[i][1:]:
            j += 1
        t, g, hz, rz = rows[i]
        parts.append(f"{t}:{g:.2f}/{hz:.2f}/{rz:.3f}" + (f" (same until {rows[j][0]})" if j > i else ""))
        i = j + 1
    return " ".join(parts)


def main(ws: str, task: str, conditions: str, episodes: int):
    from eval.offline import fit_policy
    from forge.data import load_agent_demos
    from sim.env import TabletopSim

    ws = Path(ws)
    pol = ws / "policy"
    params = pol / "params_sim"
    out_dir = ws / "sim"
    conds = [c for c in conditions.split(",") if c]
    try:
        fit_policy(pol, load_agent_demos(task), params)
    except Exception:  # noqa: BLE001
        print(json.dumps({"error": "fit failed:\n" + traceback.format_exc(limit=8)}))
        return
    res = {"seed_base": VAL_SEED_BASE, "conditions": {}}
    with TabletopSim(num_envs=episodes, episode_length_s=120.0) as s:
        for c in conds:
            perturb = () if c == "clean" else tuple(c.split("+"))
            fdir = out_dir / c
            shutil.rmtree(fdir, ignore_errors=True)
            r = evaluate(pol, task, episodes=episodes, num_envs=episodes, seed_base=VAL_SEED_BASE,
                         params_dir=params, save_failures=fdir, sim=s, perturb=perturb)
            fails = [e for e in r["per_episode"] if not e["success"]]
            listed = []
            for e in fails[:MAX_FAILURES_LISTED]:
                listed.append({
                    "episode": f"seed{e['seed']}_env{e['env']}",
                    "contact_sheet": f"sim/{c}/seed{e['seed']}_env{e['env']}/head_sheet.png",
                    "perturbations": e["perturbations"],
                    "error": e["error"],
                    "final_cube_pos": e["final_priv"][f"cube_{TASKS[task].obj}_pos"],
                    "trace": _trace_summary(e["trace"]),
                })
            res["conditions"][c] = {"success": f"{len(r['per_episode']) - len(fails)}/{len(r['per_episode'])}",
                                    "errors": r["errors"], "ms_per_call": r["ms_per_call"],
                                    "failures": listed, "more_failures": max(0, len(fails) - len(listed))}
    print(json.dumps(res))


if __name__ == "__main__":
    try:
        main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
    except Exception:  # noqa: BLE001
        print(json.dumps({"error": traceback.format_exc(limit=8)}))
