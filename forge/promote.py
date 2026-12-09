"""Phase 5: distil working task policies into a shared, tested skill library.

A coding agent reads policies that passed the simulator test (clean + perturbations) and writes a
package `skilllib` of reusable skills with unit tests, a README and a registry. The harness then
checks the library: its tests must pass, and policies the agent recomposes from it for the source
tasks must still pass a short simulator test. Only a library that passes is used in Phase 5 runs.

    .venv/bin/python -m forge.promote --sources lift_red/p4h-sim-r2 stack_red_on_green/p4h-sim-r1 \\
        --budget_usd 3 --out skills/library_v1
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from forge.tools import ROOT, Workspace, _safe_env

SYSTEM = """You maintain a shared skill library for robot control policies written as plain Python code \
(classical computer vision with numpy, OpenCV and scipy, geometry, task logic; no neural networks).

Scene: a Franka Panda arm on a table with a red and a green 4.5 cm cube; a head camera and a wrist camera; \
control at 15 Hz with action rows [x, y, z, qw, qx, qy, qz, g] = fingertip-centre target in the robot base frame \
(metres, z up, table at z = 0) and gripper (g > 0.5 open). Policies implement `Policy(params_dir)` with `reset()` \
and `predict(obs) -> (H, 8)` chunks, plus `fit(demos, out_dir)`. obs keys: head_rgb, wrist_rgb (uint8 240x320x3), \
hand_pos (3,), hand_quat (4,, w x y z), gripper (opening 0..1, 1 = open), joint_pos (9,). The fingertip centre is \
0.107 m beyond the hand frame along its z axis. Head camera: K = {K}, T_world_from_camera = {T}.

sources/ holds policies that already pass the simulator test on their task, including under two perturbations \
(the picked cube is nudged before the grasp; the picked cube slips out after lifting). Each folder has the policy \
files and the author's SUMMARY.md.

Your job: write the package lib/skilllib/ so that future policies for NEW tasks in this scene (other cube, other \
placement targets, longer sequences) can be built mostly from it. Extract and generalise what the sources do well:
- perception: find a cube of a given colour (red or green, or any HSV range) in the head image, estimate its table \
position and yaw, check visibility and occlusion; optionally refine with the wrist camera
- motion: build action rows and chunks, pose helpers, rate-limited moves toward a target, yaw alignment for a \
cube (90-degree symmetric)
- grasping: approach, descend, close, verify the grasp from the gripper opening, detect a slip or a missed grasp, \
recover by re-detecting and retrying
- placing: carry a held cube to a target position (on another cube, or on the table at an x, y), lower, release, \
retreat
- a small stage machine to sequence these, parameterised by which cube to pick and where to place it

Requirements:
- Every public function or class takes the cube colour, targets and thresholds as parameters: nothing may assume \
the red cube or a fixed task.
- lib/skilllib/__init__.py re-exports the public skills. Each module has docstrings that say inputs, outputs, units \
and frames.
- lib/skilllib/tests/ has pytest unit tests (synthetic images and known poses are fine; no simulator), plus a \
conftest.py that puts the folder containing skilllib on sys.path (so `import skilllib` works wherever the package \
is copied, e.g. into a policy folder). Run them \
with run_python, e.g. `import subprocess; print(subprocess.run(["python", "-m", "pytest", "-q", \
"lib/skilllib/tests"], capture_output=True, text=True).stdout)`.
- lib/skilllib/README.md: one short page on how to compose a policy from the skills, with a worked example.
- lib/skilllib/registry.json: {{"skills": [{{"name": ..., "module": ..., "signature": "(args)", "summary": \
"one line", "source": "which source policy it came from"}}]}}.
- check/<task>/policy.py and check/<task>/fit.py for each source task ({tasks}): a policy for that task written \
mostly by composing skills from the library (import with `from skilllib import ...`; the harness copies the \
library next to it). After you finish, the harness runs these in the simulator under the clean, nudge and drop \
conditions. If they fail there, the library is rejected, so keep them faithful to the sources' proven logic.

When the library and its tests are done, call finish with a summary of the skills and any known gaps."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True, help="<task>/<run> under runs/forge")
    ap.add_argument("--budget_usd", type=float, required=True)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max_turns", type=int, default=80)
    ap.add_argument("--out", required=True, help="where to install the library if it passes, e.g. skills/library_v1")
    ap.add_argument("--check_episodes", type=int, default=32)
    ap.add_argument("--run", default=None)
    args = ap.parse_args()

    from eval.rollout import VAL_SEED_BASE, evaluate
    from forge.agent import run_agent
    from forge.agent_openai import OPENAI_MODELS, run_agent_openai
    from forge.data import HEAD_K, T_WORLD_HEADCAM
    from eval.offline import fit_policy
    from forge.data import load_agent_demos

    run = args.run or time.strftime("%Y%m%d-%H%M%S")
    root = ROOT / "runs" / "library" / run
    if root.exists():
        raise SystemExit(f"{root} exists")
    tasks = sorted({s.split("/")[0] for s in args.sources})
    ws = Workspace(root, tasks[0])
    for s in args.sources:
        src = ROOT / "runs" / "forge" / s
        dst = root / "sources" / s.replace("/", "__")
        shutil.copytree(src / "policy", dst, ignore=shutil.ignore_patterns("__pycache__", "params*"))
        if (src / "SUMMARY.md").exists():
            shutil.copy(src / "SUMMARY.md", dst / "SUMMARY.md")
    (root / "config.json").write_text(json.dumps(vars(args), indent=1))
    system = SYSTEM.format(K=HEAD_K.round(3).tolist(), T=T_WORLD_HEADCAM.round(4).tolist(), tasks=", ".join(tasks))
    brief = ("Sources:\n" + "\n".join(f"- sources/{s.replace('/', '__')}" for s in args.sources) +
             "\nStart by reading each source's SUMMARY.md and policy files.")
    agent = run_agent_openai if args.model in OPENAI_MODELS else run_agent
    res = agent(ws, system, brief, budget_usd=args.budget_usd, max_turns=args.max_turns, effort=args.effort,
                model=args.model, log_path=root / "transcript.jsonl")
    report = {"agent": res.__dict__, "checks": {}}

    lib = root / "lib" / "skilllib"
    ok = lib.is_dir() and (lib / "registry.json").exists() and (lib / "__init__.py").exists()
    if not ok:
        report["error"] = "agent did not produce lib/skilllib with __init__.py and registry.json"
    else:
        t = subprocess.run([sys.executable, "-m", "pytest", "-q", "lib/skilllib/tests"], cwd=root, env=_safe_env(),
                           capture_output=True, text=True, timeout=900)
        report["checks"]["unit_tests"] = {"passed": t.returncode == 0, "tail": t.stdout.strip().splitlines()[-3:]}
        ok = t.returncode == 0
        from sim.env import TabletopSim

        with TabletopSim(num_envs=args.check_episodes, episode_length_s=120.0) as s:
            for task in tasks:
                pol = root / "check" / task
                if not (pol / "policy.py").exists():
                    report["checks"][task] = {"error": "no recomposed policy"}
                    ok = False
                    continue
                shutil.rmtree(pol / "skilllib", ignore_errors=True)
                shutil.copytree(lib, pol / "skilllib", ignore=shutil.ignore_patterns("__pycache__", "tests"))
                try:
                    params = fit_policy(pol, load_agent_demos(task))
                    rs = {}
                    for cond in ("clean", "nudge", "drop"):
                        r = evaluate(pol, task, episodes=args.check_episodes, num_envs=args.check_episodes, sim=s,
                                     seed_base=VAL_SEED_BASE + 500, params_dir=params,
                                     perturb=() if cond == "clean" else (cond,))
                        rs[cond] = r["success_rate"]
                    report["checks"][task] = rs
                    ok &= min(rs.values()) >= 0.9
                except Exception as e:  # noqa: BLE001
                    report["checks"][task] = {"error": f"{type(e).__name__}: {e}"}
                    ok = False
    report["passed"] = bool(ok)
    if ok:
        out = ROOT / args.out
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(lib, out, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        report["installed_to"] = str(out)
    (root / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "agent"} | {"usage": res.usage, "stop": res.stop},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
