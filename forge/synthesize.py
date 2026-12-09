"""Phases 3-4: a coding agent writes a pure-code visuomotor policy from demonstrations.

Default (Phase 3, Pixel Code Policy setting): the agent sees only demos (RGB, robot state, actions)
and validates offline against held-out demos. It never touches the simulator.
--sim (Phase 4): the agent also gets a ``rollout`` tool that runs its policy in the simulator on
validation seeds and returns failures: sim-in-the-loop repair.
--perturb: the test includes mid-episode perturbations (sim/perturb.py); both settings are told
about them, so the only difference between the settings is simulator access.

After the agent finishes, this script refits the policy on all demos and measures success in the
simulator on test seeds, once per condition (clean plus each perturbation).

    .venv/bin/python -m forge.synthesize --task lift_red --budget_usd 10
    .venv/bin/python -m forge.synthesize --task lift_red --budget_usd 2 --perturb nudge,drop --sim
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from forge.contract import EXEC_STEPS, HORIZON
from forge.data import HEAD_K, T_WORLD_HEADCAM
from forge.tools import ROOT, Workspace
from sim.tasks import TASKS

SYSTEM_TEMPLATE = """You write robot control policies as plain Python code. You are working on one manipulation \
task in a simulated tabletop scene, and you have demonstrations from an expert. Your job is to produce a \
policy that performs the task from camera images and robot state alone.

The deployed policy must not use neural networks: use classical computer vision (numpy, OpenCV, scipy), \
geometry, fitted numerical parameters and task logic. It must run in under 19 ms per call on a CPU.

Scene: a Franka Panda arm on a table, a red cube and a green cube (4.5 cm). Cube positions and \
orientations vary between episodes. Lighting and camera poses are fixed.

The policy interface (read carefully; the evaluators enforce it):
- policy/policy.py defines `class Policy` with `__init__(self, params_dir: str)`, `reset(self)` and \
`predict(self, obs) -> np.ndarray` returning an action chunk of shape (H, 8), 1 <= H <= {HORIZON}.
- policy/fit.py defines `fit(demos, out_dir)`, which fits your numerical parameters from a list of \
demos and saves them under out_dir. Policy loads them from params_dir. Nothing else carries over.
- Both files may import from the project (on PYTHONPATH) and from helper modules you put in policy/.
- obs keys: head_rgb and wrist_rgb (uint8, 240x320x3), hand_pos (3,), hand_quat (4,, w x y z), \
gripper (float, opening 0..1, 1 = open), joint_pos (9,).
- Each action row is [x, y, z, qw, qx, qy, qz, g]: the target pose of the point between the fingertips \
(0.107 m beyond the hand frame along its z axis), in the robot base frame (metres; x away from the robot, \
z up, table surface at z = 0). g > 0.5 opens the gripper, otherwise it closes. A gripper pointing straight \
down has orientation (0, 1, 0, 0).
- Control runs at 15 Hz. At run time predict is called every {EXEC_STEPS} steps and the first {EXEC_STEPS} rows \
are executed. A safety layer limits each step to 5 cm and clamps targets to the workspace. The arm \
tracks targets with some lag, so the measured hand pose trails the commands.

Head camera calibration (pinhole, no distortion; optical frame: +z forward, +x right, +y down):
K = {K}
T_world_from_camera = {T}
The wrist camera is rigidly mounted on the hand and looks along the fingers.

Data: `from forge.data import load_agent_demos` returns the demos (each has .head_rgb(t), .wrist_rgb(t), \
.obs(t), .hand_pos, .hand_quat, .gripper, .joint_pos, .actions, .gripper_events). The observation at step t is \
paired with the action issued at step t. Load demos only this way.
Helpers you may use or ignore: skills.move.primitives (RidgeRegressor, DemoBlender, rigid_retarget, \
pose_to_mat) and skills.plan.stages (StageMachine, Stage).

Validation: the validate tool fits on a fixed fit split and replays the held-out demos through your \
policy, comparing each predicted chunk with the demo's next actions. {feedback_note} Lower error means behaviour closer to the expert's, including timing. Your policy will \
afterwards be refitted on all demos and tested on new episodes.

{perturb_section}{sim_section}Work in the workspace: inspect the demos, look at frames, prototype and check perception with run_python, \
write the two policy files, validate, and iterate. When the policy is in its best state, call finish with a \
short summary of the approach and its known weaknesses."""

PERTURB_TEXT = {
    "nudge": "nudge: once, before the grasp (somewhere in steps 8-20), the {obj} cube slides 4-8 cm across the "
             "table and turns 20-45 degrees.{nudge_extra}",
    "drop": "drop: the first time the {obj} cube is lifted off the table, it slips out of the gripper and lands "
            "upright on the table 7-10 cm away; the fingers close on nothing.",
}

NUDGE_STACKED = (" Here the cube starts on top of the other cube, so the nudge knocks it off onto the table; it is "
                 "skipped if the cube is already in the hand or has moved.")

SIM_SECTION = """Simulator access: the rollout tool runs your policy in the simulator on validation episodes (separate \
from the final test episodes) under the clean condition and any perturbation, and reports which episodes failed \
with a trace and a contact sheet of camera frames you can view. Use it to find and fix failures the offline \
validation cannot show. Each call takes a minute or more, so batch your changes between calls.

"""

LIBRARY_SECTION = """Skill library: policy/skilllib/ is a package of tested, reusable skills taken from policies that \
solved earlier tasks in this scene. policy/ is on the import path when policy.py and fit.py are loaded, so import \
skills at the top of those files with `from skilllib import ...`. Use, adapt or ignore them as you see fit. If you \
change a skill, keep its tests in policy/skilllib/tests passing (run them with run_python and pytest). Read \
policy/skilllib/README.md first. Registry:
{registry}

"""


# Optional (--workflow): the working order the Sonnet and Astra runs followed, written out for models that do not
# find it themselves. The paid runs wrote a first policy by about their 7th (Sonnet) to 13th (Astra) tool call,
# tested it at once on 8 then 24 episodes, and finished; the failed local-model runs explored for 40-50 turns,
# chased offline error without a rollout, or broke a tool call with one very long write_file.
WORKFLOW_SECTION = """How to work: this order solved these tasks fastest in earlier runs. You have {max_turns} turns, and \
each of your responses that calls tools uses one.
1. Orient, in about {t_orient} turns. Call describe_demos{lib_read}. Look at one or two demos (gripper events and a \
few action rows) to see the task's sequence of grasps and placements. Do not survey every file or print whole demos.
2. Write a complete first policy by turn {t_first}.{lib_build} Keep policy.py short, under about 100 lines. If there \
is nothing to fit, fit.py can just save empty params. A rough policy that runs is worth more than a perfect plan.
3. Test it in the simulator straight away: call rollout with every condition and 8 episodes. Offline validation \
error is not what is scored: a policy can be centimetres off the demos and still succeed every time. Use validate \
only to check that fit and predict run without errors.
4. Repair from failures. When a rollout reports failures, read the trace and view the contact sheet of one failed \
episode. Name the stage that went wrong (perception, grasp, carry, place, or recovery from the nudge or drop), make \
one targeted change, and roll out again. If the same kind of fix fails twice, try a different idea.
5. Confirm and finish. When every condition passes on 8 episodes, roll out 24. If that passes, call finish at once: \
stop polishing once it passes.
Rules: keep every tool output short (slice files and arrays, print summaries rather than raw data), because the \
whole conversation has to fit in the context window. Write each file in one write_file call and keep it under about \
150 lines; put helpers in their own file in policy/ so each call's arguments stay valid JSON. Do not repeat a check \
whose result you already have.

"""

LIB_READ = (", read policy/skilllib/README.md, then read only the library module(s) whose skills fit this task "
            "(for pick-and-place tasks, stages.py with PickPlaceMachine, Task and PlaceTarget)")
LIB_BUILD = (" Build it from library skills: a pick-and-place task is usually a short list of Task(...) steps handed "
             "to PickPlaceMachine, with detect_cube for perception, and a single grasp-and-lift can use "
             "GraspController.")


def workflow_section(max_turns: int, library: bool) -> str:
    return WORKFLOW_SECTION.format(max_turns=max_turns, t_orient=max(4, round(0.15 * max_turns)),
                                   t_first=max(8, round(0.25 * max_turns)), lib_read=LIB_READ if library else "",
                                   lib_build=LIB_BUILD if library else "")


def library_summary(lib_dir: Path) -> str:
    reg = json.loads((Path(lib_dir) / "registry.json").read_text())
    return "\n".join(f"- {s['name']}{s.get('signature', '')}: {s['summary']}" for s in reg["skills"])


def system_prompt(perturb: tuple = (), sim: bool = False, obj: str = "red", library: Path | None = None,
                  stacked_start: bool = False, workflow_turns: int | None = None) -> str:
    ps = ""
    if perturb:
        ps = ("Test conditions: the final test runs the policy on the clean task and, separately, under each of these "
              "perturbations, which never occur in the demos:\n" +
              "\n".join(f"- {PERTURB_TEXT[k].format(obj=obj, nudge_extra=NUDGE_STACKED if stacked_start else '')}"
                        for k in perturb) +
              "\nThe policy is scored on all conditions, so it must notice what happened and recover.\n\n")
    return SYSTEM_TEMPLATE.format(HORIZON=HORIZON, EXEC_STEPS=EXEC_STEPS, K=HEAD_K.round(3).tolist(),
                                  T=T_WORLD_HEADCAM.round(4).tolist(), perturb_section=ps,
                                  feedback_note=("Offline validation is one source of feedback; see Simulator access "
                                                 "below." if sim else "It is your only feedback: there is no "
                                                 "simulator access."),
                                  sim_section=(SIM_SECTION if sim else "") +
                                  (LIBRARY_SECTION.format(registry=library_summary(library)) if library else "") +
                                  (workflow_section(workflow_turns, library is not None) if workflow_turns else ""))


SYSTEM = system_prompt()


def brief_for(task_name: str) -> str:
    t = TASKS[task_name]
    return (f"Task: {t.instruction}.\nTask id: {t.name}. Episodes are limited to {t.max_steps} steps.\n"
            "Start by calling describe_demos.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--budget_usd", type=float, required=True)
    ap.add_argument("--max_turns", type=int, default=80)
    ap.add_argument("--model", default="claude-opus-5-5",
                    choices=["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "gpt-6.2-astra",
                             "qwen3.5-local", "local-chat"])
    ap.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"],
                    help="default: high (all models)")
    ap.add_argument("--episodes", type=int, default=100, help="test rollouts after the agent finishes")
    ap.add_argument("--run", default=None, help="run name (default: timestamp)")
    ap.add_argument("--perturb", default="", help="test perturbations, comma-separated: nudge,drop")
    ap.add_argument("--sim", action="store_true", help="give the agent the rollout tool (Phase 4 repair)")
    ap.add_argument("--num_demos", type=int, default=None, help="use only the first N demos (default: all 50)")
    ap.add_argument("--library", default=None, help="skill library dir to give the agent (Phase 5)")
    ap.add_argument("--workflow", action="store_true",
                    help="add the step-by-step working method to the system prompt (needs --sim; for local models)")
    args = ap.parse_args()
    if args.workflow and not args.sim:
        raise SystemExit("--workflow describes the rollout loop, so it needs --sim")

    from eval.offline import fit_policy, validate
    from eval.rollout import evaluate
    from forge.agent import MODELS, run_agent
    from forge.agent_openai import OPENAI_MODELS, run_agent_openai
    from forge.data import load_agent_demos

    run = args.run or time.strftime("%Y%m%d-%H%M%S")
    root = ROOT / "runs" / "forge" / args.task / run
    if root.exists():
        raise SystemExit(f"{root} exists; pick another --run")
    perturb = tuple(k for k in args.perturb.split(",") if k)
    bad = set(perturb) - set(PERTURB_TEXT)
    if bad:
        raise SystemExit(f"unknown perturbation(s): {sorted(bad)}")
    import os

    from forge.data import export_demo_subset

    if args.num_demos:
        # the agent, its scripts, validation, rollouts and the final refit all see only this subset
        os.environ["SKILLFORGE_AGENT_DIR"] = str(export_demo_subset(args.task, args.num_demos, root / "demos").parent)
    ws = Workspace(root, args.task, sim_access=args.sim)
    library = Path(args.library).resolve() if args.library else None
    if library:
        shutil.copytree(library, root / "policy" / "skilllib", ignore=shutil.ignore_patterns("__pycache__"))
    mode = "sim-in-the-loop repair" if args.sim else "offline-only (PCP)"
    is_openai = args.model in OPENAI_MODELS
    effort = args.effort or (OPENAI_MODELS if is_openai else MODELS)[args.model]["default_effort"]
    (root / "config.json").write_text(json.dumps(vars(args) | {"mode": mode, "effort": effort}, indent=1))

    print(f"workspace: {root}")
    agent = run_agent_openai if is_openai else run_agent
    res = agent(ws, system_prompt(perturb, args.sim, TASKS[args.task].obj, library,
                                     stacked_start=TASKS[args.task].init is not None,
                                     workflow_turns=args.max_turns if args.workflow else None),
                brief_for(args.task), budget_usd=args.budget_usd,
                max_turns=args.max_turns, effort=effort, model=args.model, log_path=root / "transcript.jsonl")
    report = {"agent": res.__dict__}
    pol = root / "policy"
    if not (pol / "policy.py").exists() or not (pol / "fit.py").exists():
        report["error"] = "agent did not produce policy/policy.py and policy/fit.py"
    else:
        report["final_validation"] = {k: v for k, v in validate(pol, args.task).items() if k != "per_demo"}
        try:
            fit_policy(pol, load_agent_demos(args.task))
            from sim.env import TabletopSim

            report["test"] = {}
            with TabletopSim(num_envs=32, episode_length_s=120.0) as s:
                for cond in ("clean",) + perturb:
                    r = evaluate(pol, args.task, episodes=args.episodes, num_envs=32, sim=s,
                                 perturb=() if cond == "clean" else (cond,),
                                 save_failures=root / "test_failures" / cond)
                    report["test"][cond] = {k: v for k, v in r.items() if k != "per_episode"}
                    (root / f"test_episodes_{cond}.json").write_text(json.dumps(r["per_episode"], indent=1))
                    print(f"test {cond}: {r['success_rate']:.2f}", flush=True)
        except Exception as e:  # noqa: BLE001
            report["error"] = f"final fit/test failed: {type(e).__name__}: {e}"
    for d in ("params_val", "params_sim"):
        shutil.rmtree(pol / d, ignore_errors=True)
    (root / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in report if k != "agent"} | {"usage": res.usage, "stop": res.stop},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
