"""Tools the coding agent can call. Everything is confined to one workspace directory.

Generated code runs on this machine, so ``run_python`` and ``validate`` run it in a subprocess
with a timeout, the workspace as cwd, and an environment stripped of credentials.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from forge.data import load_agent_demos

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
MAX_OUT = 12_000
MAX_FRAMES = 8
SAFE_ENV_KEYS = ("PATH", "HOME", "LANG", "LC_ALL", "CUDA_VISIBLE_DEVICES", "TMPDIR", "SKILLFORGE_AGENT_DIR")


def _safe_env() -> dict:
    env = {k: os.environ[k] for k in SAFE_ENV_KEYS if k in os.environ}
    env["PYTHONPATH"] = str(ROOT)
    env["MPLBACKEND"] = "Agg"
    env["OMP_NUM_THREADS"] = "4"
    return env


def _truncate(s: str, n: int = MAX_OUT) -> str:
    if len(s) <= n:
        return s
    half = n // 2
    return s[:half] + f"\n... [{len(s) - n} characters truncated] ...\n" + s[-half:]


def _png_block(img: np.ndarray) -> dict:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.standard_b64encode(buf.getvalue()).decode()}}


TOOL_SPECS = [
    {
        "name": "describe_demos",
        "description": "Summarise the demonstrations for this task: count, lengths, gripper events, action and "
                       "state ranges, and which demos form the fixed fit / held-out split used by validate.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "view_frames",
        "description": f"Look at camera frames from one demonstration (at most {MAX_FRAMES} steps per call).",
        "input_schema": {
            "type": "object",
            "properties": {
                "demo": {"type": "string", "description": "Demo name, e.g. demo_0003"},
                "steps": {"type": "array", "items": {"type": "integer"}, "description": "Step indices"},
                "camera": {"type": "string", "enum": ["head", "wrist"]},
            },
            "required": ["demo", "steps", "camera"],
            "additionalProperties": False,
        },
    },
    {
        "name": "view_image",
        "description": "Look at a PNG/JPG image you saved inside the workspace (e.g. a debug plot or overlay).",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path relative to the workspace"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a text file inside the workspace. The policy lives in policy/policy.py "
                       "and policy/fit.py.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_file",
        "description": "Read a text file inside the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_python",
        "description": "Run a Python script with the project on PYTHONPATH and the workspace as the working "
                       "directory. Use it to analyse demos, test perception code and debug. Returns stdout/stderr.",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "timeout_s": {"type": "integer", "description": "Default 300, max 900"},
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
    {
        "name": "validate",
        "description": "Fit policy/fit.py on the fit split, then replay the held-out demos through policy/policy.py "
                       "and report action errors (overall, per demo and by episode tenth) and call latency.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "finish",
        "description": "Call once the policy is in its best state. Summarise the approach and its known weaknesses.",
        "input_schema": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
            "additionalProperties": False,
        },
    },
]


ROLLOUT_SPEC = {
    "name": "rollout",
    "description": "Fit policy/fit.py on all demos, then run policy/policy.py in the simulator on validation "
                   "episodes (not the test episodes) under the chosen conditions. Returns the success count per "
                   "condition and, for failures, the perturbation events, a trace of step:gripper/hand_z/cube_z "
                   "(cube_z, the height of the cube being picked, is a simulator diagnostic the policy cannot observe) and the path of a contact "
                   "sheet (12 head-camera frames) you can open with view_image. Takes about 1-3 minutes.",
    "input_schema": {
        "type": "object",
        "properties": {
            "conditions": {"type": "array", "items": {"type": "string", "enum": ["clean", "nudge", "drop"]},
                           "description": "Which conditions to run, e.g. [\"clean\", \"nudge\", \"drop\"]"},
            "episodes": {"type": "integer", "description": "Episodes per condition, 4-32 (default 16)"},
        },
        "required": ["conditions"],
        "additionalProperties": False,
    },
}


class Workspace:
    def __init__(self, root: Path, task: str, sim_access: bool = False):
        self.root = Path(root).resolve()
        self.task = task
        self.sim_access = sim_access
        self.rollouts: list[dict] = []
        (self.root / "policy").mkdir(parents=True, exist_ok=True)
        (self.root / "scratch").mkdir(exist_ok=True)
        self.n_runs = 0
        self.validations: list[dict] = []
        self.finished: str | None = None
        self._demos = None

    @property
    def tool_specs(self) -> list[dict]:
        return TOOL_SPECS + ([ROLLOUT_SPEC] if self.sim_access else [])

    # ---- helpers ----
    def _path(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if self.root not in p.parents and p != self.root:
            raise PermissionError(f"path escapes the workspace: {rel}")
        return p

    @property
    def demos(self):
        if self._demos is None:
            self._demos = {d.name: d for d in load_agent_demos(self.task)}
        return self._demos

    # ---- tools ----
    def describe_demos(self) -> str:
        from forge.data import fit_held_split

        ds = list(self.demos.values())
        fit, held = fit_held_split(ds)
        L = np.array([len(d) for d in ds])
        A = np.concatenate([d.actions for d in ds])
        P = np.concatenate([d.hand_pos for d in ds])
        ev = {}
        for d in ds:
            ev[" ".join(e for _, e in d.gripper_events)] = ev.get(" ".join(e for _, e in d.gripper_events), 0) + 1
        lines = [
            f"task: {self.task}",
            f"{len(ds)} demos at 15 Hz; length min/median/max {L.min()}/{int(np.median(L))}/{L.max()} steps",
            f"gripper command sequences: {ev}",
            f"action xyz min {A[:, :3].min(0).round(3).tolist()} max {A[:, :3].max(0).round(3).tolist()}",
            f"hand_pos xyz min {P.min(0).round(3).tolist()} max {P.max(0).round(3).tolist()}",
            f"fit split ({len(fit)}): {', '.join(d.name for d in fit)}",
            f"held-out split ({len(held)}): {', '.join(d.name for d in held)}",
            "per demo (name: length, gripper events [step:event]):",
        ]
        for d in ds:
            lines.append(f"  {d.name}: {len(d)}, " + ", ".join(f"{t}:{e}" for t, e in d.gripper_events))
        return "\n".join(lines)

    def view_frames(self, demo: str, steps: list[int], camera: str):
        d = self.demos.get(demo)
        if d is None:
            raise KeyError(f"no demo named {demo}")
        steps = [int(s) for s in steps][:MAX_FRAMES]
        out = []
        for s in steps:
            if not 0 <= s < len(d):
                out.append({"type": "text", "text": f"step {s} out of range (length {len(d)})"})
                continue
            img = d.head_rgb(s) if camera == "head" else d.wrist_rgb(s)
            out.append({"type": "text", "text": f"{demo} {camera} step {s}"})
            out.append(_png_block(img))
        return out

    def view_image(self, path: str):
        from PIL import Image

        img = Image.open(self._path(path)).convert("RGB")
        img.thumbnail((1280, 1280))
        return [{"type": "text", "text": path}, _png_block(np.asarray(img))]

    def write_file(self, path: str, content: str) -> str:
        p = self._path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"wrote {path} ({len(content)} chars)"

    def read_file(self, path: str) -> str:
        return _truncate(self._path(path).read_text(), 40_000)

    def run_python(self, code: str, timeout_s: int = 300) -> str:
        self.n_runs += 1
        script = self.root / "scratch" / f"run_{self.n_runs:03d}.py"
        script.write_text(code)
        timeout_s = max(5, min(int(timeout_s or 300), 900))
        try:
            r = subprocess.run([PYTHON, str(script)], cwd=self.root, env=_safe_env(), capture_output=True,
                               text=True, timeout=timeout_s)
            out = f"exit code {r.returncode}\n--- stdout ---\n{r.stdout}\n--- stderr ---\n{r.stderr}"
        except subprocess.TimeoutExpired as e:
            out = f"timed out after {timeout_s}s\n--- partial stdout ---\n{e.stdout or ''}"
        return _truncate(out)

    def validate(self) -> str:
        code = ("import json\nfrom eval.offline import validate\n"
                f"print(json.dumps(validate({str(self.root / 'policy')!r}, {self.task!r})))\n")
        try:
            r = subprocess.run([PYTHON, "-c", code], cwd=self.root, env=_safe_env(), capture_output=True,
                               text=True, timeout=900)
        except subprocess.TimeoutExpired:
            return "validate timed out after 900 s"
        try:
            res = json.loads(r.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            return _truncate(f"validate crashed (exit {r.returncode}):\n{r.stdout}\n{r.stderr}")
        self.validations.append(res)
        if "error" in res:
            return _truncate(res["error"])
        s = res["summary"]
        lines = [
            f"held-out demos: {res['n_held']} (fit on {res['n_fit']}, fit took {res.get('fit_seconds')} s)",
            f"mean position error {1000 * s['pos_err']:.1f} mm | orientation error {s['rot_err']:.1f} deg | "
            f"gripper agreement {100 * s['grip_acc']:.1f}%",
            f"latency {s['ms_per_call']:.2f} ms/call (max {s['max_ms_per_call']:.2f})",
            "position error by episode tenth (mm): " + " ".join(f"{1000 * v:.0f}" for v in s["pos_err_by_decile"]),
            "per demo: " + "; ".join(f"{p['demo']} {1000 * p['pos_err']:.0f}mm/{100 * p['grip_acc']:.0f}%"
                                     for p in res["per_demo"]),
            f"(validation #{len(self.validations)})",
        ]
        return "\n".join(lines)

    def rollout(self, conditions: list[str], episodes: int = 16) -> str:
        if not self.sim_access:
            raise PermissionError("simulator access is not enabled in this run")
        conds = [c for c in dict.fromkeys(conditions) if c in ("clean", "nudge", "drop")]
        if not conds:
            raise ValueError("choose conditions from clean, nudge, drop")
        episodes = max(4, min(int(episodes or 16), 32))
        try:
            r = subprocess.run([PYTHON, "-m", "eval.sim_tool", str(self.root), self.task, ",".join(conds),
                                str(episodes)], cwd=ROOT, env=_safe_env(), capture_output=True, text=True,
                               timeout=2400)  # includes waiting for a free GPU slot
        except subprocess.TimeoutExpired:
            return "rollout timed out after 2400 s"
        res = None
        for line in reversed(r.stdout.strip().splitlines()):
            if line.startswith("{"):
                try:
                    res = json.loads(line)
                    break
                except json.JSONDecodeError:
                    pass
        if res is None:
            return _truncate(f"rollout crashed (exit {r.returncode}):\n{r.stdout[-4000:]}\n{r.stderr[-6000:]}")
        self.rollouts.append(res)
        if "error" in res:
            return _truncate(res["error"])
        lines = [f"validation episodes (seed base {res['seed_base']}); trace format step:gripper/hand_z/cube_z"]
        for c, v in res["conditions"].items():
            lines.append(f"== {c}: success {v['success']}, policy errors {v['errors']}, "
                         f"{(v['ms_per_call'] or 0):.2f} ms/call")
            for f in v["failures"]:
                lines.append(f"  FAIL {f['episode']} perturbations={json.dumps(f['perturbations'])} "
                             f"final_cube_pos={f['final_cube_pos']}")
                if f["error"]:
                    lines.append("    exception: " + f["error"].strip().splitlines()[-1])
                lines.append(f"    trace: {f['trace']}")
                lines.append(f"    contact sheet: {f['contact_sheet']}")
            if v["more_failures"]:
                lines.append(f"  ... and {v['more_failures']} more failures")
        lines.append(f"(rollout #{len(self.rollouts)})")
        return _truncate("\n".join(lines))

    def finish(self, summary: str) -> str:
        self.finished = summary
        (self.root / "SUMMARY.md").write_text(summary)
        return "recorded"

    def call(self, name: str, args: dict):
        """Run a tool. Returns (content, is_error); content is a string or a list of content blocks."""
        fn = getattr(self, name, None)
        if name not in {t["name"] for t in self.tool_specs} or fn is None:
            return f"unknown tool {name}", True
        try:
            return fn(**args), False
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {e}", True
