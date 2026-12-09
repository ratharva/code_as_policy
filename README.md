# SkillForge: robot policies written as code by a coding agent

A coding agent studies a few demonstrations of a robot arm and writes the control policy as a short Python program: classical vision to find the objects, then step-by-step task logic with checks and retries. The agent can test its policy in NVIDIA Isaac Sim and fix what fails, and working policies become a shared skill library that later tasks build on. It runs with API models (Claude, GPT) or a local open-weights model (Qwen4 Q3 via llama-server).

**Write-up with results and videos:** https://ratharva.github.io/code_as_policy/

Builds on [Pixel Code Policy](https://arxiv.org/abs/2611.40331).

## Setup

You need Linux, an NVIDIA GPU (developed on a 12 GB RTX 5070 Ti laptop), Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv "isaaclab[ovphysx,mimic,video]==3.0.0" \
  --extra-index-url https://pypi.nvidia.com --torch-backend cu130
```

The first run of a new scene compiles Warp kernels and is slow; later runs use the cache.

Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`. For a local model, set `LOCAL_LLM_BASE_URL` and `LOCAL_LLM_MODEL` instead. `.env` is git-ignored, and the agent's generated code runs with credentials removed from its environment.

## Run

Generate demonstrations and the agent's copy, which has the simulator's hidden state removed:

```bash
.venv/bin/python -m demos.generate --task lift_green --num 50 --num_envs 32 --seed 1000
.venv/bin/python -c "from forge.data import export_agent_demos; print(export_agent_demos('lift_green'))"
```

Let an agent write a policy, with the simulator and the skill library:

```bash
.venv/bin/python -m forge.synthesize --task lift_green \
  --model claude-sonnet-5-5 --budget_usd 1.8 \
  --perturb nudge,drop --sim \
  --library skills/library_v1 --num_demos 10 \
  --run my-first-run
```

- Drop `--sim` for offline checks only, as in Pixel Code Policy.
- Drop `--library` to start from scratch.
- For a local model, use `--model local-chat --workflow`.

Results land in `runs/forge/<task>/<run>/`: the agent's own `SUMMARY.md`, the `policy/` folder, `report.json` with test results, the full `transcript.jsonl`, and contact sheets of failed test episodes.

Tests: `.venv/bin/python -m pytest` (the slow simulator tests are skipped by default).

## Project page

```bash
.venv/bin/python scripts/site_data.py               # collect every run into site/assets/results.json
.venv/bin/python scripts/make_perception_figure.py  # redraw the "what the policy sees" figure
python3 -m http.server 8000 --directory site --bind 127.0.0.1
```

Pushing changes under `site/` to `main` redeploys the page through `.github/workflows/pages.yml`.

## Code

```text
sim/        Isaac Lab tabletop scene, tasks, test perturbations (nudge, drop)
demos/      Scripted experts, demonstration generation, HDF5 loader
forge/      The coding agent: synthesize.py (entry point), tools, agent loops for
            Anthropic / OpenAI / local chat models, promote.py (policies -> library)
eval/       Offline validation, rollouts, the agent's rollout tool
skills/     Shared skill library (library_v1: 50 skills with unit tests)
safety/     Action limits and workspace guard for generated code
scripts/    Batch launchers, result summaries, project-page data
site/       Project page
```
