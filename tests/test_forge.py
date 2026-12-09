"""Agent loop + tools, driven by a scripted fake client (no API calls)."""

import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from forge.agent import run_agent
from forge.tools import Workspace

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "policies" / "reference" / "lift_red"
needs_demos = pytest.mark.skipif(not (ROOT / "data" / "agent" / "lift_red.hdf5").exists(), reason="no agent demos")


class Block(NS):
    def model_dump(self, exclude_none=True):
        return {k: v for k, v in vars(self).items() if v is not None}


def tool(name, i, **inp):
    return Block(type="tool_use", id=f"t{i}", name=name, input=inp)


class FakeStream:
    def __init__(self, resp):
        self.resp = resp

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.resp


class FakeClient:
    """Replays a fixed list of assistant turns and records each request."""

    def __init__(self, turns):
        self.turns, self.requests = list(turns), []
        self.beta = NS(messages=NS(stream=self._stream))

    def _stream(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})  # snapshot: the loop keeps appending
        content = self.turns.pop(0)
        stop = "tool_use" if any(b.type == "tool_use" for b in content) else "end_turn"
        usage = NS(input_tokens=1000, output_tokens=500, cache_creation_input_tokens=0, cache_read_input_tokens=0)
        return FakeStream(NS(content=content, stop_reason=stop, usage=usage, model="fake"))


@needs_demos
def test_agent_loop_end_to_end(tmp_path):
    ws = Workspace(tmp_path / "ws", "lift_red")
    turns = [
        [Block(type="text", text="Looking at the demos."), tool("describe_demos", 1)],
        [tool("view_frames", 2, demo="demo_0000", steps=[0, 30], camera="head"),
         tool("run_python", 3, code="import os; print('KEY' in ''.join(os.environ))")],
        [tool("write_file", 4, path="policy/fit.py", content=(REF / "fit.py").read_text()),
         tool("write_file", 5, path="policy/policy.py", content=(REF / "policy.py").read_text())],
        [tool("validate", 6)],
        [tool("read_file", 7, path="../../etc/passwd")],
        [tool("write_file", 8, path="policy/x.py")],  # missing content -> INVALID_INPUT
        [tool("finish", 9, summary="reference policy")],
    ]
    client = FakeClient(turns)
    os.environ["ANTHROPIC_API_KEY_TEST_SENTINEL"] = "x"
    res = run_agent(ws, "sys", "brief", budget_usd=100, client=client, log_path=tmp_path / "t.jsonl", verbose=False)
    assert res.finished and res.stop == "finished" and res.turns == 7
    # tool results are returned in the next request
    def results(req_idx):
        return {r["tool_use_id"]: r for r in client.requests[req_idx]["messages"][-1]["content"] if r.get("type") == "tool_result"}
    assert "demo_0000" in results(1)["t1"]["content"]
    imgs = [b for b in results(2)["t2"]["content"] if b["type"] == "image"]
    assert len(imgs) == 2
    assert "False" in results(2)["t3"]["content"]  # credentials stripped from the subprocess env
    v = results(4)["t6"]
    assert not v["is_error"] and "mean position error" in v["content"], v["content"]
    assert results(5)["t7"]["is_error"] and "escapes the workspace" in results(5)["t7"]["content"]
    assert "INVALID_INPUT" in results(6)["t8"]["content"]
    # request shape
    req = client.requests[0]
    assert req["model"] == "claude-opus-5-5" and req["thinking"]["type"] == "adaptive"
    assert req["fallbacks"] == "default" and all(t["eager_input_streaming"] for t in req["tools"])
    assert (tmp_path / "t.jsonl").read_text().count("\n") == 7
    del os.environ["ANTHROPIC_API_KEY_TEST_SENTINEL"]


def test_budget_stop(tmp_path):
    ws = Workspace(tmp_path / "ws", "lift_red")
    turns = [[tool("read_file", i, path="nothing.txt")] for i in range(10)]
    res = run_agent(ws, "sys", "brief", budget_usd=0.025, client=FakeClient(turns), verbose=False)
    # each fake turn costs 1000*4/1e6 + 500*20/1e6 = $0.014
    assert res.stop == "budget" and res.turns == 2 and not res.finished


def test_model_options_and_pricing(tmp_path):
    from forge.agent import Usage

    for model, has_fallback in [("claude-sonnet-5-5", True), ("claude-haiku-5-5", False)]:
        ws = Workspace(tmp_path / model, "lift_red")
        client = FakeClient([[tool("finish", 1, summary="x")]])
        run_agent(ws, "sys", "brief", budget_usd=10, model=model, client=client, verbose=False)
        req = client.requests[0]
        assert req["model"] == model and ("fallbacks" in req) == has_fallback
    # Haiku: short prompt at the base rate, long prompt (>100K) at the higher rate
    u = Usage(model="claude-haiku-5-5")
    u.add(NS(input_tokens=50_000, output_tokens=1_000, cache_creation_input_tokens=0, cache_read_input_tokens=0))
    assert abs(u.usd - (50_000 * 0.10 + 1_000 * 0.50) / 1e6) < 1e-12
    u2 = Usage(model="claude-haiku-5-5")
    u2.add(NS(input_tokens=10_000, output_tokens=1_000, cache_creation_input_tokens=0, cache_read_input_tokens=150_000))
    assert abs(u2.usd - (10_000 * 0.50 + 150_000 * 0.05 + 1_000 * 2.50) / 1e6) < 1e-12
    with pytest.raises(ValueError):
        run_agent(Workspace(tmp_path / "bad", "lift_red"), "s", "b", 1, model="gpt-x", client=FakeClient([]))


def test_dotenv_loader(tmp_path, monkeypatch):
    from forge.dotenv import load_dotenv

    f = tmp_path / ".env"
    f.write_text('# comment\nSF_TEST_A="quoted"\nexport SF_TEST_B=plain\nSF_TEST_C=from_file\n\n')
    monkeypatch.delenv("SF_TEST_A", raising=False)
    monkeypatch.delenv("SF_TEST_B", raising=False)
    monkeypatch.setenv("SF_TEST_C", "from_shell")  # the real environment wins
    assert sorted(load_dotenv(f)) == ["SF_TEST_A", "SF_TEST_B"]
    assert os.environ["SF_TEST_A"] == "quoted" and os.environ["SF_TEST_B"] == "plain"
    assert os.environ["SF_TEST_C"] == "from_shell"
    for k in ("SF_TEST_A", "SF_TEST_B"):
        monkeypatch.delenv(k)


def test_rollout_tool_only_with_sim_access(tmp_path):
    off = Workspace(tmp_path / "off", "lift_red")
    on = Workspace(tmp_path / "on", "lift_red", sim_access=True)
    assert "rollout" not in {t["name"] for t in off.tool_specs}
    assert "rollout" in {t["name"] for t in on.tool_specs}
    content, is_err = off.call("rollout", {"conditions": ["clean"]})
    assert is_err and "unknown tool" in content
    client = FakeClient([[tool("finish", 1, summary="x")]])
    run_agent(on, "sys", "brief", budget_usd=1, client=client, verbose=False)
    assert "rollout" in {t["name"] for t in client.requests[0]["tools"]}


def test_system_prompt_conditions():
    from forge.synthesize import system_prompt

    base, pert, sim = system_prompt(), system_prompt(("nudge", "drop")), system_prompt(("nudge",), sim=True)
    assert "no simulator access" in base and "Test conditions" not in base and "rollout tool" not in base
    assert "drop:" in pert and "rollout tool" not in pert
    assert "rollout tool" in sim and "drop:" not in sim and "no simulator access" not in sim


def test_phase5_tasks_registered():
    from demos.experts.cubes import PLANS, STAGES
    from sim.tasks import TASKS

    for t in ("lift_green", "stack_green_on_red", "place_red_beside_green"):
        assert t in TASKS and t in STAGES
    assert TASKS["lift_green"].obj == "green" and TASKS["stack_green_on_red"].other == "red"
    assert PLANS["place_red_beside_green"][0][2][0] == "beside"
    assert STAGES["lift_red"] == ["approach", "descend", "close", "lift", "done"]
    assert len(PLANS["swap_cubes"]) == 3 and STAGES["swap_cubes"][0] == "0:approach"
    assert TASKS["invert_stack"].init is not None


def test_fit_held_split_small():
    from forge.data import fit_held_split

    fit, held = fit_held_split(list(range(50)))
    assert len(held) == 10 and len(fit) == 40
    fit, held = fit_held_split(list(range(10)))
    assert len(held) == 2 and sorted(fit + held) == list(range(10))


def test_library_prompt_section(tmp_path):
    import json

    from forge.synthesize import system_prompt

    (tmp_path / "registry.json").write_text(json.dumps({"skills": [
        {"name": "find_cube", "signature": "(img, colour)", "summary": "locate a cube"}]}))
    p = system_prompt(("nudge",), True, "green", tmp_path)
    assert "find_cube(img, colour): locate a cube" in p and "green cube slides" in p
    assert "Skill library" not in system_prompt()


def test_workflow_section_is_opt_in():
    from forge.synthesize import system_prompt

    lib = ROOT / "skills" / "library_v1"
    base = system_prompt(("nudge", "drop"), True, "red", lib)
    assert "How to work" not in base
    w = system_prompt(("nudge", "drop"), True, "red", lib, workflow_turns=40)
    assert w.startswith(base[:500]) and "You have 40 turns" in w and "first policy by turn 10" in w
    assert "PickPlaceMachine" in w.split("How to work")[1]
    bare = system_prompt(("nudge",), True, "red", None, workflow_turns=40)
    assert "skilllib" not in bare.split("How to work")[1]  # no library, no library advice
