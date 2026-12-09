"""OpenAI backend of the agent loop, driven by a scripted fake client (no API calls)."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from forge.agent_openai import OpenAIUsage, run_agent_openai
from forge.tools import Workspace

ROOT = Path(__file__).resolve().parents[1]
needs_demos = pytest.mark.skipif(not (ROOT / "data" / "agent" / "lift_red.hdf5").exists(), reason="no agent demos")


class Item(NS):
    def model_dump(self, exclude_none=True):  # recursive, like the SDK's pydantic models
        def conv(v):
            if isinstance(v, Item):
                return v.model_dump()
            if isinstance(v, list):
                return [conv(x) for x in v]
            return v
        return {k: conv(v) for k, v in vars(self).items() if v is not None}


def call(name, i, args):
    return Item(type="function_call", call_id=f"c{i}", name=name, arguments=args if isinstance(args, str) else json.dumps(args))


def usage(inp=1000, out=500, cached=0):
    return NS(input_tokens=inp, output_tokens=out, input_tokens_details=NS(cached_tokens=cached, cache_write_tokens=0))


class FakeOpenAI:
    def __init__(self, turns):
        self.turns, self.requests = list(turns), []
        self.responses = NS(create=self._create)

    def _create(self, **kw):
        self.requests.append({**kw, "input": list(kw["input"])})
        out = self.turns.pop(0)
        return NS(output=out, status="completed", usage=usage(), model="fake")


@needs_demos
def test_openai_loop_end_to_end(tmp_path):
    ws = Workspace(tmp_path / "ws", "lift_red")
    turns = [
        [Item(type="reasoning", id="r1", encrypted_content="xyz", summary=[]), call("describe_demos", 1, {})],
        [call("view_frames", 2, {"demo": "demo_0000", "steps": [0], "camera": "head"})],
        [call("read_file", 3, {"path": "../x"}), call("write_file", 4, {"path": "a.py"}), call("validate", 5, "{bad json")],
        [Item(type="message", content=[Item(type="output_text", text="done")]), call("finish", 6, {"summary": "s"})],
    ]
    client = FakeOpenAI(turns)
    res = run_agent_openai(ws, "sys", "brief", budget_usd=100, client=client, log_path=tmp_path / "t.jsonl",
                           verbose=False)
    assert res.finished and res.stop == "finished" and res.turns == 4
    req = client.requests[0]
    assert req["model"] == "gpt-6.2-astra" and req["store"] is False and req["instructions"] == "sys"
    assert req["reasoning"]["effort"] == "high" and "reasoning.encrypted_content" in req["include"]
    assert {t["name"] for t in req["tools"]} >= {"describe_demos", "validate", "finish"}
    assert all(t["type"] == "function" for t in req["tools"])

    def outputs(k):
        return {i["call_id"]: i["output"] for i in client.requests[k]["input"] if i.get("type") == "function_call_output"}
    # reasoning item is passed back unchanged
    assert any(i.get("type") == "reasoning" and i.get("encrypted_content") == "xyz" for i in client.requests[1]["input"])
    assert "demo_0000" in outputs(1)["c1"]
    img = [b for b in outputs(2)["c2"] if b["type"] == "input_image"]
    assert len(img) == 1 and img[0]["image_url"].startswith("data:image/png;base64,")
    o = outputs(3)
    assert o["c3"].startswith("ERROR:") and "escapes the workspace" in o["c3"]
    assert o["c4"].startswith("INVALID_INPUT") and "not valid JSON" in o["c5"]
    assert (tmp_path / "t.jsonl").read_text().count("\n") == 4


def test_openai_budget_and_pricing(tmp_path):
    ws = Workspace(tmp_path / "ws", "lift_red")
    turns = [[call("read_file", i, {"path": "nothing.txt"})] for i in range(10)]
    res = run_agent_openai(ws, "s", "b", budget_usd=0.05, client=FakeOpenAI(turns), verbose=False)
    # each fake turn: 1000*8/1e6 + 500*40/1e6 = $0.028
    assert res.stop == "budget" and res.turns == 2
    u = OpenAIUsage("gpt-6.2-astra")
    u.add(usage(inp=100_000, out=1000, cached=80_000))
    assert abs(u.usd - (20_000 * 8 + 80_000 * 0.40 + 1000 * 40) / 1e6) < 1e-12
    u2 = OpenAIUsage("gpt-6.2-astra")
    u2.add(usage(inp=300_000, out=1000, cached=200_000))  # >272K: long-context rate for the whole request
    assert abs(u2.usd - (100_000 * 16 + 200_000 * 0.80 + 1000 * 60) / 1e6) < 1e-12


def test_gpu_slots(tmp_path, monkeypatch):
    import sim.env as E

    monkeypatch.setattr(E, "LOCK_DIR", tmp_path)
    monkeypatch.setattr(E, "GPU_SLOTS", 2)
    with E.gpu_slot() as a, E.gpu_slot() as b:
        assert {a, b} == {0, 1}
    with E.gpu_slot() as c:
        assert c == 0  # released
