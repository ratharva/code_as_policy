"""Chat Completions backend (local/LAN servers such as llama-server), driven by a fake client: no server needed."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from forge.agent_chat import TEXT_ONLY_NOTE, run_agent_chat, server_settings
from forge.agent_openai import run_agent_openai
from forge.tools import Workspace

ROOT = Path(__file__).resolve().parents[1]
needs_demos = pytest.mark.skipif(not (ROOT / "data" / "agent" / "lift_red.hdf5").exists(), reason="no agent demos")


class Msg(NS):
    def model_dump(self, exclude_none=True):
        d = {k: v for k, v in vars(self).items() if v is not None}
        if d.get("tool_calls"):
            d["tool_calls"] = [{"id": c.id, "function": vars(c.function)} for c in d["tool_calls"]]
        return d


def tc(i, name, args):
    return NS(id=f"c{i}", function=NS(name=name, arguments=args if isinstance(args, str) else json.dumps(args)))


def reply(*calls, content=None, finish="tool_calls"):
    return NS(choices=[NS(message=Msg(content=content, tool_calls=list(calls) or None), finish_reason=finish)],
              usage=NS(prompt_tokens=1000, completion_tokens=200), model="fake")


class FakeChat:
    def __init__(self, turns):
        self.turns, self.requests = list(turns), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append({**kw, "messages": [dict(m) for m in kw["messages"]]})
        return self.turns.pop(0)


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://test-server:8080/v1")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "qwen-test")
    monkeypatch.setenv("LOCAL_LLM_IMAGES", "1")


def test_settings_come_from_env(server, monkeypatch):
    s = server_settings()
    assert s["base_url"] == "http://test-server:8080/v1" and s["model"] == "qwen-test" and s["api_key"] == "none"
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "")
    with pytest.raises(SystemExit, match="LOCAL_LLM_BASE_URL"):
        server_settings()


@needs_demos
def test_chat_loop_end_to_end(tmp_path, server):
    ws = Workspace(tmp_path / "ws", "lift_red")
    client = FakeChat([
        reply(tc(1, "describe_demos", {})),
        reply(tc(2, "view_frames", {"demo": "demo_0000", "steps": [0], "camera": "head"})),
        reply(tc(3, "read_file", {"path": "../x"}), tc(4, "write_file", {"path": "a.py"}), tc(5, "validate", "{bad")),
        reply(content="thinking it over", finish="stop"),
        reply(tc(6, "finish", {"summary": "s"}), content="done"),
    ])
    # dispatched through the same entry point synthesize/promote use
    res = run_agent_openai(ws, "sys", "brief", budget_usd=1, model="local-chat", client=client,
                           log_path=tmp_path / "t.jsonl", verbose=False)
    assert res.finished and res.stop == "finished" and res.turns == 5 and res.usage["usd"] == 0
    first = client.requests[0]
    assert first["model"] == "qwen-test" and first["messages"][0] == {"role": "system", "content": "sys"}
    assert all(t["type"] == "function" and "parameters" in t["function"] for t in first["tools"])
    m2 = client.requests[2]["messages"]
    tool = [m for m in m2 if m["role"] == "tool"]
    assert tool[-1]["tool_call_id"] == "c2" and "image(s) follow" in tool[-1]["content"]
    imgs = [p for p in m2[-1]["content"] if p["type"] == "image_url"]
    assert m2[-1]["role"] == "user" and imgs and imgs[0]["image_url"]["url"].startswith("data:image/png;base64,")
    t3 = {m["tool_call_id"]: m["content"] for m in client.requests[3]["messages"] if m["role"] == "tool"}
    assert t3["c3"].startswith("ERROR:") and t3["c4"].startswith("INVALID_INPUT") and "not valid JSON" in t3["c5"]
    assert client.requests[4]["messages"][-1]["content"].startswith("Continue with the task")
    assert (tmp_path / "t.jsonl").read_text().count("\n") == 5


@needs_demos
def test_chat_text_only_mode(tmp_path, server, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_IMAGES", "0")
    ws = Workspace(tmp_path / "ws", "lift_red")
    client = FakeChat([reply(tc(1, "view_frames", {"demo": "demo_0000", "steps": [0], "camera": "head"})),
                       reply(tc(2, "finish", {"summary": "s"}))])
    run_agent_chat(ws, "sys", "brief", budget_usd=1, client=client, verbose=False)
    msgs = client.requests[1]["messages"]
    assert TEXT_ONLY_NOTE in msgs[-1]["content"] and not any(isinstance(m["content"], list) for m in msgs)


def test_chat_turn_limit(tmp_path, server):
    ws = Workspace(tmp_path / "ws", "lift_red")
    client = FakeChat([reply(tc(i, "read_file", {"path": "nothing.txt"})) for i in range(3)])
    res = run_agent_chat(ws, "sys", "brief", budget_usd=1, max_turns=3, client=client, verbose=False)
    assert res.stop == "max_turns" and res.turns == 3
