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
    lines = [json.loads(l) for l in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert lines[0] == {"settings": {"sampling": {}, "turn_notes": False, "loop_nudge": False}}
    assert sum("turn" in l for l in lines) == 5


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


class StubWS:
    """Just enough Workspace for the guard tests: validate always returns the same text, rollout can be counted."""

    def __init__(self, sim=True):
        names = ["validate", "read_file", "finish"] + (["rollout"] if sim else [])
        self.tool_specs = [{"name": n, "description": n, "input_schema": {"type": "object", "properties": {}}}
                           for n in names]
        self.finished, self.rollouts, self.validations = None, [], []

    def call(self, name, args):
        if name == "finish":
            self.finished = "done"
        if name == "rollout":
            self.rollouts.append({})
        return ("mean error 12.0 mm" if name == "validate" else "ok"), False


def user_texts(req):
    return [m["content"] for m in req["messages"] if m["role"] == "user" and isinstance(m["content"], str)]


def test_guards_off_by_default(server):
    client = FakeChat([reply(tc(i, "validate", {})) for i in range(12)])
    run_agent_chat(StubWS(), "sys", "brief", budget_usd=1, max_turns=12, client=client, verbose=False)
    last = client.requests[-1]
    assert not {"temperature", "top_p", "presence_penalty", "extra_body"} & set(last)
    assert not any("[turn " in (m["content"] or "") for m in last["messages"] if m["role"] == "tool")
    assert user_texts(last) == ["brief"]


def test_sampling_settings_sent(server, monkeypatch):
    for k, v in (("TEMPERATURE", "0.6"), ("TOP_P", "0.95"), ("TOP_K", "20"), ("PRESENCE_PENALTY", "0.5")):
        monkeypatch.setenv(f"LOCAL_LLM_{k}", v)
    client = FakeChat([reply(tc(1, "finish", {}))])
    run_agent_chat(StubWS(), "sys", "brief", budget_usd=1, client=client, verbose=False)
    r = client.requests[0]
    assert r["temperature"] == 0.6 and r["top_p"] == 0.95 and r["presence_penalty"] == 0.5
    assert r["extra_body"] == {"top_k": 20}


def test_turn_notes_and_wrap_up(server, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_TURN_NOTES", "1")
    client = FakeChat([reply(tc(i, "read_file", {})) for i in range(10)])
    run_agent_chat(StubWS(), "sys", "brief", budget_usd=1, max_turns=10, client=client, verbose=False)
    tools = [m["content"] for m in client.requests[3]["messages"] if m["role"] == "tool"]
    assert tools[-1].endswith("[turn 3 of 10]")
    texts = [user_texts(r) for r in client.requests]
    assert not any(t.startswith("Turns nearly") for t in texts[7])  # turn 8 is the first at 85% of 10...
    assert any(t.startswith("Turns nearly") for t in texts[8])
    assert sum(t.startswith("Turns nearly used up") for t in texts[-1]) == 1  # ...and it is sent once


def test_loop_nudges(server, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_LOOP_NUDGE", "1")
    client = FakeChat([reply(tc(i, "validate", {})) for i in range(12)])
    run_agent_chat(StubWS(), "sys", "brief", budget_usd=1, max_turns=12, client=client, verbose=False)
    last = user_texts(client.requests[-1])
    assert sum(t.startswith("validate returned exactly the same") for t in last) == 2  # capped at two
    assert sum(t.startswith("Reminder: you have not run") for t in last) == 1
    # no rollout tool (offline runs): no simulator reminder
    client = FakeChat([reply(tc(i, "read_file", {})) for i in range(12)])
    run_agent_chat(StubWS(sim=False), "sys", "brief", budget_usd=1, max_turns=12, client=client, verbose=False)
    assert user_texts(client.requests[-1]) == ["brief"]


def test_rollout_cancels_reminder(server, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_LOOP_NUDGE", "1")
    client = FakeChat([reply(tc(0, "rollout", {}))] + [reply(tc(i, "read_file", {})) for i in range(1, 12)])
    run_agent_chat(StubWS(), "sys", "brief", budget_usd=1, max_turns=12, client=client, verbose=False)
    assert user_texts(client.requests[-1]) == ["brief"]


class FlakyChat(FakeChat):
    """Answers 500 'Failed to parse tool call' a set number of times before each real reply."""

    def __init__(self, turns, failures):
        super().__init__(turns)
        self.failures = failures

    def _create(self, **kw):
        if self.failures:
            self.failures -= 1
            raise RuntimeError("Error code: 500 - Failed to parse tool call arguments as JSON: parse error")
        return super()._create(**kw)


def test_malformed_tool_call_is_retried(server):
    client = FlakyChat([reply(tc(1, "finish", {}))], failures=2)
    res = run_agent_chat(StubWS(), "sys", "brief", budget_usd=1, client=client, verbose=False)
    assert res.stop == "finished"
    with pytest.raises(RuntimeError, match="Failed to parse"):  # past the limit it still fails loudly
        run_agent_chat(StubWS(), "sys", "brief", budget_usd=1, verbose=False,
                       client=FlakyChat([reply(tc(1, "finish", {}))], failures=4))
