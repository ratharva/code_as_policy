"""The same coding-agent loop as forge/agent.py, for OpenAI models through the Responses API.

Everything the agent sees is identical to the Claude runs: system prompt, brief, tools (converted to
function tools), tool outputs (images included), budget warning and stopping rules. Requests are
stateless (store=False); reasoning items are passed back each turn with their encrypted content.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from forge.agent import RunResult, _validate_input
from forge.dotenv import load_dotenv
from forge.tools import Workspace

# $ per million tokens (OpenAI Standard tier, checked 2026-12-02). A request whose input exceeds
# long_threshold is billed at price_long for the whole request.
OPENAI_MODELS = {
    "gpt-6.2-astra": {
        "price": {"input": 8.00, "cache_write": 10.00, "cache_read": 0.40, "output": 40.00},
        "price_long": {"input": 16.00, "cache_write": 20.00, "cache_read": 0.80, "output": 60.00},
        "long_threshold": 272_000,
        "default_effort": "high",
    },
    # Local Qwen 3.5 (35B-A3B, Q3_K_S GGUF) served by Ollama's OpenAI-compatible Responses API. Costs $0, so the
    # dollar budget never stops a run: --max_turns does. "skillforge-qwen" is the Ollama model with num_ctx raised
    # (see scripts/make_qwen_model.sh).
    "qwen3.5-local": {
        "price": {"input": 0.0, "cache_write": 0.0, "cache_read": 0.0, "output": 0.0},
        "price_long": {"input": 0.0, "cache_write": 0.0, "cache_read": 0.0, "output": 0.0},
        "long_threshold": 10**12,
        "default_effort": "high",
        "base_url": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "served_model": "skillforge-qwen",
    },
    # Any OpenAI-compatible Chat Completions server (llama-server, e.g. Qwen on another PC). Address, model name
    # and key come from LOCAL_LLM_* in .env; see forge/agent_chat.py. $0, so --max_turns stops the run.
    "local-chat": {
        "price": {"input": 0.0, "cache_write": 0.0, "cache_read": 0.0, "output": 0.0},
        "price_long": {"input": 0.0, "cache_write": 0.0, "cache_read": 0.0, "output": 0.0},
        "long_threshold": 10**12,
        "default_effort": "high",
        "chat": True,
    },
}


class OpenAIUsage:
    def __init__(self, model: str):
        self.model = model
        self.input = self.cache_write = self.cache_read = self.output = self.requests = 0
        self.usd = 0.0

    def add(self, u):
        d = getattr(u, "input_tokens_details", None)
        cached = getattr(d, "cached_tokens", 0) or 0
        written = getattr(d, "cache_write_tokens", 0) or 0
        n = {"input": max(0, (u.input_tokens or 0) - cached - written), "cache_write": written,
             "cache_read": cached, "output": u.output_tokens or 0}
        cfg = OPENAI_MODELS[self.model]
        price = cfg["price_long"] if (u.input_tokens or 0) > cfg["long_threshold"] else cfg["price"]
        self.usd += sum(n[k] * price[k] for k in n) / 1e6
        for k, v in n.items():
            setattr(self, k, getattr(self, k) + v)
        self.requests += 1

    def as_dict(self):
        return {"model": self.model, "input": self.input, "cache_write": self.cache_write,
                "cache_read": self.cache_read, "output": self.output, "requests": self.requests,
                "usd": round(self.usd, 4)}


def _tool_to_function(spec: dict) -> dict:
    return {"type": "function", "name": spec["name"], "description": spec["description"],
            "parameters": spec["input_schema"], "strict": False}


def _output_to_openai(content, is_error: bool):
    """Workspace tool output (str or Claude-style blocks) -> function_call_output.output."""
    if isinstance(content, str):
        return ("ERROR: " if is_error else "") + content
    out = []
    for b in content:
        if b["type"] == "text":
            out.append({"type": "input_text", "text": b["text"]})
        elif b["type"] == "image":
            src = b["source"]
            out.append({"type": "input_image", "detail": "auto",
                        "image_url": f"data:{src['media_type']};base64,{src['data']}"})
    return out


def _dump(item) -> dict:
    return item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else dict(item)


def run_agent_openai(ws: Workspace, system: str, brief: str, budget_usd: float, max_turns: int = 80,
                     effort: str | None = None, model: str = "gpt-6.2-astra", client=None,
                     log_path: Path | None = None, verbose: bool = True) -> RunResult:
    if model not in OPENAI_MODELS:
        raise ValueError(f"unknown model {model}; choose from {sorted(OPENAI_MODELS)}")
    cfg = OPENAI_MODELS[model]
    if cfg.get("chat"):
        from forge.agent_chat import run_agent_chat

        return run_agent_chat(ws, system, brief, budget_usd, max_turns=max_turns, effort=effort, model=model,
                              client=client, log_path=log_path, verbose=verbose)
    effort = effort or cfg["default_effort"]
    local = "base_url" in cfg
    if client is None and local:
        import openai

        client = openai.OpenAI(base_url=cfg["base_url"], api_key="ollama", timeout=3600)
    if client is None:
        load_dotenv()
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set: add it to .env in the project root.")
        import openai

        client = openai.OpenAI(timeout=1800)
    tools = [_tool_to_function(t) for t in ws.tool_specs]
    specs = {t["name"]: t for t in ws.tool_specs}
    items: list = [{"role": "user", "content": brief}]
    usage = OpenAIUsage(model)
    log = open(log_path, "a") if log_path else None
    t0 = time.time()
    warned = False
    stop = "max_turns"
    cache_key = f"skillforge-{ws.root.name}-{ws.task}"

    def note(msg):
        if verbose:
            print(msg, flush=True)

    for turn in range(1, max_turns + 1):
        if local:  # Ollama: no encrypted reasoning or prompt-cache key; it keeps its own KV cache
            resp = client.responses.create(
                model=cfg["served_model"], instructions=system, input=items, tools=tools, store=False,
                reasoning={"effort": effort}, max_output_tokens=32000,
            )
        else:
            resp = client.responses.create(
                model=model, instructions=system, input=items, tools=tools, store=False,
                include=["reasoning.encrypted_content"], reasoning={"effort": effort, "summary": "auto"},
                max_output_tokens=64000, prompt_cache_key=cache_key,
            )
        usage.add(resp.usage)
        out = [_dump(i) for i in resp.output]
        if log:
            log.write(json.dumps({"turn": turn, "status": resp.status, "model": resp.model,
                                  "usage": usage.as_dict(), "content": out}) + "\n")
            log.flush()
        calls, refused = [], False
        for i in resp.output:
            if i.type == "message":
                for c in i.content:
                    if c.type == "output_text" and c.text.strip():
                        note(f"[{turn}] {c.text.strip()[:300]}")
                    elif c.type == "refusal":
                        refused = True
            elif i.type == "function_call":
                calls.append(i)
                note(f"[{turn}] -> {i.name}(...)")
        note(f"     ${usage.usd:.2f} spent, {usage.requests} requests")
        if refused:
            stop = "refusal"
            break
        items.extend(out)
        if resp.status == "incomplete":
            items.append({"role": "user", "content": "Your last message hit the output limit. Continue, "
                                                     "using smaller write_file calls if needed."})
            continue
        if not calls:
            if ws.finished:
                stop = "finished"
                break
            items.append({"role": "user", "content": "Continue with the task. Call finish when the policy is "
                                                     "in its best state."})
            continue
        for c in calls:
            try:
                args = json.loads(c.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            bad = (_validate_input(specs[c.name], args) if args is not None else "arguments were not valid JSON") \
                if c.name in specs else f"unknown tool {c.name}"
            if bad:
                items.append({"type": "function_call_output", "call_id": c.call_id, "output": f"INVALID_INPUT: {bad}"})
                continue
            content, is_err = ws.call(c.name, args)
            items.append({"type": "function_call_output", "call_id": c.call_id,
                          "output": _output_to_openai(content, is_err)})
        if usage.usd >= budget_usd:
            stop = "budget"
            break
        if not warned and usage.usd >= 0.85 * budget_usd:
            warned = True
            items.append({"role": "user", "content": "Budget nearly spent: leave policy/policy.py and policy/fit.py "
                                                     "in their best validated state now, then call finish."})
        if ws.finished:
            stop = "finished"
            break

    if log:
        log.close()
    return RunResult(finished=ws.finished is not None, stop=stop, turns=turn, usage=usage.as_dict(),
                     seconds=round(time.time() - t0, 1), summary=ws.finished, validations=ws.validations,
                     rollouts=ws.rollouts)
