"""The coding agent: a Messages API tool loop that writes a code policy from demonstrations.

The loop is hosted here (not on Managed Agents) because its tools need this machine's demos,
simulator and GPU. Each run works inside one Workspace and stops when the agent calls
``finish``, the dollar budget is spent, or ``max_turns`` is reached.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

from forge.dotenv import load_dotenv
from forge.tools import Workspace

# $ per million tokens: input, 5-minute cache write (1.25x input), cache read (0.05x/0.1x input), output.
# Haiku 5.5 bills a second, higher rate card when a request's prompt exceeds 100K tokens.
MODELS = {
    "claude-opus-5-5": {
        "price": {"input": 4.00, "cache_write": 5.00, "cache_read": 0.20, "output": 20.00},
        "fallbacks": True, "default_effort": "high",
    },
    "claude-sonnet-5-5": {
        "price": {"input": 2.00, "cache_write": 2.50, "cache_read": 0.10, "output": 10.00},
        "fallbacks": True, "default_effort": "high",  # the API default for Sonnet 5.5
    },
    "claude-haiku-5-5": {
        "price": {"input": 0.10, "cache_write": 0.125, "cache_read": 0.01, "output": 0.50},
        "price_long": {"input": 0.50, "cache_write": 0.625, "cache_read": 0.05, "output": 2.50},
        "long_threshold": 100_000,
        "fallbacks": False,  # no server-side refusal fallback for Haiku 5.5
        "default_effort": "high",
    },
}
DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Usage:
    model: str = DEFAULT_MODEL
    input: int = 0
    cache_write: int = 0
    cache_read: int = 0
    output: int = 0
    requests: int = 0
    usd: float = 0.0

    def add(self, u):
        n = {"input": u.input_tokens or 0, "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0,
             "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0, "output": u.output_tokens or 0}
        cfg = MODELS[self.model]
        prompt = n["input"] + n["cache_write"] + n["cache_read"]
        price = cfg["price_long"] if "price_long" in cfg and prompt > cfg["long_threshold"] else cfg["price"]
        self.usd += sum(n[k] * price[k] for k in n) / 1e6
        for k, v in n.items():
            setattr(self, k, getattr(self, k) + v)
        self.requests += 1

    def as_dict(self):
        return {"model": self.model, "input": self.input, "cache_write": self.cache_write,
                "cache_read": self.cache_read, "output": self.output, "requests": self.requests,
                "usd": round(self.usd, 4)}


@dataclass
class RunResult:
    finished: bool
    stop: str
    turns: int
    usage: dict
    seconds: float
    summary: str | None = None
    validations: list = field(default_factory=list)
    rollouts: list = field(default_factory=list)


def _blocks_to_params(content) -> list:
    """Assistant content -> request params, passed back unchanged (thinking blocks included)."""
    out = []
    for b in content:
        d = b.model_dump(exclude_none=True) if hasattr(b, "model_dump") else dict(b)
        out.append(d)
    return out


def _validate_input(spec: dict, args) -> str | None:
    if not isinstance(args, dict):
        return "tool input was not a JSON object"
    missing = [k for k in spec["input_schema"].get("required", []) if k not in args]
    return f"missing required field(s): {', '.join(missing)}" if missing else None


def run_agent(ws: Workspace, system: str, brief: str, budget_usd: float, max_turns: int = 80,
              effort: str | None = None, model: str = DEFAULT_MODEL, client=None, log_path: Path | None = None,
              verbose: bool = True) -> RunResult:
    if model not in MODELS:
        raise ValueError(f"unknown model {model}; choose from {sorted(MODELS)}")
    cfg = MODELS[model]
    effort = effort or cfg["default_effort"]
    # Refusal fallback (server-side) where the model supports it; Haiku 5.5 has none.
    extra = {"betas": [FALLBACK_BETA], "fallbacks": "default"} if cfg["fallbacks"] else {}
    if client is None:
        load_dotenv()
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is not set: add it to .env in the project root "
                             "(see .env.example) or export it in your shell.")
        client = anthropic.Anthropic()
    tools = [{**t, "eager_input_streaming": True} for t in ws.tool_specs]
    specs = {t["name"]: t for t in ws.tool_specs}
    messages: list = [{"role": "user", "content": brief}]
    usage = Usage(model=model)
    log = open(log_path, "a") if log_path else None
    t0 = time.time()
    warned = False
    stop = "max_turns"

    def note(msg):
        if verbose:
            print(msg, flush=True)

    for turn in range(1, max_turns + 1):
        with client.beta.messages.stream(
            model=model,
            max_tokens=64000,
            system=system,
            tools=tools,
            messages=messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": effort},
            cache_control={"type": "ephemeral"},
            **extra,
        ) as stream:
            resp = stream.get_final_message()
        usage.add(resp.usage)
        if log:
            log.write(json.dumps({"turn": turn, "stop_reason": resp.stop_reason, "model": resp.model,
                                  "usage": usage.as_dict(), "content": _blocks_to_params(resp.content)}) + "\n")
            log.flush()
        for b in resp.content:
            if b.type == "text" and b.text.strip():
                note(f"[{turn}] {b.text.strip()[:300]}")
            elif b.type == "tool_use":
                note(f"[{turn}] -> {b.name}({', '.join(f'{k}=...' for k in (b.input or {}))})")
        note(f"     ${usage.usd:.2f} spent, {usage.requests} requests")

        if resp.stop_reason == "refusal":
            stop = "refusal"
            break
        messages.append({"role": "assistant", "content": _blocks_to_params(resp.content)})
        if resp.stop_reason == "max_tokens":
            messages.append({"role": "user", "content": "Your last message hit the output limit. Continue, "
                                                       "using smaller write_file calls if needed."})
            continue
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            if ws.finished:
                stop = "finished"
                break
            messages.append({"role": "user", "content": "Continue with the task. Call finish when the policy is "
                                                       "in its best state."})
            continue

        results = []
        for b in calls:
            bad = _validate_input(specs[b.name], b.input) if b.name in specs else f"unknown tool {b.name}"
            if bad:
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": f"INVALID_INPUT: {bad}",
                                "is_error": True})
                continue
            content, is_err = ws.call(b.name, b.input)
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": content, "is_error": is_err})
        if usage.usd >= budget_usd:
            stop = "budget"
            messages.append({"role": "user", "content": results})
            break
        if not warned and usage.usd >= 0.85 * budget_usd:
            warned = True
            results.append({"type": "text", "text": "Budget nearly spent: leave policy/policy.py and policy/fit.py "
                                                    "in their best validated state now, then call finish."})
        messages.append({"role": "user", "content": results})
        if ws.finished:
            stop = "finished"
            break

    if log:
        log.close()
    return RunResult(finished=ws.finished is not None, stop=stop, turns=turn, usage=usage.as_dict(),
                     seconds=round(time.time() - t0, 1), summary=ws.finished, validations=ws.validations,
                     rollouts=ws.rollouts)
