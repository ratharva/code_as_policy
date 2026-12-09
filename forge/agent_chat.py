"""The same coding-agent loop as forge/agent.py, for any OpenAI-compatible Chat Completions server
(llama-server, Ollama, vLLM, ...), e.g. a Qwen model on another machine on the LAN.

The agent sees the same system prompt, brief, tools, budget/turn rules and tool outputs as the Claude and
GPT runs. Chat Completions tool messages are text only, so images a tool returns (demo frames, failure
frames) go in one user message right after that turn's tool results.

Server settings come from the environment or the project's git-ignored .env, never from code:
    LOCAL_LLM_BASE_URL   e.g. http://<server-ip>:8080/v1                  (required)
    LOCAL_LLM_MODEL      model name/alias the server expects (default: local)
    LOCAL_LLM_API_KEY    only if the server was started with --api-key (default: none)
    LOCAL_LLM_IMAGES     1 to send images (server needs --mmproj), 0 for text-only (default: 1)
    LOCAL_LLM_TIMEOUT    seconds per request (default: 3600)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from forge.agent import RunResult, _validate_input
from forge.dotenv import load_dotenv
from forge.tools import Workspace

TEXT_ONLY_NOTE = "[image omitted: this model runs without image input]"


def server_settings() -> dict:
    load_dotenv()
    url = os.environ.get("LOCAL_LLM_BASE_URL", "").strip()
    if not url:
        raise SystemExit("LOCAL_LLM_BASE_URL is not set: add it to .env (see .env.example).")
    return {"base_url": url, "model": os.environ.get("LOCAL_LLM_MODEL", "local").strip() or "local",
            "api_key": os.environ.get("LOCAL_LLM_API_KEY", "").strip() or "none",
            "images": os.environ.get("LOCAL_LLM_IMAGES", "1").strip() not in ("0", "false", "no"),
            "timeout": float(os.environ.get("LOCAL_LLM_TIMEOUT", "3600"))}


def _tool_to_chat(spec: dict) -> dict:
    return {"type": "function", "function": {"name": spec["name"], "description": spec["description"],
                                             "parameters": spec["input_schema"]}}


def _split_output(content, is_error: bool, images: bool) -> tuple[str, list]:
    """Workspace tool output (str or Claude-style blocks) -> (tool message text, image parts)."""
    if isinstance(content, str):
        return ("ERROR: " if is_error else "") + content, []
    texts, parts = [], []
    for b in content:
        if b["type"] == "text":
            texts.append(b["text"])
        elif b["type"] == "image":
            if images:
                src = b["source"]
                parts.append({"type": "image_url",
                              "image_url": {"url": f"data:{src['media_type']};base64,{src['data']}"}})
            else:
                texts.append(TEXT_ONLY_NOTE)
    text = "\n".join(texts)
    if parts:
        text += f"\n[{len(parts)} image(s) follow in the next message]"
    return ("ERROR: " if is_error else "") + text, parts


def run_agent_chat(ws: Workspace, system: str, brief: str, budget_usd: float, max_turns: int = 80,
                   effort: str | None = None, model: str = "local-chat", client=None,
                   log_path: Path | None = None, verbose: bool = True, usage=None) -> RunResult:
    from forge.agent_openai import OpenAIUsage

    cfg = server_settings()
    if client is None:
        import openai

        client = openai.OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=cfg["timeout"])
    tools = [_tool_to_chat(t) for t in ws.tool_specs]
    specs = {t["name"]: t for t in ws.tool_specs}
    messages: list = [{"role": "system", "content": system}, {"role": "user", "content": brief}]
    usage = usage or OpenAIUsage(model)
    log = open(log_path, "a") if log_path else None
    t0 = time.time()
    warned = False
    stop = "max_turns"

    def note(msg):
        if verbose:
            print(msg, flush=True)

    for turn in range(1, max_turns + 1):
        resp = client.chat.completions.create(model=cfg["model"], messages=messages, tools=tools,
                                              max_tokens=32000)
        u = resp.usage
        usage.add(SimpleNamespace(input_tokens=getattr(u, "prompt_tokens", 0) or 0,
                                  output_tokens=getattr(u, "completion_tokens", 0) or 0,
                                  input_tokens_details=None))
        choice = resp.choices[0]
        msg = choice.message
        if log:
            log.write(json.dumps({"turn": turn, "finish_reason": choice.finish_reason, "model": resp.model,
                                  "usage": usage.as_dict(), "message": msg.model_dump(exclude_none=True)}) + "\n")
            log.flush()
        calls = list(msg.tool_calls or [])
        if msg.content and msg.content.strip():
            note(f"[{turn}] {msg.content.strip()[:300]}")
        for c in calls:
            note(f"[{turn}] -> {c.function.name}(...)")
        note(f"     {usage.requests} requests, {usage.input + usage.output} tokens, "
             f"{time.time() - t0:.0f} s")
        assistant = {"role": "assistant", "content": msg.content or ""}
        if calls:
            assistant["tool_calls"] = [{"id": c.id, "type": "function",
                                        "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                       for c in calls]
        messages.append(assistant)
        if choice.finish_reason == "length" and not calls:
            messages.append({"role": "user", "content": "Your last message hit the output limit. Continue, "
                                                        "using smaller write_file calls if needed."})
            continue
        if not calls:
            if ws.finished:
                stop = "finished"
                break
            messages.append({"role": "user", "content": "Continue with the task. Call finish when the policy is "
                                                        "in its best state."})
            continue
        images = []
        for c in calls:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            name = c.function.name
            bad = (_validate_input(specs[name], args) if args is not None else "arguments were not valid JSON") \
                if name in specs else f"unknown tool {name}"
            if bad:
                messages.append({"role": "tool", "tool_call_id": c.id, "content": f"INVALID_INPUT: {bad}"})
                continue
            content, is_err = ws.call(name, args)
            text, parts = _split_output(content, is_err, cfg["images"])
            messages.append({"role": "tool", "tool_call_id": c.id, "content": text})
            images += parts
        if images:
            messages.append({"role": "user", "content": [{"type": "text", "text": "Images from the tool results "
                                                                                  "above:"}] + images})
        if usage.usd >= budget_usd:
            stop = "budget"
            break
        if not warned and usage.usd >= 0.85 * budget_usd:
            warned = True
            messages.append({"role": "user", "content": "Budget nearly spent: leave policy/policy.py and "
                                                        "policy/fit.py in their best validated state now, then "
                                                        "call finish."})
        if ws.finished:
            stop = "finished"
            break

    if log:
        log.close()
    return RunResult(finished=ws.finished is not None, stop=stop, turns=turn, usage=usage.as_dict(),
                     seconds=round(time.time() - t0, 1), summary=ws.finished, validations=ws.validations,
                     rollouts=ws.rollouts)
