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

Sampling (each sent only when set; Qwen's thinking-mode advice is 0.6 / 0.95 / 20 / 0.5):
    LOCAL_LLM_TEMPERATURE, LOCAL_LLM_TOP_P, LOCAL_LLM_TOP_K, LOCAL_LLM_PRESENCE_PENALTY

Guards for local models (default off, so runs without them stay comparable to earlier ones):
    LOCAL_LLM_TURN_NOTES 1: every turn's tool results end with "turn t of N", and at 85% of the turns the agent
                         gets the same wrap-up warning the paid models get at 85% of their dollar budget. A $0
                         model otherwise never sees its budget shrink.
    LOCAL_LLM_LOOP_NUDGE 1: one reminder to test in the simulator if a third of the turns pass with no rollout
                         (only when the rollout tool exists), and a reminder when validate returns the same result
                         twice in a row (at most twice).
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
WRAP_UP = ("Turns nearly used up: leave policy/policy.py and policy/fit.py in their best validated state now, "
           "then call finish.")
NO_ROLLOUT = ("Reminder: you have not run your policy in the simulator yet. Offline action error does not show "
              "whether the policy succeeds; call rollout to test it, fix what fails, then finish.")
SAME_VALIDATE = ("validate returned exactly the same result as last time, so that edit changed nothing it "
                 "measures. Try a different change, or call rollout to see how the policy behaves in the simulator.")


def _flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _num(name: str, cast=float):
    v = os.environ.get(name, "").strip()
    return cast(v) if v else None


def server_settings() -> dict:
    load_dotenv()
    url = os.environ.get("LOCAL_LLM_BASE_URL", "").strip()
    if not url:
        raise SystemExit("LOCAL_LLM_BASE_URL is not set: add it to .env (see .env.example).")
    sampling = {k: v for k, v in (("temperature", _num("LOCAL_LLM_TEMPERATURE")),
                                  ("top_p", _num("LOCAL_LLM_TOP_P")),
                                  ("presence_penalty", _num("LOCAL_LLM_PRESENCE_PENALTY"))) if v is not None}
    top_k = _num("LOCAL_LLM_TOP_K", int)
    return {"base_url": url, "model": os.environ.get("LOCAL_LLM_MODEL", "local").strip() or "local",
            "api_key": os.environ.get("LOCAL_LLM_API_KEY", "").strip() or "none",
            "images": os.environ.get("LOCAL_LLM_IMAGES", "1").strip() not in ("0", "false", "no"),
            "timeout": float(os.environ.get("LOCAL_LLM_TIMEOUT", "3600")),
            "sampling": sampling, "top_k": top_k,
            "turn_notes": _flag("LOCAL_LLM_TURN_NOTES"), "loop_nudge": _flag("LOCAL_LLM_LOOP_NUDGE")}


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


MAX_RETRIES = 3


def _create_with_retry(client, note, log, turn, **kw):
    """llama-server parses tool calls itself and answers 500 when the model writes malformed call JSON (e.g. an
    unterminated string in a long write_file). That is a bad sample, not a dead server: ask again, up to
    MAX_RETRIES times. Any other error, or the same one past the limit, still ends the run."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return client.chat.completions.create(**kw)
        except Exception as e:  # openai.InternalServerError; matched by message so fakes need no openai import
            if attempt == MAX_RETRIES or "Failed to parse tool call" not in str(e):
                raise
            note(f"     [retry {attempt + 1}/{MAX_RETRIES}: malformed tool call JSON]")
            if log:
                log.write(json.dumps({"turn": turn, "retry": attempt + 1, "error": str(e)[:300]}) + "\n")
                log.flush()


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
    warned = turn_warned = rollout_nudged = pending_same = False
    same_nudges = 0
    last_validate = None
    stop = "max_turns"
    extra = {**cfg["sampling"]}
    if cfg["top_k"] is not None:
        extra["extra_body"] = {"top_k": cfg["top_k"]}
    guards = {"sampling": {**cfg["sampling"], **({"top_k": cfg["top_k"]} if cfg["top_k"] is not None else {})},
              "turn_notes": cfg["turn_notes"], "loop_nudge": cfg["loop_nudge"]}
    if log:
        log.write(json.dumps({"settings": guards}) + "\n")
        log.flush()

    def note(msg):
        if verbose:
            print(msg, flush=True)

    def nudge(text, kind):
        messages.append({"role": "user", "content": text})
        note(f"     [guard: {kind}]")
        if log:
            log.write(json.dumps({"turn": turn, "guard": kind}) + "\n")
            log.flush()

    for turn in range(1, max_turns + 1):
        resp = _create_with_retry(client, note, log, turn, model=cfg["model"], messages=messages, tools=tools,
                                  max_tokens=32000, **extra)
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
            if name == "validate" and not is_err:
                repeat = text == last_validate
                last_validate = text
                if repeat and cfg["loop_nudge"] and same_nudges < 2:
                    same_nudges += 1
                    pending_same = True
        if cfg["turn_notes"]:
            tool_msgs = [m for m in messages[-len(calls):] if m["role"] == "tool"]
            if tool_msgs:
                tool_msgs[-1]["content"] += f"\n[turn {turn} of {max_turns}]"
        if images:
            messages.append({"role": "user", "content": [{"type": "text", "text": "Images from the tool results "
                                                                                  "above:"}] + images})
        if pending_same:
            pending_same = False
            nudge(SAME_VALIDATE, "same_validate")
        if (cfg["loop_nudge"] and not rollout_nudged and "rollout" in specs and not ws.rollouts
                and turn >= max(8, max_turns // 3)):
            rollout_nudged = True
            nudge(NO_ROLLOUT, "no_rollout")
        if cfg["turn_notes"] and not turn_warned and turn >= int(0.85 * max_turns) and not ws.finished:
            turn_warned = True
            nudge(WRAP_UP, "wrap_up")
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
