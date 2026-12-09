"""Collect every agent run into site/assets/results.json (and a CSV) for the project page.

    .venv/bin/python scripts/site_data.py

One row per finished run folder runs/forge/<task>/<run>/ that has a report.json.
Folders marked .stopped / .incomplete-* are skipped.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "assets"

# run-name prefix -> (phase, model label, effort). Qwen tags are matched before the generic ones.
BATCHES = [
    (r"^p4s-", "p4", "Sonnet 5.5", "medium"),
    (r"^p4h-opus-", "p4", "Opus 5.5", "high"),
    (r"^p4h-astra-", "p4", "GPT-6.2 Astra", "high"),
    (r"^p4h-", "p4", "Sonnet 5.5", "high"),
    (r"^p5s-", "p5", "Sonnet 5.5", "high"),
    (r"^p5a-", "p5", "GPT-6.2 Astra", "high"),
    (r"^p5bs-", "p5b", "Sonnet 5.5", "high"),
    (r"^p5ba-", "p5b", "GPT-6.2 Astra", "high"),
    (r"^qwenwf-", "qwen", "Qwen (local) + working method", "-"),
    (r"^qwenfix-", "qwen", "Qwen (local) + harness fixes", "-"),
    (r"^qwen-", "qwen", "Qwen (local) baseline", "-"),
]


def classify(name: str):
    for pat, phase, model, effort in BATCHES:
        if re.match(pat, name):
            return phase, model, effort
    return None


def setup_of(name: str, phase: str) -> str:
    if phase == "p4":
        return "sim" if "-sim-" in name else "offline"
    for s in ("lib10", "lib50", "scratch50"):
        if f"-{s}-" in name:
            return s
    return "?"


def rows():
    out = []
    for rep in sorted((ROOT / "runs" / "forge").glob("*/*/report.json")):
        d = rep.parent
        if ".stopped" in d.name or ".incomplete" in d.name or d.name.endswith("pilot"):
            continue
        c = classify(d.name)
        if not c:
            continue
        phase, model, effort = c
        r = json.loads(rep.read_text())
        a = r.get("agent") or {}
        u = a.get("usage") or {}
        test = r.get("test") or {}
        m = re.search(r"-r(\d+)$", d.name)
        out.append({
            "phase": phase, "task": d.parent.name, "run": d.name, "model": model, "effort": effort,
            "setup": setup_of(d.name, phase), "rep": int(m[1]) if m else None,
            "clean": test.get("clean", {}).get("success_rate"),
            "nudge": test.get("nudge", {}).get("success_rate"),
            "drop": test.get("drop", {}).get("success_rate"),
            "usd": round(u.get("usd", 0.0), 4), "turns": a.get("turns"),
            "seconds": a.get("seconds"),
            "tokens_in": (u.get("input", 0) + u.get("cache_read", 0) + u.get("cache_write", 0)),
            "tokens_out": u.get("output", 0),
            "rollouts": len(a.get("rollouts", [])), "stop": a.get("stop"), "error": r.get("error"),
        })
    return out


def main():
    rs = rows()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(rs, indent=1))
    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
    print(f"{len(rs)} runs -> {OUT/'results.json'}")


if __name__ == "__main__":
    main()
