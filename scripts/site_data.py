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

# run-name prefix -> (study, model label, effort, public model slug). Qwen tags are matched before the
# generic ones. "study" names what each batch tested; the published data uses only these public names.
BATCHES = [
    (r"^p4s-", "simulator", "Sonnet 5.5", "medium", "sonnet-medium"),
    (r"^p4h-opus-", "simulator", "Opus 5.5", "high", "opus"),
    (r"^p4h-astra-", "simulator", "GPT-6.2 Astra", "high", "astra"),
    (r"^p4h-", "simulator", "Sonnet 5.5", "high", "sonnet"),
    (r"^p5s-", "library_close", "Sonnet 5.5", "high", "sonnet"),
    (r"^p5a-", "library_close", "GPT-6.2 Astra", "high", "astra"),
    (r"^p5bs-", "library_far", "Sonnet 5.5", "high", "sonnet"),
    (r"^p5ba-", "library_far", "GPT-6.2 Astra", "high", "astra"),
    (r"^qwenwf-", "local_model", "Qwen4 Q3 + working method", "-", "qwen4q3-method"),
    (r"^qwenfix-", "local_model", "Qwen4 Q3 + harness fixes", "-", "qwen4q3-fixes"),
    (r"^qwen-", "local_model", "Qwen4 Q3 baseline", "-", "qwen4q3-baseline"),
]


def classify(name: str):
    for pat, study, model, effort, slug in BATCHES:
        if re.match(pat, name):
            return study, model, effort, slug
    return None


def setup_of(name: str, study: str) -> str:
    if study == "simulator":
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
        study, model, effort, slug = c
        r = json.loads(rep.read_text())
        a = r.get("agent") or {}
        u = a.get("usage") or {}
        test = r.get("test") or {}
        m = re.search(r"-r(\d+)$", d.name)
        out.append({
            "study": study, "task": d.parent.name, "model": model, "effort": effort,
            "setup": setup_of(d.name, study), "rep": int(m[1]) if m else None,
            "run": f"{slug}-{setup_of(d.name, study)}-r{m[1] if m else 0}",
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
