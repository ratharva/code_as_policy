"""Collect Phase 4 runs into one table: per (batch, task, condition) mean/min/max test success,
cost, turns and how much the agent used the simulator.

    .venv/bin/python scripts/summarize_p4.py            # all batches
    .venv/bin/python scripts/summarize_p4.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN_RE = re.compile(r"^(?P<batch>p4[a-z-]*?)-(?P<mode>offline|sim)-r(?P<rep>\d+)$")


def collect():
    rows = []
    for rep in sorted((ROOT / "runs" / "forge").glob("*/*/report.json")):
        m = RUN_RE.match(rep.parent.name)
        if not m:
            continue
        r = json.loads(rep.read_text())
        a = r["agent"]
        cfg = json.loads((rep.parent / "config.json").read_text())
        roll_eps = sum(int(c["success"].split("/")[1]) for q in a.get("rollouts", [])
                       for c in q.get("conditions", {}).values())
        rows.append({"batch": m["batch"], "task": rep.parent.parent.name, "mode": m["mode"], "rep": int(m["rep"]),
                     "model": cfg.get("model"), "effort": cfg.get("effort") or "default",
                     "usd": a["usage"]["usd"], "turns": a["turns"], "stop": a["stop"], "rollout_eps": roll_eps,
                     "validations": len(a.get("validations", [])), "error": r.get("error"),
                     **{f"test_{c}": v["success_rate"] for c, v in (r.get("test") or {}).items()}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rows = collect()
    groups = defaultdict(list)
    for x in rows:
        groups[(x["batch"], x["task"], x["mode"])].append(x)
    hdr = f"{'batch':10s} {'model':18s} {'task':19s} {'mode':7s} n  {'clean':>14s} {'nudge':>14s} {'drop':>14s}  {'$/run':>6s} {'turns':>5s} {'roll_eps':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for (b, t, m), xs in sorted(groups.items()):
        def cell(k):
            v = [x[k] for x in xs if k in x]
            return f"{100*np.mean(v):3.0f}% [{100*min(v):3.0f}-{100*max(v):3.0f}]" if v else "-"
        print(f"{b:10s} {xs[0]['model']:18s} {t:19s} {m:7s} {len(xs)}  {cell('test_clean'):>14s} {cell('test_nudge'):>14s} "
              f"{cell('test_drop'):>14s}  {np.mean([x['usd'] for x in xs]):6.2f} {np.mean([x['turns'] for x in xs]):5.0f} "
              f"{np.mean([x['rollout_eps'] for x in xs]):8.0f}")
    errs = [x for x in rows if x["error"]]
    for x in errs:
        print(f"ERROR {x['batch']} {x['task']} {x['mode']} r{x['rep']}: {x['error'][:150]}")
    print(f"\ntotal spend across listed runs: ${sum(x['usd'] for x in rows):.2f}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
