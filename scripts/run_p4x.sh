#!/usr/bin/env bash
# Phase 4 ablation: {lift, stack} x {offline, sim} x 3 runs, Sonnet 5.5, $4 cap each, 3 at a time.
# Usage: scripts/run_p4x.sh [model] [budget] [parallel] [effort] [tag]
set -u
cd "$(dirname "$0")/.."
MODEL=${1:-claude-sonnet-5-5}; BUDGET=${2:-4}; PAR=${3:-3}; EFFORT=${4:-}; TAG=${5:-p4s}
mkdir -p logs
jobs=()
for r in 1 2 3; do for task in lift_red stack_red_on_green; do for mode in offline sim; do
  jobs+=("$task $mode $r")
done; done; done
printf '%s\n' "${jobs[@]}" | xargs -P "$PAR" -L 1 bash -c '
  task=$0; mode=$1; r=$2; run='"$TAG"'-$mode-r$r
  [ -f runs/forge/$task/$run/report.json ] && { echo "skip $task $run"; exit 0; }
  [ -d runs/forge/$task/$run ] && mv runs/forge/$task/$run runs/forge/$task/$run.incomplete-$(date +%H%M%S)
  extra=""; [ "$mode" = sim ] && extra="--sim"; [ -n "'"$EFFORT"'" ] && extra="$extra --effort '"$EFFORT"'"
  echo "start $task $run $(date +%H:%M)"
  .venv/bin/python -m forge.synthesize --task $task --model '"$MODEL"' --budget_usd '"$BUDGET"' \
      --perturb nudge,drop $extra --run $run > logs/$task-$run.log 2>&1
  echo "done  $task $run $(date +%H:%M) exit $?"'
echo ALL DONE
