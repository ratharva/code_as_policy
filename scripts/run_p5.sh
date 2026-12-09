#!/usr/bin/env bash
# Phase 5 pilot: 3 new tasks x {lib50, scratch50, lib10} x 3 runs, sim + perturbations.
# Usage: scripts/run_p5.sh [model] [budget] [parallel] [tag] [library]
set -u
cd "$(dirname "$0")/.."
MODEL=${1:-claude-sonnet-5-5}; BUDGET=${2:-1.8}; PAR=${3:-3}; TAG=${4:-p5s}; LIB=${5:-skills/library_v1}
[ -f "$LIB/registry.json" ] || { echo "no library at $LIB"; exit 1; }
mkdir -p logs
jobs=()
TASKLIST=${TASKLIST:-lift_green place_red_beside_green stack_green_on_red}
for r in 1 2 3; do for task in $TASKLIST; do for cond in lib50 scratch50 lib10; do
  jobs+=("$task $cond $r")
done; done; done
printf '%s\n' "${jobs[@]}" | xargs -P "$PAR" -L 1 bash -c '
  task=$0; cond=$1; r=$2; run='"$TAG"'-$cond-r$r
  [ -f runs/forge/$task/$run/report.json ] && { echo "skip $task $run"; exit 0; }
  [ -d runs/forge/$task/$run ] && mv runs/forge/$task/$run runs/forge/$task/$run.incomplete-$(date +%H%M%S)
  extra=""
  case $cond in lib*) extra="--library '"$LIB"'";; esac
  case $cond in *10) extra="$extra --num_demos 10";; esac
  echo "start $task $run $(date +%H:%M)"
  .venv/bin/python -m forge.synthesize --task $task --model '"$MODEL"' --budget_usd '"$BUDGET"' \
      --perturb nudge,drop --sim $extra --run $run > logs/$task-$run.log 2>&1
  echo "done  $task $run $(date +%H:%M) exit $?"'
echo ALL DONE
