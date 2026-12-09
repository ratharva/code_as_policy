#!/usr/bin/env bash
# Phase 5b: harder tasks for library_v1. Generate demos, export agent copies, then run both model batches.
set -u
cd "$(dirname "$0")/.."
export TASKLIST="invert_stack swap_cubes push_red_to_green"
for t in $TASKLIST; do
  [ -f data/agent/$t.hdf5 ] && continue
  .venv/bin/python -m demos.generate --task $t --num 50 --num_envs 32 --seed 1000 --max_batches 8 > logs/demos-$t.log 2>&1
  tail -1 logs/demos-$t.log
  .venv/bin/python -c "from forge.data import export_agent_demos; print(export_agent_demos('$t'))"
done
scripts/run_p5.sh claude-sonnet-5-5 1.8 3 p5bs > logs/p5bs.log 2>&1 &
scripts/run_p5.sh gpt-6.2-astra 1.8 3 p5ba > logs/p5ba.log 2>&1 &
wait
echo P5B DONE
