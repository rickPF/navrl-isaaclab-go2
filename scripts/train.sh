#!/bin/bash
# Train with 1024 drones. Log: logs/<name>/log.jsonl, console: logs/<name>.out, logs/<name>.done when finished.
#   scripts/train.sh NAME ITERATIONS [more train.py arguments, e.g. --num_dyn_obstacles 60 --seed 1]
# PY is the Python of the Isaac Lab environment. 36621 iterations are NavRL's default length (1.2e9 frames).
cd "$(dirname "$0")/.." || exit 1
NAME=${1:?name}
ITERS=${2:?iterations}
mkdir -p logs
rm -f logs/$NAME.done
PYTHONPATH=$PWD ${PY:-python} -u -m navrl_lab.train --num_envs 1024 --max_iterations $ITERS \
  --eval_interval 500 --save_interval 500 --log_dir logs/$NAME "${@:3}" >> logs/$NAME.out 2>&1
echo "exit=$?" >> logs/$NAME.out
touch logs/$NAME.done
