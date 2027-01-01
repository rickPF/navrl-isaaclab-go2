#!/bin/bash
# What was NavRL's released policy trained on? The checks for docs/results.md, about 10 min on an RTX 4090.
#   PY=PATH/TO/ISAACLAB/python scripts/measure_critic.sh PATH/TO/navrl_checkpoint.pt [OUT.jsonl]
cd "$(dirname "$0")/.." || exit 1
RELEASED=${1:?path of NavRL\'s quick-demos/ckpts/navrl_checkpoint.pt}
OUT=${2:-logs/critic.jsonl}
mkdir -p logs/critic
export PYTHONPATH=$PWD
check() {  # NAME CHECKPOINT SEED [more arguments]
  "${PY:-python}" -u -m navrl_lab.tools.critic_check --name "$1" --checkpoint "$2" --seed "$3" --out "$OUT" "${@:4}" > "logs/critic/$1_$BASHPID.out" 2>&1
  echo "$*: exit $?"
}
# the released policy with the boxes as in NavRL's public code (vertical range 4.5) and on the ground (0)
check navrl_released "$RELEASED" 0 --num_dyn_obstacles 60,80,100,120 --vertical_range 4.5 &
check navrl_released "$RELEASED" 0 --num_dyn_obstacles 60,80,100,120 --vertical_range 0 &
wait
# reference: policies trained here, in the environment they were trained in
for s in 0 1 2; do check seed${s}_dyn80 results/runs/seed${s}_dyn80/checkpoint.pt $s --num_dyn_obstacles 80 & done
wait
for n in seed0_dyn60_ground seed0_curriculum_ground; do check $n results/runs/$n/checkpoint.pt 0 --num_dyn_obstacles 60,80 --vertical_range 0 & done
wait
# other settings, one at a time, with the boxes on the ground
GROUND="--num_dyn_obstacles 80 --vertical_range 0"
check navrl_released "$RELEASED" 0 $GROUND --vary action_limit=1.5,2.5 --vary reward_to_centre=1 &
check navrl_released "$RELEASED" 0 $GROUND --vary obstacle_speed=0.5,1.5,2 &
check navrl_released "$RELEASED" 0 $GROUND --vary obstacle_width=0.5,1.5 --vary obstacle_range=0.5,2 &
wait
