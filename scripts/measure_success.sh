#!/bin/bash
# Success rates for docs/results.md: every policy with 60 to 120 dynamic obstacles, with the boxes moving as in NavRL's
# public code (vertical range 4.5, here also without dynamic obstacles) and with the boxes on the ground (vertical range 0).
# Each run of results/runs/ is measured on the map it was trained on, NavRL's released policy on the maps of seeds 0-2.
# Three processes at a time; about 5 min per policy and map on an RTX 4090.
#   PY=PATH/TO/ISAACLAB/python scripts/measure_success.sh PATH/TO/navrl_checkpoint.pt [OUT.jsonl [NAME...]]
# With names (navrl_released or folders of results/runs/), only these policies are measured.
cd "$(dirname "$0")/.." || exit 1
RELEASED=${1:?path of NavRL\'s quick-demos/ckpts/navrl_checkpoint.pt}
OUT=${2:-logs/success.jsonl}
NAMES=("${@:3}")
if [ ${#NAMES[@]} -eq 0 ]; then
  NAMES=(navrl_released $(ls results/runs | grep -v _navrl_eval))
fi
mkdir -p logs/success
export PYTHONPATH=$PWD
{
  for n in "${NAMES[@]}"; do
    if [ "$n" = navrl_released ]; then
      policies=("$RELEASED $n 0" "$RELEASED $n 1" "$RELEASED $n 2")
    else
      s=${n#seed}
      policies=("results/runs/$n/checkpoint.pt $n ${s%%_*}")
    fi
    for p in "${policies[@]}"; do
      echo "$p 4.5 0,60,80,100,120"
      echo "$p 0 60,80,100,120"
    done
  done
} | xargs -P 3 -L 1 bash -c '"$0" -u -m navrl_lab.tools.success_rate --checkpoint "$2" --name "$3" --seed "$4" --vertical_range "$5" \
      --num_dyn_obstacles "$6" --out "$1" > "logs/success/$3_map$4_v$5.out" 2>&1; echo "$3 map $4 vertical range $5: exit $?"' "${PY:-python}" "$OUT"
