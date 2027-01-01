#!/bin/bash
# Download the Go2 model of MuJoCo Menagerie (BSD-3-Clause, Unitree Robotics) to sim/assets.
set -e
cd "$(dirname "$0")" && mkdir -p assets && cd assets
[ -d unitree_go2 ] && exit 0
git clone -q --filter=blob:none --no-checkout --sparse https://github.com/google-deepmind/mujoco_menagerie.git menagerie
git -C menagerie sparse-checkout set unitree_go2
git -C menagerie checkout -q 0b8773ab17a2472e819ac366cd9f73d4df352435
mv menagerie/unitree_go2 . && rm -rf menagerie
