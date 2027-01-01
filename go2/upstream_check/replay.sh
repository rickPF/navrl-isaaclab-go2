#!/bin/bash
# All recorded walks (*.in) of a folder through NavRL's map, as it is and with the patch, with the lidar, the camera and
# both. The recorded depth images have 424 x 240 pixels.
job() {
  source /up/install/setup.bash
  source "/$1/install/local_setup.bash"
  "/build_$1/replay" "$3" "${3%.in}.$1_$2" "$2" --ros-args --params-file /go2/upstream_check/params.yaml \
    -p image_cols:=424 -p image_rows:=240 -p "depth_intrinsics:=[223.402, 223.402, 211.5, 119.5]" > "/tmp/$1$2$(basename "$3").log" 2>&1 \
    || echo "FAILED: $1 $2 $3: $(tail -c 300 "/tmp/$1$2$(basename "$3").log")"
}
export -f job
for f in "$1"/*.in; do for v in up fixed; do for s in lidar camera both; do echo "$v $s $f"; done; done; done \
  | xargs -P "${JOBS:-16}" -L 1 bash -c 'job "$0" "$1" "$2"'
