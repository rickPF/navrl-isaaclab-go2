#!/bin/bash
# The ROS nodes and the simulated robot, connected only by ROS topics. The arguments go to sim/ros_robot.py.
#   docker run --rm navrl-go2:sim docker/closed_loop.sh --seed 3 --person careful
# With the image of cmu/Dockerfile: --interface utlidar takes the SLAM of CMU, and -e ROUTE=1 its route planner.
cd /navrl/go2 || exit 1
export ROS_LOCALHOST_ONLY=1
# There is no multicast then, and each program needs a number of its own. The default allows 10 programs.
export CYCLONEDDS_URI='<CycloneDDS><Domain><Discovery><MaxAutoParticipantIndex>30</MaxAutoParticipantIndex></Discovery></Domain></CycloneDDS>'
mission=config/mission_example.yaml
interface=fast_lio
for ((i = 1; i <= $#; i++)); do
  j=$((i + 1))
  [ "${!i}" = --mission ] && mission=${!j}
  [ "${!i}" = --interface ] && interface=${!j}
done
args="use_sim_time:=true autostart:=true"
share=$(ros2 pkg prefix navrl_go2)/share/navrl_go2
[ $interface = livox ] && args="$args fast_lio:=true"
[ $interface = utlidar ] && args="$args cmu_slam:=true"
[ -n "$ROUTE" ] && args="$args cmu_route:=true"
[ $interface = registered ] && args="$args params:=$share/config/go2_registered.yaml odometry:=/state_estimation points:=/registered_scan"
ros2 launch navrl_go2 go2.launch.py $args mission:="$PWD/$mission" > /tmp/nodes.log 2>&1 &
sleep 3
python3 -m sim.ros_robot "$@"
result=$?
if [ -n "$MEMORY" ]; then  # largest resident memory of the nodes, and their processor time
  for p in navrl_go2/navrl_node navrl_go2/mission_node navrl_go2/go2_bridge fast_lio/fastlio_mapping transform_sensors/transform_everything \
           point_lio_unilidar/pointlio_mapping far_planner/far_planner; do
    for i in $(pgrep -f "lib/$p"); do echo "$p $(grep VmHWM /proc/$i/status | tr -s ' \t' ' ')  cpu $(awk '{print ($14 + $15) / 100}' "/proc/$i/stat") s"; done
  done
fi
kill -TERM %1 2>/dev/null
sleep 1
pkill -KILL -f "lib/navrl_go2/|lib/fast_lio/|/opt/cmu/" 2>/dev/null
[ $result = 0 ] && [ -z "$VERBOSE" ] || grep -v "^\[INFO\] \[launch" /tmp/nodes.log | tail -40
exit $result
