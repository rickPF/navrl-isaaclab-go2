# The SLAM and the route planner of CMU's autonomy_stack_go2 beside the nodes of this repository.
#
#   docker build -t navrl-go2:cmu -f go2/cmu/Dockerfile go2/cmu                               # with the simulation
#   docker build -t navrl-go2:cmu -f go2/cmu/Dockerfile --build-arg BASE=navrl-go2 go2/cmu    # for the robot
#
# Nothing of that repository is copied into this one. It has no licence for the whole; most of its packages say BSD, and
# point_lio_unilidar comes with the GPL 2.
ARG BASE=navrl-go2:sim
FROM ${BASE}
RUN apt-get update && apt-get install -y --no-install-recommends libopencv-dev libpcl-dev ros-humble-pcl-conversions ros-humble-pcl-ros \
      ros-humble-message-filters ros-humble-sensor-msgs-py ros-humble-std-srvs ros-humble-tf-transformations python3-transforms3d \
      ros-humble-tf2-eigen ros-humble-tf2-geometry-msgs ros-humble-tf2-sensor-msgs && rm -rf /var/lib/apt/lists/*
RUN git clone -q https://github.com/jizhang-cmu/autonomy_stack_go2 /tmp/c && git -C /tmp/c checkout -q 43d5f54 && mkdir -p /tmp/w \
      && cd /tmp/w && . /opt/ros/humble/setup.sh && . /opt/msgs/local_setup.sh && colcon build --base-paths /tmp/c/src --install-base /opt/cmu \
           --packages-select visibility_graph_msg far_planner transform_sensors point_lio_unilidar go2_sport_api calibrate_imu --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF && rm -r /tmp/c /tmp/w \
      && sed -i 's|/opt/navrl;|/opt/cmu /opt/navrl;|' /entrypoint.sh && mkdir -p /root/Desktop
# /root/Desktop: calibrate_imu writes its result there, and the SLAM reads it. Mount a folder of the robot there.
