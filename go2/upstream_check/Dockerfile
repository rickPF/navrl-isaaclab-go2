# NavRL's ROS 2 map (unchanged, and with ../../patches/navrl-ros2-two-sensors.patch) and the programs that test it.
#   docker build -t navrl-upstream-check -f go2/upstream_check/Dockerfile .      (in the root of this repository)
#   docker run --rm navrl-upstream-check
FROM ros:humble-ros-base-jammy
RUN apt-get update && apt-get install -y --no-install-recommends libpcl-dev libeigen3-dev libopencv-dev \
      ros-humble-pcl-conversions ros-humble-cv-bridge ros-humble-message-filters ros-humble-visualization-msgs \
      ros-humble-vision-msgs ros-humble-tf2-geometry-msgs && rm -rf /var/lib/apt/lists/*
RUN git clone -q https://github.com/Zhefan-Xu/NavRL /navrl && git -C /navrl checkout -q 3725bcc
RUN mkdir -p /up/src && cp -r /navrl/ros2/onboard_detector /navrl/ros2/map_manager /up/src/ && cd /up \
      && . /opt/ros/humble/setup.sh && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release
COPY patches/navrl-ros2-two-sensors.patch /
RUN mkdir -p /fixed/src && cp -r /navrl/ros2/map_manager /fixed/src/ && cd /fixed/src/map_manager \
      && patch -p3 < /navrl-ros2-two-sensors.patch && cd /fixed && . /up/install/setup.sh \
      && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release
COPY go2/CMakeLists.txt /go2/
COPY go2/core /go2/core
COPY go2/tools /go2/tools
COPY go2/upstream_check /go2/upstream_check
RUN bash -c 'for w in up fixed; do source /up/install/setup.bash; source /$w/install/local_setup.bash; \
      cmake -S /go2/upstream_check -B /build_$w -DBUILD_PYTHON=OFF && cmake --build /build_$w -j 8 || exit 1; done'
CMD bash -c 'for w in up fixed; do echo "== NavRL, $([ $w = up ] && echo as it is || echo with the patch)"; \
      source /up/install/setup.bash; source /$w/install/local_setup.bash; \
      /build_$w/check --ros-args --params-file /go2/upstream_check/params.yaml; done'
