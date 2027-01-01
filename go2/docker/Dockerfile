# ROS 2 Humble with the nodes of this repository. Builds on x86-64 and on arm64. On a Jetson Orin it runs with JetPack 5
# and 6, whatever Ubuntu the host has, and it needs neither the GPU nor the NVIDIA runtime.
#
#   docker build -t navrl-go2       -f go2/docker/Dockerfile --target robot .     # in the root of this repository
#   docker build -t navrl-go2:sim   -f go2/docker/Dockerfile --target sim .
#
# robot: the nodes, the drivers of both sensors and FAST-LIO.   sim: the same with the simulation and the tests.

FROM ros:humble-ros-base-jammy AS base
RUN apt-get update && apt-get install -y --no-install-recommends libeigen3-dev python3-numpy python3-opencv python3-yaml \
      ros-humble-diagnostic-msgs ros-humble-rmw-cyclonedds-cpp ros-humble-rosidl-generator-dds-idl ros-humble-tf2-ros \
      ros-humble-visualization-msgs && rm -rf /var/lib/apt/lists/*
# The messages of the Go2 (BSD-3-Clause, Unitree Robotics)
RUN git clone -q https://github.com/unitreerobotics/unitree_ros2 /tmp/u && git -C /tmp/u checkout -q 668d1ec \
      && mkdir -p /tmp/m && cp -r /tmp/u/cyclonedds_ws/src/unitree/unitree_api /tmp/u/cyclonedds_ws/src/unitree/unitree_go /tmp/m/ \
      && cd /tmp/m && . /opt/ros/humble/setup.sh && colcon build --install-base /opt/msgs --cmake-args -DCMAKE_BUILD_TYPE=Release \
      && rm -r /tmp/u /tmp/m
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
COPY go2/docker/entrypoint.sh /
ENTRYPOINT ["/entrypoint.sh"]
WORKDIR /navrl/go2

FROM base AS drivers
RUN apt-get update && apt-get install -y --no-install-recommends libpcl-dev ros-humble-pcl-conversions ros-humble-pcl-ros \
      ros-humble-realsense2-camera && rm -rf /var/lib/apt/lists/*
RUN git clone -q --depth 1 --branch v1.3.1 https://github.com/Livox-SDK/Livox-SDK2 /tmp/sdk && cmake -S /tmp/sdk -B /tmp/sdk/build \
      && cmake --build /tmp/sdk/build -j "$(nproc)" && cmake --install /tmp/sdk/build && rm -r /tmp/sdk && ldconfig
RUN mkdir -p /tmp/d && cd /tmp/d && git clone -q --depth 1 --branch 1.2.6 https://github.com/Livox-SDK/livox_ros_driver2 \
      && cp livox_ros_driver2/package_ROS2.xml livox_ros_driver2/package.xml && cp -r livox_ros_driver2/launch_ROS2 livox_ros_driver2/launch \
      && git init -q FAST_LIO && git -C FAST_LIO fetch -q --depth 1 https://github.com/hku-mars/FAST_LIO cc3c9e8b1469b33b8072764d6db2348ed6dc597f \
      && git -C FAST_LIO checkout -q FETCH_HEAD && git -C FAST_LIO submodule update -q --init --depth 1 \
      && . /opt/ros/humble/setup.sh && colcon build --install-base /opt/drivers \
           --cmake-args -DCMAKE_BUILD_TYPE=Release -DROS_EDITION=ROS2 -DDISTRO_ROS=humble && rm -r /tmp/d

FROM drivers AS robot
COPY go2 /navrl/go2
RUN bash -c 'source /opt/ros/humble/setup.bash; source /opt/msgs/local_setup.bash; source /opt/drivers/local_setup.bash; \
      cd /tmp && colcon build --base-paths /navrl/go2/ros2 --install-base /opt/navrl --cmake-args -DGO2_ROOT=/navrl/go2 && rm -r build log'
CMD ["ros2", "launch", "navrl_go2", "go2.launch.py"]

FROM robot AS sim
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgl1-mesa-dri libgles2 python3-pip procps && rm -rf /var/lib/apt/lists/* \
      && pip install --no-cache-dir --no-deps mujoco==3.12.0 absl-py etils glfw pyopengl fsspec importlib_resources typing_extensions zipp pybind11 pytest iniconfig pluggy exceptiongroup tomli
RUN bash sim/fetch_assets.sh && cmake -S . -B /tmp/b && cmake --build /tmp/b -j "$(nproc)" && rm -r /tmp/b
# The plugins of ROS for pytest skip all tests if one file is skipped (test_policy.py needs PyTorch).
ENV MUJOCO_GL=egl PYTHONPATH=/navrl/go2/python PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
CMD ["docker/closed_loop.sh"]
