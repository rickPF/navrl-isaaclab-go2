"""Navigation, docking and the bridge to the Go2, with FAST-LIO and the drivers of the sensors if wanted.

ros2 launch navrl_go2 go2.launch.py fast_lio:=true drivers:=true mission:=/path/to/mission.yaml

With programs of CMU's autonomy_stack_go2 (cmu/Dockerfile installs them):

ros2 launch navrl_go2 go2.launch.py cmu_slam:=true      # its SLAM with the robot's own lidar, in place of FAST-LIO
ros2 launch navrl_go2 go2.launch.py fast_lio:=true cmu_route:=true      # its route planner, for goals on /goal_point and for missions
"""

from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue

SHARE = Path(get_package_share_directory("navrl_go2"))
TOPICS = {  # argument: (default, what it is)
    "odometry": ("/Odometry", "nav_msgs/Odometry"),
    "points": ("/livox/lidar", "points of the Mid-360"),
    "imu": ("/livox/imu", "sensor_msgs/Imu of the Mid-360"),
    "depth": ("/camera/camera/depth/image_rect_raw", "depth image of the D435i"),
    "depth_info": ("/camera/camera/depth/camera_info", ""),
    "colour": ("/camera/camera/color/image_raw", "colour image of the D435i, for docking"),
    "colour_info": ("/camera/camera/color/camera_info", ""),
}


def nodes(context):
    get = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    lio, slam, route = (get(name) == "true" for name in ("fast_lio", "cmu_slam", "cmu_route"))
    if lio and slam:
        raise RuntimeError("fast_lio and cmu_slam both give the odometry. Choose one of them.")
    topics = {name: get(name) for name in TOPICS} | ({"odometry": "/state_estimation", "points": "/registered_scan"} if slam else {})
    remap, changes = list(topics.items()), [str(SHARE / "config" / "cmu_slam.yaml")] if slam else []
    clock = {"use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)}
    out = [
        Node(package="navrl_go2", executable="navrl_node", name="navrl", output="screen", remappings=remap,
             parameters=[get("params"), clock, {"policy": str(SHARE / "models" / "navrl_policy.bin")},
                         # FAST-LIO reads the points only in the format of Livox, and there is one driver for both.
                         {"lidar.format": "livox"} if lio else {}] + changes),
        Node(package="navrl_go2", executable="mission_node", name="mission", output="screen", remappings=remap,
             parameters=[get("params"), clock, {"mission": get("mission"), "taught_file": get("taught_file"), "route_planner": route,
                                                "autostart": ParameterValue(LaunchConfiguration("autostart"), value_type=bool)}] + changes),
    ]
    if get("bridge") == "true":
        if not (Path(get_package_prefix("navrl_go2")) / "lib" / "navrl_go2" / "go2_bridge").exists():
            raise RuntimeError("go2_bridge was not built: unitree_api and unitree_go were missing. Use bridge:=false for another robot.")
        out.append(Node(package="navrl_go2", executable="go2_bridge", name="go2_bridge", output="screen", parameters=[get("params"), clock]))
    if lio:
        out.append(Node(package="fast_lio", executable="fastlio_mapping", output="log", parameters=[str(SHARE / "config" / "fast_lio_mid360.yaml"), clock]))
    if slam:
        mapping = AnyLaunchDescriptionSource(f"{get_package_share_directory('point_lio_unilidar')}/launch/mapping_utlidar.launch")
        out.append(GroupAction([SetParameter("use_sim_time", get("use_sim_time") == "true"),
                                IncludeLaunchDescription(mapping, launch_arguments={"rviz": "false"}.items()),
                                Node(package="tf2_ros", executable="static_transform_publisher", arguments=["--frame-id", "map", "--child-frame-id", "camera_init"])]))
    if route:
        # Without localPlanner and pathFollower: navrl_node takes their place. And without the terrain analysis. That one takes the
        # lowest points of a place for the floor: a Mid-360 on the back does not see the floor beside a wall, so there were holes in
        # the walls. And places without points are obstacles for it: the lidar in the head does not see the floor behind the
        # robot, so there were walls where nothing is. navrl_node knows the height of each point.
        inputs = {"odom_world": "navrl/odom", "way_point": "route/way_point"} | dict.fromkeys(("terrain_cloud", "terrain_local_cloud", "scan_cloud"), "navrl/cloud")
        out.append(Node(package="far_planner", executable="far_planner", name="far_planner", output="log",
                        parameters=[f"{get_package_share_directory('far_planner')}/config/default.yaml", clock,
                                    {"vehicle_height": 0.32,  # of navrl/odom above the floor, as floor.stand_height
                                     "g_planner/converge_distance": 0.4}],  # navrl_node stops 0.3 m from a goal
                        remappings=[(f"/{a}", f"/{b}") for a, b in inputs.items()]))
    if get("drivers") == "true" and not slam:
        out.append(Node(package="livox_ros_driver2", executable="livox_ros_driver2_node", output="screen", parameters=[
            {"xfer_format": 1 if lio else 0, "multi_topic": 0, "data_src": 0, "publish_freq": 10.0, "output_data_type": 0,
             "frame_id": "livox_frame", "user_config_path": get("livox_config")}]))
    if get("drivers") == "true":
        out.append(Node(package="realsense2_camera", executable="realsense2_camera_node", namespace="camera", name="camera", output="screen",
                        parameters=[str(SHARE / "config" / "realsense.yaml")]))
    return out


def generate_launch_description():
    args = [
        DeclareLaunchArgument("params", default_value=str(SHARE / "config" / "go2.yaml")),
        DeclareLaunchArgument("mission", default_value=str(SHARE / "config" / "mission_example.yaml")),
        DeclareLaunchArgument("taught_file", default_value="~/.ros/navrl_go2_dock.yaml"),
        DeclareLaunchArgument("autostart", default_value="false", description="start the mission as soon as all data arrive"),
        DeclareLaunchArgument("bridge", default_value="true", description="send the commands to the sport service of the Go2"),
        DeclareLaunchArgument("fast_lio", default_value="false", description="start FAST-LIO, too"),
        DeclareLaunchArgument("cmu_slam", default_value="false", description="start the SLAM of CMU's autonomy_stack_go2 with the robot's own lidar"),
        DeclareLaunchArgument("cmu_route", default_value="false", description="start its route planner (FAR planner), too"),
        DeclareLaunchArgument("drivers", default_value="false", description="start the drivers of the Mid-360 and the D435i, too"),
        DeclareLaunchArgument("livox_config", default_value=str(SHARE / "config" / "mid360.json"), description="IP addresses of the Mid-360"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
    ] + [DeclareLaunchArgument(k, default_value=v, description=d) for k, (v, d) in TOPICS.items()]
    return LaunchDescription(args + [OpaqueFunction(function=nodes)])
