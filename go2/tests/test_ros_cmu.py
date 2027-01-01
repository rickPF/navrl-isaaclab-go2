"""What the nodes do for programs like those of CMU's autonomy_stack_go2: a SLAM with a clock of its own, and a route planner that
needs the height of each point and repeats its waypoints. This test plays both of them. Runs only where the nodes are installed, as
in the image navrl-go2:sim."""

import os
import signal
import subprocess
import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
if subprocess.run(["ros2", "pkg", "prefix", "navrl_go2"], capture_output=True).returncode:
    pytest.skip("navrl_go2 is not installed", allow_module_level=True)
from ament_index_python.packages import get_package_share_directory  # noqa: E402
from geometry_msgs.msg import PointStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import CameraInfo, PointCloud2, PointField  # noqa: E402
from std_msgs.msg import Empty, UInt8  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

AHEAD = 0.4  # the clock of the SLAM [s]
GOAL = (6.0, 1.0)


class Programs:
    """A robot that stands still in front of a wall, 3 m away."""

    def __init__(self, folder):
        env = {**os.environ, "ROS_LOCALHOST_ONLY": "1", "ROS_DOMAIN_ID": "78"}
        os.environ.update(env)
        share, mission = get_package_share_directory("navrl_go2"), folder / "mission.yaml"
        mission.write_text(f"frame: odom\nsteps: [{{goto: [{GOAL[0]}, {GOAL[1]}]}}]\n")
        run = lambda *a: subprocess.Popen(["ros2", "run", "navrl_go2", a[0], "--ros-args", "--params-file", f"{share}/config/go2.yaml", *a[1:]], env=env,  # noqa: E731
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        self.nodes = [run("navrl_node", "--params-file", f"{share}/config/cmu_slam.yaml", "-p", f"policy:={share}/models/navrl_policy.bin",
                          "-r", "__node:=navrl", "-r", "odometry:=/state_estimation", "-r", "points:=/registered_scan"),
                      run("mission_node", "-p", "route_planner:=true", "-p", f"mission:={mission}", "-r", "__node:=mission")]
        rclpy.init()
        self.node = n = rclpy.create_node("programs")
        self.odom = n.create_publisher(Odometry, "/state_estimation", 50)
        self.scan = n.create_publisher(PointCloud2, "/registered_scan", 5)
        self.info = n.create_publisher(CameraInfo, "colour_info", 5)
        self.route = n.create_publisher(PointStamped, "route/way_point", 5)
        self.click = n.create_publisher(PointStamped, "goal_point", 5)
        self.state, self.ages, self.clouds, self.to_robot, self.to_planner, self.forget = None, [], [], [], [], []
        n.create_subscription(UInt8, "navrl/state", lambda m: setattr(self, "state", m.data), qos_profile_sensor_data)
        n.create_subscription(Odometry, "navrl/odom", lambda m: self.ages.append(self.now() - m.header.stamp.sec - 1e-9 * m.header.stamp.nanosec), 5)
        n.create_subscription(PointCloud2, "navrl/cloud", self.clouds.append, 5)
        n.create_subscription(PointStamped, "way_point", lambda m: self.to_robot.append((m.point.x, m.point.y)), 20)
        n.create_subscription(PointStamped, "goal_point", lambda m: self.to_planner.append((m.point.x, m.point.y)), 20)
        n.create_subscription(Empty, "reset_visibility_graph", self.forget.append, 5)
        rng, h = np.random.default_rng(0), -0.31  # height of the floor in the frame of the SLAM, whose origin is the lidar
        self.points = np.r_[np.c_[rng.uniform(-3, 3, (3000, 2)), np.full(3000, h)], np.c_[np.full(800, 3.0), rng.uniform(-3, 3, 800), h + rng.uniform(0, 2, 800)]].astype(np.float32)

    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def wait(self, seconds, until=lambda: False, waypoint=None):
        """The SLAM gives 50 poses and 10 clouds per second, and the route planner sends its waypoint five times per second."""
        end, k = time.time() + seconds, 0
        while time.time() < end and not until():
            m = Odometry()
            t = self.now() + AHEAD
            m.header.stamp.sec, m.header.stamp.nanosec, m.header.frame_id = int(t), int(t % 1 * 1e9), "camera_init"
            m.pose.pose.orientation.w = 1.0
            if k % 5 == 0:
                c = PointCloud2(height=1, width=len(self.points), point_step=12, row_step=12 * len(self.points), is_dense=True, data=self.points.tobytes())
                c.header, c.fields = m.header, [PointField(name=a, offset=4 * j, datatype=PointField.FLOAT32, count=1) for j, a in enumerate("xyz")]
                self.scan.publish(c)
                self.info.publish(CameraInfo(k=[617.0, 0.0, 423.5, 0.0, 617.0, 239.5, 0.0, 0.0, 1.0], width=848, height=480))
            self.odom.publish(m)
            if waypoint is not None and k % 10 == 0:
                self.send(self.route, waypoint)
            k += 1
            step = time.time() + 0.02
            while time.time() < step:
                rclpy.spin_once(self.node, timeout_sec=0.005)
        return until()

    def send(self, publisher, point):
        m = PointStamped()
        m.header.stamp, m.header.frame_id = self.node.get_clock().now().to_msg(), "map"
        m.point.x, m.point.y = map(float, point)
        publisher.publish(m)

    def call(self, name):
        c = self.node.create_client(Trigger, f"mission/{name}")
        assert c.wait_for_service(20)
        for _ in range(20):
            f = c.call_async(Trigger.Request())
            self.wait(1, f.done)
            if f.result().success:
                return
        raise AssertionError(f.result().message)

    def close(self):
        for p in self.nodes:
            os.killpg(p.pid, signal.SIGKILL)
        self.node.destroy_node()
        rclpy.shutdown()


@pytest.fixture(scope="module")
def programs(tmp_path_factory):
    p = Programs(tmp_path_factory.mktemp("cmu"))
    yield p
    p.close()


def test_poses_get_our_time(programs):
    """The images of the camera have the time of this computer. Without this, the robot looked for each image at a wrong pose."""
    p = programs
    assert p.wait(30, lambda: p.state == 0)
    p.ages.clear()
    p.wait(1)
    assert len(p.ages) > 20 and -0.001 < np.median(p.ages) < 0.08


def test_points_for_a_route_planner(programs):
    """They are where the SLAM saw them, with their height above the floor. The robot can walk under things above 0.6 m."""
    p = programs
    assert p.wait(10, lambda: len(p.clouds) > 1)
    c = p.clouds[-1]
    assert c.header.frame_id == "map" and [f.name for f in c.fields] == ["x", "y", "z", "intensity"]
    a = np.frombuffer(bytes(c.data), np.float32).reshape(-1, 4)
    assert np.allclose(a[0], [-0.28, 0, -0.31, 0], atol=0.02)  # the floor under the robot, whose lidar is 0.28 m in front of its middle
    assert all(np.linalg.norm(p.points - q, axis=1).min() < 0.01 for q in a[1::20, :3])
    assert np.allclose(a[:, 3], a[:, 2] + 0.31, atol=0.02) and a[:, 3].max() < 0.6
    wall = a[:, 0] > 2.99
    assert wall.sum() > 50 and (~wall).sum() > 500


def test_waypoints_reach_the_robot_only_on_its_way(programs):
    p = programs
    assert p.wait(30, lambda: p.state == 0)
    p.to_robot.clear()
    p.wait(1, waypoint=(2.5, 0.0))
    assert not p.to_robot  # nobody has set a goal
    p.call("start")
    assert p.wait(3, lambda: p.to_planner) and np.allclose(p.to_planner[-1], GOAL)
    assert p.wait(3, lambda: p.to_robot, waypoint=(2.5, 0.0)) and np.allclose(p.to_robot[-1], (2.5, 0.0)) and p.wait(3, lambda: p.state == 1)
    p.to_robot.clear()
    assert p.wait(3, lambda: p.to_robot, waypoint=(GOAL[0] - 0.5, GOAL[1])) and np.allclose(p.to_robot[-1], GOAL)  # moved by the planner
    p.call("stop")
    p.wait(0.3)
    p.to_robot.clear()
    p.wait(1, waypoint=GOAL)
    assert not p.to_robot and p.state == 0
    p.send(p.click, (3.0, 0.0))  # a goal from somebody else, without a mission
    p.wait(0.3)
    assert p.wait(3, lambda: p.to_robot, waypoint=(2.5, 0.0)) and np.allclose(p.to_robot[-1], (2.5, 0.0))


def test_a_route_planner_without_a_way_has_to_make_its_map_anew(programs):
    """It sends the place of the robot then, once. The robot would stand still for ever."""
    p = programs
    p.call("stop")
    p.call("start")
    assert p.wait(5, lambda: p.state == 1, waypoint=(2.5, 0.0)) and not p.forget
    p.to_planner.clear()
    p.send(p.route, (-0.28, 0.0))
    assert not p.wait(7, lambda: p.forget) and p.state in (0, 2) and 4 <= len(p.to_planner) <= 8  # it gets the goal again every second
    assert p.wait(3, lambda: p.forget)
    assert p.wait(5, lambda: p.state == 1, waypoint=(2.5, 0.0))
    p.wait(9, waypoint=(2.5, 0.0))
    assert len(p.forget) == 1
    p.call("stop")
