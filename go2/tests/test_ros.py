"""The ROS nodes of navigation and missions, without a simulator. Runs only where they are installed, as in the image navrl-go2:sim."""

import os
import signal
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
if subprocess.run(["ros2", "pkg", "prefix", "navrl_go2"], capture_output=True).returncode:
    pytest.skip("navrl_go2 is not installed", allow_module_level=True)
from geometry_msgs.msg import PointStamped, TwistStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import CameraInfo, Imu, PointCloud2, PointField  # noqa: E402
from std_msgs.msg import UInt8  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

IDLE, ACTIVE = 0, 1


class Bench:
    """The nodes, and a robot that stands still on an empty floor."""

    def __init__(self, mission):
        env = {**os.environ, "ROS_LOCALHOST_ONLY": "1", "ROS_DOMAIN_ID": "77"}
        os.environ.update(env)
        self.launch = subprocess.Popen(["ros2", "launch", "navrl_go2", "go2.launch.py", "bridge:=false", f"mission:={mission}"], env=env,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        rclpy.init()
        self.node = n = rclpy.create_node("bench")
        self.odom = n.create_publisher(Odometry, "/Odometry", 20)
        self.points = n.create_publisher(PointCloud2, "/livox/lidar", 5)
        self.info = n.create_publisher(CameraInfo, "/camera/camera/color/camera_info", 5)
        self.goal = n.create_publisher(PointStamped, "way_point", 5)
        self.drive = n.create_publisher(TwistStamped, "navrl/drive", 5)
        self.state, self.goals = None, []
        n.create_subscription(UInt8, "navrl/state", lambda m: setattr(self, "state", m.data), qos_profile_sensor_data)
        n.create_subscription(PointStamped, "way_point", lambda m: self.goals.append(m), 5)
        rng = np.random.default_rng(0)  # the floor, seen from 0.4 m above it by a sensor that is tilted forwards by 13 degrees
        p = np.c_[rng.uniform(-3, 3, (4000, 2)), np.full(4000, -0.443)]
        c, s = np.cos(np.deg2rad(13.0)), np.sin(np.deg2rad(13.0))
        self.cloud = (p @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]).T).astype(np.float32)

    def stamp(self, ago=0.0):
        return (self.node.get_clock().now() - rclpy.duration.Duration(seconds=ago)).to_msg()

    def wait(self, seconds, until=lambda: False):
        end = time.time() + seconds
        while time.time() < end and not until():
            m = Odometry()
            m.header.stamp, m.header.frame_id, m.pose.pose.orientation.w = self.stamp(), "camera_init", 1.0
            self.odom.publish(m)
            i = CameraInfo(k=[617.0, 0.0, 423.5, 0.0, 617.0, 239.5, 0.0, 0.0, 1.0], width=848, height=480)
            self.info.publish(i)
            c = PointCloud2(height=1, width=len(self.cloud), point_step=12, row_step=12 * len(self.cloud), is_dense=True, data=self.cloud.tobytes())
            c.header.stamp, c.header.frame_id = self.stamp(0.05), "livox_frame"
            c.fields = [PointField(name=k, offset=4 * j, datatype=PointField.FLOAT32, count=1) for j, k in enumerate("xyz")]
            self.points.publish(c)
            step = time.time() + 0.05
            while time.time() < step:
                rclpy.spin_once(self.node, timeout_sec=0.01)
        return until()

    def send(self, what, ago):
        m = PointStamped() if what == "goal" else TwistStamped()
        m.header.stamp = self.stamp(ago)
        if what == "goal":
            m.point.x = 2.0
        (self.goal if what == "goal" else self.drive).publish(m)

    def close(self):
        os.killpg(self.launch.pid, signal.SIGINT)
        try:
            self.launch.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(self.launch.pid, signal.SIGKILL)
        self.node.destroy_node()
        rclpy.shutdown()


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    path = tmp_path_factory.mktemp("ros") / "mission.yaml"
    path.write_text("frame: odom\nsteps: [{goto: [2.0, 0.0]}]\n")
    b = Bench(path)
    yield b
    b.close()


def test_order_of_goals_and_velocities(bench):
    """If the navigation is late, a goal and a velocity can wait at the same time, and it may read the newer one first. The
    older one must not cancel it: the robot stood still for ever, or it would walk on after the mission was stopped."""
    assert bench.wait(30, lambda: bench.state == IDLE)
    bench.send("goal", ago=0.0)
    bench.send("drive", ago=0.1)
    assert bench.wait(3, lambda: bench.state == ACTIVE)
    assert not bench.wait(1, lambda: bench.state == IDLE)
    bench.send("drive", ago=0.0)  # a velocity that is newer cancels the goal
    assert bench.wait(3, lambda: bench.state == IDLE)
    bench.send("drive", ago=0.0)
    bench.send("goal", ago=0.1)
    bench.wait(1)
    assert bench.state == IDLE


def test_lost_goal_is_sent_again(bench):
    """For example because navrl_node was started again."""
    start = bench.node.create_client(Trigger, "mission/start")
    assert start.wait_for_service(20)
    assert bench.wait(20, lambda: bench.state == IDLE)
    bench.goals.clear()
    for _ in range(20):
        f = start.call_async(Trigger.Request())
        bench.wait(1, f.done)
        if f.result().success:
            break
    assert f.result().success, f.result().message
    assert bench.wait(3, lambda: bench.state == ACTIVE) and len(bench.goals) == 1
    bench.wait(1.5)
    assert len(bench.goals) == 1  # not without need
    bench.send("drive", ago=0.0)
    assert bench.wait(3, lambda: len(bench.goals) == 2) and bench.wait(1, lambda: bench.state == ACTIVE)


def test_the_simulated_robot_reads_every_message(bench):
    """It once read only one message of each topic per step. On a slow computer, more came, and its newest one was 0.9 s old."""
    ros_robot = pytest.importorskip("sim.ros_robot")
    robot = ros_robot.Wire(SimpleNamespace(t=0.0, robot=None))
    pub = bench.node.create_publisher(ros_robot.Request, "/api/sport/request", 20)
    assert bench.wait(10, lambda: pub.get_subscription_count() > 0)
    m = ros_robot.Request()
    m.header.identity.api_id = 1
    for _ in range(15):
        pub.publish(m)
    time.sleep(0.5)
    robot.receive(0.0)
    assert robot.requests == {1: 15}
    robot.destroy_node()
