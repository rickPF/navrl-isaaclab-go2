"""Plays a recording of a real Go2 to CMU's SLAM and to navrl_node, and checks what they make of it. No robot moves.

ros2 bag record /utlidar/cloud /utlidar/imu      # on the robot, while somebody walks it around
python3 cmu/recording.py recording.db3 [--calibration imu_calib_data.yaml] [--picture map.png]      # in the image of cmu/Dockerfile

Where the robot walked, there was no obstacle, so the map must be free there. The recording is played twice. The second time,
the navigation gets goals 2.5 m ahead on the way that the robot took, and its commands are compared with what the robot did.
"""

import argparse
import os
import signal
import sqlite3
import subprocess
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PointStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, PointCloud2

HALF_WIDTH, AHEAD = 0.155, 2.5  # of the robot; of the goals on its way [m]


def play(messages, way=None):
    """Starts the nodes, sends the messages as fast as they were recorded, and returns the poses, maps and commands."""
    share = get_package_share_directory("navrl_go2")
    params = yaml.safe_load(Path(share, "config", "go2.yaml").read_text())
    params["navrl"]["ros__parameters"]["camera"]["enabled"] = False
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(params, f)
    nodes = subprocess.Popen(["ros2", "launch", "navrl_go2", "go2.launch.py", "cmu_slam:=true", "bridge:=false", f"params:={f.name}"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    node, poses, maps, commands, k = rclpy.create_node("recording"), [], [], [], 0
    pubs = {"/utlidar/cloud": node.create_publisher(PointCloud2, "/utlidar/cloud", 10), "/utlidar/imu": node.create_publisher(Imu, "/utlidar/imu", 200)}
    goal = node.create_publisher(PointStamped, "way_point", 5)

    def on_pose(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        poses.append((time.time(), m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, p.x, p.y, p.z, np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))))

    def on_map(m):
        maps.append((time.time(), np.frombuffer(bytes(m.data), np.float32).reshape(-1, 3)[:, :2]))

    node.create_subscription(Odometry, "navrl/odom", on_pose, 100)
    node.create_subscription(PointCloud2, "navrl/map", on_map, 5)
    node.create_subscription(TwistStamped, "cmd_vel", lambda m: commands.append((time.time(), m.twist.linear.x, m.twist.linear.y)), qos_profile_sensor_data)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    time.sleep(5)
    start = time.time() - messages[0][0]
    for t, topic, data in messages:
        time.sleep(max(0.0, start + t - time.time()))
        pubs[topic].publish(data)
        passed = t - messages[0][0]
        if way is not None and passed > 3 + 0.5 * k:
            k += 1
            m = PointStamped()
            m.header.stamp, m.header.frame_id = node.get_clock().now().to_msg(), "map"
            m.point.x, m.point.y = map(float, way.at(way.length(passed) + AHEAD))
            goal.publish(m)
    time.sleep(0.5)
    executor.shutdown()
    node.destroy_node()
    os.killpg(nodes.pid, signal.SIGINT)
    try:
        nodes.wait(10)
    except subprocess.TimeoutExpired:
        os.killpg(nodes.pid, signal.SIGKILL)
    zero = start + messages[0][0]
    return np.array(poses) - [zero, zero, 0, 0, 0, 0], [(t - zero, m) for t, m in maps], np.array(commands) - [zero, 0, 0]


class Way:
    """Where the robot walked."""

    def __init__(self, poses):
        self.t, self.p = poses[::10, 0], poses[::10, 2:4]
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))]

    def length(self, t):
        return np.interp(t, self.t, self.s)

    def at(self, s):
        return np.stack([np.interp(s, self.s, self.p[:, i]) for i in (0, 1)], -1)


def check_map(poses, maps):
    way, end = Way(poses), poses[-1] - poses[0]
    print(f"The robot walked {way.s[-1]:.0f} m in {poses[-1, 0] - poses[0, 0]:.0f} s. At the end it was {np.hypot(*end[2:4]):.2f} m from the start, turned by "
          f"{np.rad2deg(np.arctan2(np.sin(end[5]), np.cos(end[5]))):.1f} degrees, {end[4]:+.2f} m high (that is an error if it came back).")
    late = 1000 * (poses[:, 0] - poses[:, 1])
    print(f"The poses came {np.median(late):.0f} ms after their time, {late.max():.0f} ms at most.")
    near = []
    for t, cells in maps:
        s = way.length(t) + np.arange(0.35, 3.0, 0.05)
        if t > 3 and s[-1] < way.s[-1] and len(cells):
            near.append(np.linalg.norm(way.at(s)[:, None] - cells, axis=2).min())
    print(f"In {np.mean(np.array(near) < HALF_WIDTH):.1%} of {len(near)} maps, something was in the way that the robot took on the next 3 m. "
          f"The nearest obstacle was {np.median(near):.2f} m beside this way (median).")


def check_commands(poses, commands, way):
    yaw = np.interp(commands[:, 0], poses[:, 0], np.unwrap(poses[:, 5]))
    v = np.stack([np.cos(yaw) * commands[:, 1] - np.sin(yaw) * commands[:, 2], np.sin(yaw) * commands[:, 1] + np.cos(yaw) * commands[:, 2]], 1)
    did = way.at(way.length(commands[:, 0] + 1)) - way.at(way.length(commands[:, 0]))  # within the next second
    use = (np.linalg.norm(did, axis=1) > 0.3) & (commands[:, 0] > 4)
    v, did = v[use], did[use]
    speed = np.linalg.norm(v, axis=1)
    angle = np.rad2deg(np.arccos(np.clip((v * did).sum(1) / np.maximum(speed * np.linalg.norm(did, axis=1), 1e-9), -1, 1)))[speed > 0.1]
    print(f"While the robot walked with {np.median(np.linalg.norm(did, axis=1)):.2f} m/s, the navigation wanted {np.median(speed):.2f} m/s. It wanted to stand still in "
          f"{np.mean(speed < 0.1):.1%} of the time. The directions differed by {np.median(angle):.0f} degrees (median), and by more than 45 degrees in {np.mean(angle > 45):.1%}.")


def picture(poses, maps, path, scale=40):
    import cv2

    cells = Counter(tuple(c) for _, m in maps for c in np.round(m / 0.1).astype(int))
    cells = np.array([c for c, n in cells.items() if n >= 5])  # there for a second or longer
    lo = np.minimum(0.1 * cells.min(0), poses[:, 2:4].min(0)) - 0.5
    hi = np.maximum(0.1 * cells.max(0), poses[:, 2:4].max(0)) + 0.5
    pixel = lambda p: np.round(np.stack([p[..., 0] - lo[0], hi[1] - p[..., 1]], -1) * scale).astype(np.int32)  # noqa: E731
    img = np.full((*pixel(np.array([hi[0], lo[1]]))[::-1], 3), 255, np.uint8)
    for a in pixel(0.1 * cells):
        cv2.rectangle(img, a - scale // 20, a + scale // 20, (128, 114, 107), -1)
    way = pixel(poses[:, 2:4])
    cv2.polylines(img, [way], False, (235, 99, 37), 4, cv2.LINE_AA)
    cv2.circle(img, way[0].tolist(), 12, (235, 99, 37), -1, cv2.LINE_AA)
    cv2.rectangle(img, (way[-1] - 10).tolist(), (way[-1] + 10).tolist(), (235, 99, 37), -1)
    corner = np.array([scale // 2, img.shape[0] - scale // 2])
    cv2.line(img, corner.tolist(), (corner + [5 * scale, 0]).tolist(), (0, 0, 0), 3)
    cv2.putText(img, "5 m", (corner + [2 * scale, -10]).tolist(), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", help="file .db3 of ros2 bag, with /utlidar/cloud and /utlidar/imu")
    ap.add_argument("--calibration", help="imu_calib_data.yaml of this robot, from CMU's calibrate_imu")
    ap.add_argument("--picture", help="png of the map and of the way")
    a = ap.parse_args()
    if a.calibration:
        place = Path.home() / "Desktop" / "imu_calib_data.yaml"  # where CMU's programs look for it
        place.parent.mkdir(exist_ok=True)
        place.write_text(Path(a.calibration).read_text())
    db = sqlite3.connect(f"file:{a.recording}?mode=ro&immutable=1", uri=True)
    topics = dict(db.execute("select id, name from topics where name in ('/utlidar/cloud', '/utlidar/imu')"))
    messages = [(1e-9 * t, topics[k], data) for t, k, data in db.execute("select timestamp, topic_id, data from messages order by timestamp") if k in topics]
    rclpy.init()
    poses, maps, _ = play(messages)
    check_map(poses, maps)
    if a.picture:
        picture(poses, maps, a.picture)
    way = Way(poses)
    poses, _, commands = play(messages, way)
    check_commands(poses, commands, way)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
