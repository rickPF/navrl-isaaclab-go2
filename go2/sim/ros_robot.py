"""The simulated Go2 as a ROS 2 node, with the topics of the real robot and its sensors, to test the ROS nodes.

python3 -m sim.ros_robot --mission config/mission_example.yaml [--seed 0] [--person careful] [--battery 60]

It publishes what livox_ros_driver2, FAST-LIO, realsense2_camera and the robot publish, and does what the sport service
of the robot does. It ends when the mission ends, and returns 0 if the mission was completed. docker/closed_loop.sh
starts it together with go2.launch.py.

--interface fast_lio   as FAST-LIO: 10 poses per second, in the frame of the first pose of the lidar's IMU (default)
--interface livox      no odometry, and the points in the format of Livox: FAST-LIO itself must run (closed_loop.sh does that)
--interface registered odometry with 50 Hz in a level frame and points in the same frame (/state_estimation and
                       /registered_scan), as in the autonomy stacks of CMU
--interface utlidar    no Mid-360 and no odometry, but the robot's own lidar (/utlidar/cloud and /utlidar/imu): the SLAM of
                       CMU's autonomy_stack_go2 must run (closed_loop.sh does that in the image of cmu/Dockerfile)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np

from .dock import DockWorld, building, dock_config, load, room
from .episode import SIM_DT, STEP, Options, rpy_mat
from .placement import LIDAR_PITCH, LIDAR_POS
from .sensors import L1, mat_quat, quat_mat
from .world import Scene

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2, PointField
from std_msgs.msg import String, UInt8
from unitree_api.msg import Request
from unitree_go.msg import LowState

T0 = 1000.0  # time at the start [s]
LIDAR_R = rpy_mat(0, np.deg2rad(LIDAR_PITCH), 0)
IMU_POS = np.array(LIDAR_POS) + LIDAR_R @ [0.011, 0.02329, -0.04412]  # the IMU inside the Mid-360 (manual of the Mid-360)
POINT = np.dtype({"names": ["x", "y", "z", "intensity", "tag", "line", "timestamp"], "formats": ["<f4"] * 4 + ["u1", "u1", "<f8"],
                  "offsets": [0, 4, 8, 12, 16, 17, 18], "itemsize": 26})
# The robot's own lidar. The origin of the pose that CMU's SLAM gives (extrinsic_T in its utlidar.yaml, axes as the body):
L1_POINT = np.dtype({"names": ["x", "y", "z", "intensity", "ring", "time"], "formats": ["<f4"] * 4 + ["<u2", "<f4"],
                     "offsets": [0, 4, 8, 16, 20, 24], "itemsize": 32})
L1_IMU_POS = L1.pos + [-0.007698, -0.014655, 0.046825 + 0.00667]
# The gyroscope of the L1 feels a part of the turning about the vertical axis in its other axes. These are the values that
# transform_everything.py removes if the robot was not calibrated.
L1_LEAK = np.array([-0.15, 0.28, 0.0])


class Wire(Node):
    """Takes the place of the navigator and of the docking in the simulation: it publishes what they would get."""

    def __init__(self, world, interface="fast_lio"):
        super().__init__("simulated_go2")
        self.w, self.interface = world, interface
        self.start, self.truth, self.delays = None, [], []  # truth: time, position and orientation of the last 0.4 s
        self.way, self.poses = [], []  # time, x, y and heading for the whole time: the true ones, and those of navrl/odom
        s = qos_profile_sensor_data
        self.clock = self.create_publisher(Clock, "/clock", 10)
        if interface == "livox":
            from livox_ros_driver2.msg import CustomMsg, CustomPoint

            self.Custom, self.Point = CustomMsg, CustomPoint
            self.points = self.create_publisher(CustomMsg, "/livox/lidar", 20)
            self.create_subscription(Odometry, "/Odometry", self.on_lio, 20)
        elif interface == "utlidar":
            self.points = self.create_publisher(PointCloud2, "/utlidar/cloud", 10)
        else:
            level = interface == "registered"
            self.odom = self.create_publisher(Odometry, "/state_estimation" if level else "/Odometry", 20)
            self.points = self.create_publisher(PointCloud2, "/registered_scan" if level else "/livox/lidar", s)
        self.imu = self.create_publisher(Imu, "/utlidar/imu" if interface == "utlidar" else "/livox/imu", 200)  # reliable, as the driver of Livox
        self.depth = self.create_publisher(Image, "/camera/camera/depth/image_rect_raw", s)
        self.depth_info = self.create_publisher(CameraInfo, "/camera/camera/depth/camera_info", s)
        self.colour = self.create_publisher(Image, "/camera/camera/color/image_raw", s)
        self.colour_info = self.create_publisher(CameraInfo, "/camera/camera/color/camera_info", s)
        self.low = self.create_publisher(LowState, "/lf/lowstate", 5)
        self.create_subscription(Request, "/api/sport/request", self.on_request, 20)
        self.create_subscription(String, "mission/status", self.on_status, 10)
        self.create_subscription(UInt8, "navrl/state", self.on_state, 10)
        self.create_subscription(Odometry, "navrl/odom", self.on_pose, 50)
        self.locked, self.t_move, self.status, self.requests = False, -1e9, "", {}
        self.state, self.asides = 0, 0  # how often it had to step aside for somebody
        self.attempts = []  # at which attempt it lay down on the dock, for each docking
        self.handled = 0
        self.executor_ = SingleThreadedExecutor()
        self.executor_.add_node(self)

    @staticmethod
    def stamp(t):
        t = T0 + t
        m = Clock().clock
        m.sec = int(t)
        m.nanosec = int((t - int(t)) * 1e9)
        return m

    # ---- what the sensors measure

    def in_start_frame(self, r, x):
        """A pose of the IMU in the frame it had at the start."""
        if self.start is None:
            self.start = r, x
        r0, x0 = self.start
        return r0.T @ r, r0.T @ (x - x0)

    def add_odometry(self, t, p, q):
        if self.interface in ("livox", "utlidar"):
            return
        m = Odometry()
        m.header.stamp, m.header.frame_id, m.child_frame_id = self.stamp(t), "camera_init", "body"
        r = quat_mat(q)
        if self.interface == "registered":  # the pose of the lidar in a level frame
            m.header.frame_id, m.child_frame_id = "map", "sensor"
            r, x = r @ LIDAR_R, p + r @ np.array(LIDAR_POS)
        else:
            r, x = self.in_start_frame(r @ LIDAR_R, p + r @ IMU_POS)
        o = m.pose.pose
        o.position.x, o.position.y, o.position.z = map(float, x)
        o.orientation.w, o.orientation.x, o.orientation.y, o.orientation.z = map(float, mat_quat(r))
        self.odom.publish(m)

    def on_lio(self, m):
        """How late the poses of FAST-LIO come [s]."""
        self.handled += 1
        self.delays.append(self.w.t + T0 - m.header.stamp.sec - 1e-9 * m.header.stamp.nanosec)

    def on_pose(self, m):
        """The pose of the body that navrl_node gives. With CMU's SLAM, also how late it comes: the clock of that SLAM is wrong."""
        self.handled += 1
        t, p, q = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec - T0, m.pose.pose.position, m.pose.pose.orientation
        self.poses.append((t, p.x, p.y, np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))))
        if self.interface == "utlidar":
            self.delays.append(self.w.t - t)

    def pose_errors(self):
        """Errors of the poses of navrl_node [m, deg]. First the whole way is laid over the true one so that it fits best. Without that,
        the pose at the start would count most: if it is 2 deg wrong, that makes 70 cm at the other end of a building."""
        truth, poses = np.array(self.way), np.array(self.poses)
        truth = truth[np.searchsorted(truth[:, 0], poses[:, 0]).clip(0, len(truth) - 1)]
        a, b = ((x[:, 1] + 1j * x[:, 2]) - (x[:, 1] + 1j * x[:, 2]).mean() for x in (truth, poses))
        turn = np.angle((a * b.conj()).sum())
        return np.stack([np.abs(b * np.exp(1j * turn) - a), np.abs(np.rad2deg(np.angle(np.exp(1j * (poses[:, 3] + turn - truth[:, 3])))))], 1)

    def add_l1_imu(self, t, w, acc):
        """In the axes of the L1: transform_everything.py turns them back (theta there)."""
        rng, c, s = self.w.rng, np.cos(np.deg2rad(15.1)), np.sin(np.deg2rad(15.1))
        turn = np.array([[c, 0, s], [0, -1, 0], [s, 0, -c]])
        for i in range(len(w)):
            m = Imu()
            m.header.stamp, m.header.frame_id = self.stamp(t + (i + 1 - len(w)) * SIM_DT), "utlidar_imu"
            v, a = turn @ (w[i] + L1_LEAK * w[i][2]), turn @ (acc[i] + rng.normal(0, 0.05, 3))
            m.orientation.w = 1.0
            m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = map(float, v)
            m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, a)
            self.imu.publish(m)

    def add_l1(self, t, points, offsets):
        a = np.zeros(len(points), L1_POINT)
        a["x"], a["y"], a["z"] = points.T
        a["intensity"], a["time"] = 100.0, offsets
        self.points.publish(self.cloud(self.stamp(t), "utlidar_lidar", a))

    @staticmethod
    def cloud(stamp, frame, a):
        m = PointCloud2()
        m.header.stamp, m.header.frame_id = stamp, frame
        m.height, m.width, m.point_step, m.row_step, m.is_dense = 1, len(a), a.itemsize, a.itemsize * len(a), True
        kinds = {"<f4": PointField.FLOAT32, "<f8": PointField.FLOAT64, "<u2": PointField.UINT16, "|u1": PointField.UINT8}
        m.fields = [PointField(name=n, offset=o, datatype=kinds[d.str], count=1) for n, (d, o) in a.dtype.fields.items()]
        m.data = a.tobytes()
        return m

    def add_gyro(self, t, w):
        if self.interface == "utlidar":
            return
        rng, acc = self.w.rng, self.w.robot.acc
        for i in range(len(w)):
            m = Imu()
            m.header.stamp, m.header.frame_id = self.stamp(t + (i + 1 - len(w)) * SIM_DT), "livox_frame"
            v, a = LIDAR_R.T @ w[i], acc[i] / 9.81 + rng.normal(0, 0.005, 3)  # the driver of Livox gives multiples of g
            m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = map(float, v)
            m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, a)
            self.imu.publish(m)

    def add_lidar(self, t, points, offsets):
        if self.interface == "livox":
            m = self.Custom()
            m.header.stamp, m.header.frame_id = self.stamp(t), "livox_frame"
            m.timebase, m.point_num = int((T0 + t) * 1e9), len(points)
            ns = np.round(1e9 * offsets.astype(np.float64)).astype(np.int64)
            m.points = [self.Point(offset_time=int(o), x=x, y=y, z=z, reflectivity=100, tag=16, line=i % 4)
                        for i, (o, (x, y, z)) in enumerate(zip(ns, points.tolist()))]
            self.points.publish(m)
            return
        t_end = t + float(offsets.max())
        if self.interface == "registered":  # each point with the pose of its own time, then the error of the odometry
            out, o = np.empty_like(points), self.w.odom
            c, s = np.cos(o.yaw), np.sin(o.yaw)
            for dt in np.unique(offsets):
                _, p, r = min(self.truth, key=lambda q: abs(q[0] - t - dt))
                k = offsets == dt
                out[k] = ((points[k] @ LIDAR_R.T + LIDAR_POS) @ r.T + p) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + o.p
            points = out
        a = np.zeros(len(points), POINT)
        a["x"], a["y"], a["z"] = points.T
        a["timestamp"] = (T0 + t + offsets) * 1e9
        self.points.publish(self.cloud(self.stamp(t_end), "map", a) if self.interface == "registered" else self.cloud(self.stamp(t), "livox_frame", a))

    @staticmethod
    def info(stamp, w, h, fx, fy, cx, cy):
        m = CameraInfo()
        m.header.stamp, m.width, m.height, m.distortion_model, m.d = stamp, w, h, "plumb_bob", [0.0] * 5
        m.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        return m

    def add_depth(self, t, z, fx, fy, cx, cy):
        m = Image()
        m.header.stamp, m.height, m.width = self.stamp(t), z.shape[0], z.shape[1]
        m.encoding, m.step = "16UC1", 2 * z.shape[1]
        m.data = np.clip(1000 * z, 0, 65535).astype("<u2").tobytes()
        self.depth_info.publish(self.info(m.header.stamp, m.width, m.height, float(fx), float(fy), float(cx), float(cy)))
        self.depth.publish(m)

    def add_image(self, t, g):
        m, k = Image(), self.w.colour.K
        m.header.stamp, m.height, m.width = self.stamp(t), g.shape[0], g.shape[1]
        m.encoding, m.step, m.data = "rgb8", 3 * g.shape[1], np.repeat(g[:, :, None], 3, 2).tobytes()
        self.colour_info.publish(self.info(m.header.stamp, m.width, m.height, *map(float, (k[0, 0], k[1, 1], k[0, 2], k[1, 2]))))
        self.colour.publish(m)

    def receive(self, seconds):
        """Waits for this long, and then handles every message that is there. If some were left on a slow computer, more
        and more of them would wait, and the robot would obey its commands late. The executor looks for messages once,
        handles them one by one and then finds none left, although more may have come. So only the second time counts."""
        end, idle = time.time() + seconds, 0
        while time.time() < end or idle < 2:
            before = self.handled
            self.executor_.spin_once(timeout_sec=0.0)
            idle = idle + 1 if self.handled == before else 0

    # ---- the sport service of the robot

    def on_request(self, m):
        self.handled += 1
        api, r = m.header.identity.api_id, self.w.robot
        self.requests[api] = self.requests.get(api, 0) + 1
        if api == 1008 and r.mode == "walk" and not self.locked:
            v = json.loads(m.parameter)
            r.cmd[:] = v["x"], v["y"], v["z"]
            self.t_move = self.w.t
        elif api == 1003:
            r.cmd[:] = 0
        elif api == 1005 and r.mode != "lie":
            r.cmd[:] = r.cmd_now[:] = 0
            r.set_mode("lie")
        elif api == 1004 and r.mode == "lie":
            r.set_mode("stand")
            self.locked = True
        elif api == 1002:
            self.locked = False

    def on_state(self, m):
        self.handled += 1
        if m.data == 4 and self.state != 4:
            self.asides += 1
        self.state = m.data

    def on_status(self, m):
        self.handled += 1
        if m.data != self.status:
            self.status = m.data
            print(f"{self.w.t:7.1f} s  {m.data}", flush=True)
            lies = re.match(r"dock: check, attempt (\d+)", m.data)
            if lies:
                self.attempts.append(int(lies[1]))

    def tick(self):
        """Once per step of the simulation."""
        w = self.w
        if w.t - self.t_move > 0.6:  # the real robot stops, too, when Move does not come any more
            w.robot.cmd[:] = 0
        new = [(w.t + (i + 1 - len(w.robot.poses)) * SIM_DT, *q) for i, q in enumerate(w.robot.poses)]
        self.truth = self.truth[-80:] + new
        self.way += [(t, p[0], p[1], np.arctan2(r[1, 0], r[0, 0])) for t, p, r in new]
        c = Clock()
        c.clock = self.stamp(w.t)
        self.clock.publish(c)
        w.battery += (2.0 if w.charging else -0.1) * STEP
        if w.k % 10 == 0:
            m = LowState()
            m.bms_state.soc = int(np.clip(w.battery, 0, 100))
            m.bms_state.current = 2500 if w.charging else -1800
            m.power_v = 29.0
            self.low.publish(m)


class RosWorld(DockWorld):
    """Its sensors talk to the wire instead of the navigator."""

    def wire(self, node):
        self.nav = self.docking = node
        self.images = True

    imu_mount = IMU_POS, mat_quat(LIDAR_R)

    def add_odometry(self, t, p, q):
        self.nav.add_odometry(t, p, q)

    def add_gyro(self, t, w):
        if isinstance(self.nav, Wire):  # not before it lies on the dock
            self.nav.add_gyro(t, w)


class L1World(RosWorld):
    """With the robot's own lidar in place of the Mid-360."""

    imu_mount = L1_IMU_POS, [1.0, 0.0, 0.0, 0.0]

    def sense(self):
        super().sense()
        if not isinstance(self.nav, Wire):
            return
        r = self.robot
        self.later(0.005, self.nav.add_l1_imu, self.t, r.gyro + self.gyro_bias + self.rng.normal(0, 0.02, r.gyro.shape), r.acc.copy())
        for frame in self.l1.frames(self.m, self.d, r, self.t, SIM_DT):
            self.later(0.02, self.nav.add_l1, *frame)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mission", default="config/mission_example.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--person", choices=("careful", "blind"))
    ap.add_argument("--battery", type=float, default=60.0)
    ap.add_argument("--furniture", action="store_true", help="furniture along the walls, not bare walls")
    ap.add_argument("--building", action="store_true", help="two rooms and a closed corridor, for sim/mission_building.yaml")
    ap.add_argument("--l1-error", type=float, default=0.02, help="standard deviation of the ranges of the robot's own lidar [m]")
    ap.add_argument("--limit", type=float, default=240.0, help="longest mission [s]")
    ap.add_argument("--speed", type=float, default=1.0, help="at most this many simulated seconds per second")
    ap.add_argument("--interface", choices=("fast_lio", "livox", "registered", "utlidar"), default="fast_lio")
    ap.add_argument("--out", help="file to which the result is added, together with the way of the robot and the obstacles")
    a = ap.parse_args()

    spec = load(a.mission)
    cfg = dock_config(spec.get("dock"))
    statics, people = (building if a.building else room)(spec, np.random.default_rng([98, a.seed]), a.person, a.furniture)
    goals = np.array([[-v[0], -v[1]] for k, v in spec["steps"] if k == "goto"] or [[0.0, 0.0]])
    closest, path = np.full(len(goals), np.inf), []
    every = 1 if a.interface == "registered" else 5
    own = a.interface == "utlidar"
    w = (L1World if own else RosWorld)(Scene("mission", a.seed, statics, people, start=(*DockWorld.cfg_true[:2], 0.0)), a.seed, cfg,
                                       opt=Options(gyro=not own, fine_lidar=True, odom_every=every, odom_delay=0.05 if every > 1 else 0.02,
                                                   sensors="camera" if own else "both"))
    if own:
        w.l1 = L1(w.m, w.rng, sigma=a.l1_error)
    w.robot.set_mode("lie")
    while w.t < 2.5:
        w.step()
    rclpy.init()
    node = Wire(w, a.interface)
    w.wire(node)
    w.queue = []
    w.battery = a.battery
    out = {"seed": a.seed, "outcome": "timeout", "hit": None, "docked": []}
    wall, t0, was_charging = time.time(), w.t, False
    while w.t < a.limit:
        w.step()
        node.tick()
        node.receive(0.0005)
        closest = np.minimum(closest, np.linalg.norm(goals - w.d.qpos[:2], axis=1))
        if w.k % 25 == 0:
            path.append(np.round(w.d.qpos[:2], 2).tolist())
        ahead = (w.t - t0) / a.speed - (time.time() - wall)
        if ahead > 0:
            time.sleep(ahead)
        if w.charging and not was_charging:
            out["docked"].append([round(float(v), 4) for v in w.error()])
        was_charging = w.charging
        hit = w.contact()
        if hit or w.robot.fallen():
            out.update(outcome="fall" if not hit else "collision", hit=w.blame(hit)[0] if hit else None)
            break
        if node.status.startswith(("done", "stopped")):
            out["outcome"] = node.status
            break
    out["odometry"] = {}
    if node.poses:
        e = node.pose_errors()
        out["odometry"].update(poses=len(e), mean_error_cm=round(100 * e[:, 0].mean(), 1), largest_cm=round(100 * e[:, 0].max(), 1),
                               mean_deg=round(e[:, 1].mean(), 2), largest_deg=round(e[:, 1].max(), 2))
    if node.delays:
        out["odometry"].update(mean_delay_s=round(float(np.mean(node.delays)), 3), largest_delay_s=round(max(node.delays), 3))
    out.update(time=round(w.t - t0, 1), closest_to_waypoints_m=np.round(closest, 2).tolist(), steps_aside=node.asides, speed=round((w.t - t0) / (time.time() - wall), 2), requests={str(k): v for k, v in sorted(node.requests.items())})
    print(json.dumps(out), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps({**out, **vars(a), "route_planner": bool(os.environ.get("ROUTE")), "attempts": node.attempts, "path": path,
                                "statics": [[s.kind, s.x, s.y, *s.size, s.yaw] for s in statics]}) + "\n")
    w.close()
    rclpy.shutdown()
    sys.exit(0 if out["outcome"] == "done" else 1)


if __name__ == "__main__":
    main()
