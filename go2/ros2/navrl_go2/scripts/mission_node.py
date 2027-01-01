#!/usr/bin/env python3
"""ROS 2 node for docking and missions. It tells navrl_node where to go, and go2_bridge when to lie down and get up.

Services (std_srvs/Trigger): mission/start, mission/stop, mission/dock, mission/undock, mission/teach

With a route planner (parameter route_planner), the goals of a mission go to it (goal_point), and its waypoints come through this
node (route/way_point). They must not reach navrl_node all the time: a route planner repeats them until the robot has
arrived, also while the robot is docking.
"""

import os
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PointStamped, TwistStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import BatteryState, CameraInfo, Image
from std_msgs.msg import Empty, String, UInt8
from std_srvs.srv import Trigger

from navrl_go2.docking import Docking
from navrl_go2.marker import Camera
from navrl_go2.mission import Mission, dock_config, load

ASIDE = {"yield": 0.0, "along": 1.0, "never": 2.0}  # as in core/shield.hpp
IDLE, REACHED, YIELDING = 0, 2, 4  # navrl/state: it has no goal; it is there; it steps aside for somebody
NO_WAY = 8.0  # so long, a route planner may look for a way before it has to make its map anew [s]

cv2.setNumThreads(1)  # an image takes half a millisecond: more threads are not faster, and they cost ten times as much
OPTICAL = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])  # x right, y down, z forward -> x forward, y left, z up


def rpy_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def gray_image(m: Image):
    channels = {"mono8": 1, "8UC1": 1, "rgb8": 3, "bgr8": 3}.get(m.encoding)
    if channels is None:
        return None
    a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * channels]
    if channels == 1:
        return a
    return cv2.cvtColor(a.reshape(m.height, m.width, 3), cv2.COLOR_RGB2GRAY if m.encoding == "rgb8" else cv2.COLOR_BGR2GRAY)


class MissionNode(Node):
    def __init__(self):
        super().__init__("mission")
        self.path = os.path.expanduser(self.declare_parameter("mission", "").value)
        self.taught_file = Path(os.path.expanduser(self.declare_parameter("taught_file", "~/.ros/navrl_go2_dock.yaml").value))
        self.wait_to_start = self.declare_parameter("autostart", False).value
        self.frame = self.declare_parameter("frame", "map").value
        self.route = self.declare_parameter("route_planner", False).value
        self.image_period = 1.0 / self.declare_parameter("image_rate", 10.0, ParameterDescriptor(dynamic_typing=True)).value
        self.mount = np.array(self.declare_parameter("colour.mount", [0.345, 0.015, 0.03, 0.0, 10.0, 0.0], ParameterDescriptor(dynamic_typing=True)).value, float)
        self.spec = load(self.path)
        self.cfg = dock_config(self.spec.get("dock"))
        self.cfg.own_steps |= self.declare_parameter("own_steps", False).value
        if self.taught_file.is_file():
            self.use_taught(yaml.safe_load(self.taught_file.read_text()))
        self.docking = self.mission = self.pose = self.battery = None
        self.direct = False  # docking or teaching without a mission
        self.goal, self.reached, self.posture = None, False, None
        self.t_goal, self.state = 0.0, None
        self.ready, self.text, self.t_text, self.t_image, self.t_battery = False, "", 0.0, 0.0, -1e18
        self.image_sub = None

        self.goal_pub = self.create_publisher(PointStamped, "way_point", 5)
        self.routed = False  # the route planner leads the robot to the goal
        self.follow = False  # the route planner has a goal that somebody else has set
        self.t_way = 0.0  # when it last had a way to the goal
        if self.route:
            self.route_pub = self.create_publisher(PointStamped, "goal_point", 5)
            self.forget_pub = self.create_publisher(Empty, "reset_visibility_graph", 5)
            self.create_subscription(PointStamped, "goal_point", self.on_goal_point, 5)
            self.create_subscription(PointStamped, "route/way_point", self.on_route, 5)
        self.drive_pub = self.create_publisher(TwistStamped, "navrl/drive", 5)
        self.keep_out_pub = self.create_publisher(PointStamped, "navrl/keep_out", 5)
        self.posture_pub = self.create_publisher(String, "posture", 5)
        self.status_pub = self.create_publisher(String, "mission/status", 5)
        self.create_subscription(Odometry, "navrl/odom", self.on_odometry, QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_subscription(PointStamped, "navrl/reached", self.on_reached, 5)
        self.create_subscription(UInt8, "navrl/state", self.on_state, 5)
        self.create_subscription(BatteryState, "battery", self.on_battery, 5)
        self.info_sub = self.create_subscription(CameraInfo, "colour_info", self.on_info, qos_profile_sensor_data)
        for name in ("start", "stop", "dock", "undock", "teach"):
            self.create_service(Trigger, "mission/" + name, lambda req, res, name=name: self.on_service(name, res))
        self.create_timer(0.05, self.step)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def use_taught(self, d):
        for k in ("docked", "lie_shift"):
            x, y, a = d[k]
            setattr(self.cfg, k, (float(x), float(y), float(np.deg2rad(a))))
        self.get_logger().info(f"docked position from {self.taught_file}: {d['docked']}")

    # ---- inputs

    def on_info(self, m):
        k = np.array(m.k, float).reshape(3, 3)
        if k[0, 0] <= 0:
            return
        rot = rpy_mat(*np.deg2rad(self.mount[3:])) @ OPTICAL
        self.docking = Docking(self.cfg, Camera(k, self.mount[:3], rot, np.array(m.d, float) if len(m.d) else np.zeros(5)))
        self.destroy_subscription(self.info_sub)

    def on_odometry(self, m):
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.pose = np.array([p.x, p.y, p.z]), np.array([q.w, q.x, q.y, q.z])
        if self.docking:
            self.docking.add_odometry(t, *self.pose)

    def on_state(self, m):
        self.ready, self.state = True, m.data
        if m.data == YIELDING and self.docking:
            self.docking.yielded()

    def on_reached(self, m):
        if self.goal is not None and np.hypot(m.point.x - self.goal[0], m.point.y - self.goal[1]) < 0.02:
            self.reached = True

    def on_goal_point(self, m):
        self.follow |= not self.mission and not self.direct

    def on_route(self, m):
        if not (self.follow if self.goal is None else self.routed):
            return
        if self.pose is not None and np.hypot(m.point.x - self.pose[0][0], m.point.y - self.pose[0][1]) > 0.5:
            self.t_way = self.now()  # without a way, it sends the place of the robot, once
        if self.goal is not None and np.hypot(m.point.x - self.goal[0], m.point.y - self.goal[1]) < 1.1:
            m.point.x, m.point.y = map(float, self.goal)  # it moves a goal near an obstacle by up to 1 m
        self.goal_pub.publish(m)

    def on_battery(self, m):
        self.battery, self.t_battery = m, self.now()

    def on_image(self, m):
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        if 0.0 <= t - self.t_image < 0.9 * self.image_period or not self.docking:
            return
        gray = gray_image(m)
        if gray is None:
            self.get_logger().error(f"colour image: encoding {m.encoding} is not supported", throttle_duration_sec=5.0)
            return
        self.t_image = t
        self.docking.add_image(t, gray)

    def on_service(self, name, res):
        res.success, res.message = False, ""
        if name == "stop":
            self.finish("stopped")
            res.success = True
        elif self.docking is None or self.pose is None or not self.ready:
            missing = [w for w, ok in (("camera_info", self.docking), ("odometry", self.pose is not None), ("navrl_node", self.ready)) if not ok]
            res.message = "waiting for " + ", ".join(missing)
        elif self.mission or self.direct:
            res.message = "busy: " + self.text
        elif name == "start":
            self.start()
            res.success = True
        else:
            t = self.now()
            {"dock": self.docking.start, "undock": self.docking.undock, "teach": self.docking.teach}[name](t)
            self.direct = res.success = True
            self.follow = False
        return res

    # ---- the work

    def start(self):
        self.spec = load(self.path)
        self.mission = Mission(self.spec, self.docking, self.get_logger().info)
        self.follow = False

    def finish(self, text):
        self.mission, self.direct, self.follow = None, False, False
        self.goal, self.posture = None, None
        self.drive((0.0, 0.0, 0.0), aside="never")  # also cancels the goal
        self.watch(False)
        self.status(text)
        self.get_logger().info(text)

    def watch(self, on):
        """The colour image is only received when the markers are looked for."""
        if on and self.image_sub is None:
            self.image_sub = self.create_subscription(Image, "colour", self.on_image, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        elif not on and self.image_sub is not None:
            self.destroy_subscription(self.image_sub)
            self.image_sub = None

    def status(self, text):
        t = self.now()
        if text != self.text or not 0.0 <= t - self.t_text < 1.0:
            self.text, self.t_text = text, t
            self.status_pub.publish(String(data=text))

    def step(self):
        if not self.mission and not self.direct:
            if self.wait_to_start and self.docking and self.pose is not None and self.ready:
                self.wait_to_start = False
                self.start()
            return
        t, (p, q) = self.now(), self.pose
        yaw = float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        level = charging = None
        if self.battery is not None and t - self.t_battery < 5.0:
            b = self.battery
            level = 100.0 * b.percentage if np.isfinite(b.percentage) else None
            if b.power_supply_status in (b.POWER_SUPPLY_STATUS_CHARGING, b.POWER_SUPPLY_STATUS_FULL):
                charging = True
            elif b.power_supply_status in (b.POWER_SUPPLY_STATUS_DISCHARGING, b.POWER_SUPPLY_STATUS_NOT_CHARGING):
                charging = False
        d = self.docking
        if self.mission:
            action = self.mission.step(t, p, yaw, self.reached, level, charging)
            if self.mission.done:
                return self.finish(f"stopped: {self.mission.failed}" if self.mission.failed else "done")
            text = self.mission.text
            if self.mission.step_name == "dock" and not d.done and d.state != "look":
                text += f": {d.state}, attempt {d.attempt}" + (f" ({d.reason})" if d.reason else "")
        else:
            action = d.step(t, charging)
            if d.done:
                if d.state == "taught":
                    self.save_taught()
                return self.finish(d.state + (f": {d.reason}" if d.reason else ""))
            text = d.state
        self.status(text)
        self.watch(d.wants_images)
        self.act(action)

    def act(self, a):
        if a.mode in ("lie", "stand"):
            if a.mode != self.posture:
                self.posture = a.mode
                self.posture_pub.publish(String(data=a.mode))
            return
        self.posture = None
        if a.mode == "goto":
            # navrl_node did not get it, or was started again. Or the route planner had no map yet, or found no way.
            lost = self.state in (IDLE, REACHED) and not self.reached and self.now() - self.t_goal > 1.0
            new = self.goal is None or np.hypot(a.goal[0] - self.goal[0], a.goal[1] - self.goal[1]) > 0.01
            if new or lost:
                self.goal, self.reached, self.t_goal = a.goal, False, self.now()
                self.routed = self.route and self.docking.state != "make room"  # that is only a few steps, around somebody
                if new:
                    self.t_way = self.t_goal
                elif self.routed and self.t_goal - self.t_way > NO_WAY:
                    # After a jump of the position, walls are in its map where nothing is. The robot stands still and sees nothing
                    # new, so they would stay there for ever.
                    self.get_logger().warn("the route planner finds no way: it has to make its map anew")
                    self.forget_pub.publish(Empty())
                    self.t_way = self.t_goal
                m = PointStamped()
                m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), self.frame
                m.point.x, m.point.y = float(a.goal[0]), float(a.goal[1])
                (self.route_pub if self.routed else self.goal_pub).publish(m)
            return
        self.goal, self.reached = None, False
        self.drive(a.vel if a.mode == "drive" else (0.0, 0.0, 0.0), a.margin, a.aside)

    def drive(self, v, margin=0.0, aside="yield"):
        m = TwistStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.twist.linear.x, m.twist.linear.y, m.twist.angular.z = (float(x) for x in v)
        m.twist.linear.z, m.twist.angular.x = float(margin), ASIDE[aside]
        if self.docking:
            k = PointStamped()
            k.header.stamp, k.header.frame_id = m.header.stamp, self.frame
            k.point.x, k.point.y, k.point.z = self.docking.keep_out
            self.keep_out_pub.publish(k)
        self.drive_pub.publish(m)

    def save_taught(self):
        docked, shift = self.docking.taught
        d = {k: [round(v[0], 4), round(v[1], 4), round(float(np.rad2deg(v[2])), 2)] for k, v in (("docked", docked), ("lie_shift", shift))}
        self.taught_file.parent.mkdir(parents=True, exist_ok=True)
        self.taught_file.write_text("# measured by mission/teach. It overrides the values of the mission file.\n" + yaml.safe_dump(d))
        self.use_taught(d)
        self.docking.lie_shift = np.array(self.cfg.lie_shift, float)


def main():
    rclpy.init()
    try:
        rclpy.spin(MissionNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
