"""Simulated Mid-360, L1, D435i and odometry.

The error models follow the data sheets where they give numbers; the rest are assumptions (marked "assumed").
"""

from __future__ import annotations

import mujoco
import numpy as np

from .placement import CAMERA_POS, LIDAR_PITCH, LIDAR_POS, lidar_mask, rot_y

WORLD_ONLY = np.array([1, 0, 0, 0, 0, 0], np.uint8)  # geom groups the lidar can hit: the robot is handled by a mask


def quat_y(deg):
    a = np.deg2rad(deg) / 2
    return np.array([np.cos(a), 0, np.sin(a), 0])


def quat_mat(q):
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, np.asarray(q, float))
    return r.reshape(3, 3)


OPTICAL = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])  # camera frame (z forward, x right, y down) -> x forward, z up


def mat_quat(r):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(r, float).ravel())
    return q


class Mid360:
    """200,000 points/s, 360 x -7..52 deg, frames of 0.1 s, range error 2 cm (data sheet).

    The scan pattern does not repeat. The real pattern is not published; here the directions are spread evenly.
    """

    rate, frame = 200_000, 0.1

    def __init__(self, rng, pos=LIDAR_POS, pitch=LIDAR_PITCH, camera=CAMERA_POS, sigma=0.02, sigma_deg=0.1, max_range=40.0):
        self.rng, self.pos, self.pitch = rng, np.array(pos, float), pitch
        self.sigma, self.sigma_ang, self.max_range = sigma, np.deg2rad(sigma_deg), max_range
        self.R = rot_y(pitch)
        self.quat = quat_y(pitch)
        # directions that end on the robot or on the camera
        _, _, self.blocked, _ = lidar_mask(pos, pitch, camera)
        self.k = int(rng.integers(1 << 20))
        self.parts = []

    def slice(self, m, d, body_p, body_r, dt=0.01):
        """Points of the next `dt` seconds. Call it once per physics slice; `take` returns the finished frame."""
        n = int(self.rate * dt)
        k = np.arange(self.k, self.k + n, dtype=np.float64)
        self.k += n
        az = 360.0 * np.mod(k * 0.7548776662466927, 1.0) - 180.0
        el = -7.0 + 59.0 * np.mod(k * 0.5698402909980532, 1.0)
        free = ~self.blocked[np.minimum(359, (az + 180).astype(int)), np.minimum(self.blocked.shape[1] - 1, (el + 7.5).astype(int))]
        a, e = np.deg2rad(az[free]), np.deg2rad(el[free])
        dirs = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], 1)
        a += self.rng.normal(0, self.sigma_ang, len(a))
        e += self.rng.normal(0, self.sigma_ang, len(e))
        true = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], 1)
        w = true @ (body_r @ self.R).T
        dist, geom = np.full(len(w), -1.0), np.full(len(w), -1, np.int32)
        mujoco.mj_multiRay(m, d, body_p + body_r @ self.pos, w.ravel(), WORLD_ONLY, 1, -1, geom, dist, None, len(w), self.max_range)
        ok = (dist > 0.1) & (self.rng.random(len(w)) > 0.02)  # 2% of the returns are lost (assumed)
        r = dist[ok] + self.rng.normal(0, self.sigma, ok.sum())
        self.parts.append((dirs[ok] * r[:, None]).astype(np.float32))

    def take(self):
        """(points in the sensor frame, time offsets from the start of the frame)"""
        pts = np.concatenate(self.parts)
        off = np.concatenate([np.full(len(p), 0.01 * i + 0.001, np.float32) for i, p in enumerate(self.parts)])
        self.parts = []
        return pts, off


class L1:
    """The robot's own lidar, in its head: 21,600 points/s on half a sphere, range error 2 cm (manual of the Unitree L1). In a
    recording of a real Go2, the points on the floor were 1.6 cm off.

    It hangs upside down and looks down and a little to the front: up to 15 deg above the horizon there, and to 15 deg
    below it at the rear. A mirror scans half a circle 180 times per second, and the lidar turns it around its axis 11
    times per second. The legs of the robot are in its view.
    """

    rate, per_line, turns = 21_600, 120, 11.0
    # Its place in the robot (URDF of the Go2, joint "radar"). CMU's transform_everything.py uses the same numbers.
    pos, pitch = np.array([0.28945, 0.0, -0.046825]), np.rad2deg(2.87820258505555555556)
    # For the navigator, it is tilted in the same way, but its z axis points up (config/cmu_slam.yaml). points @ turn: in that frame
    quat, turn = quat_y(-15.1), (rot_y(pitch).T @ rot_y(-15.1)).astype(np.float32)

    def __init__(self, model, rng, sigma=0.02, sigma_deg=0.1, max_range=20.0):
        self.rng, self.sigma, self.sigma_ang, self.max_range = rng, sigma, np.deg2rad(sigma_deg), max_range
        self.R = rot_y(self.pitch)
        self.base = model.body("base").id  # the lidar is inside of its geometry
        self.groups = np.array([1, 0, 0, 1, 0, 0], np.uint8)  # the scene, and the shapes of the legs for collisions
        self.k, self.parts, self.last = int(rng.integers(1 << 20)), [], None

    def directions(self, k):
        """Of the points number k, in the frame of the lidar."""
        a, b = np.pi * (np.mod(k, self.per_line) + 0.5) / self.per_line, 2 * np.pi * self.turns * k / self.rate
        return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], 1)

    def slice(self, m, d, body_p, body_r, body_w, dt):
        """The points of the last `dt` seconds, each with the turn of the robot at its time. body_*: the pose at their end,
        and the angular velocity in the frame of the body."""
        n = int(round(self.rate * dt))
        k = np.arange(self.k, self.k + n, dtype=np.float64)
        self.k += n
        before = (np.arange(n) + 1 - n) / self.rate
        dirs = self.directions(k)
        e = dirs + self.rng.normal(0, self.sigma_ang, dirs.shape)
        e = (e / np.linalg.norm(e, axis=1, keepdims=True)) @ self.R.T
        w = (e + before[:, None] * np.cross(body_w, e)) @ body_r.T
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        p = body_p if self.last is None else 0.5 * (body_p + self.last)
        self.last = body_p.copy()
        dist, geom = np.full(n, -1.0), np.full(n, -1, np.int32)
        mujoco.mj_multiRay(m, d, p + body_r @ self.pos, w.ravel(), self.groups, 1, self.base, geom, dist, None, n, self.max_range)
        ok = (dist > 0.05) & (self.rng.random(n) > 0.02)  # 2% of the returns are lost (assumed)
        r = dist[ok] + self.rng.normal(0, self.sigma, ok.sum())
        self.parts.append(((dirs[ok] * r[:, None]).astype(np.float32), dt * len(self.parts) + before[ok] - before[0]))

    def take(self):
        """(points in the frame of the lidar, their times after the first one)"""
        pts, off = np.concatenate([p for p, _ in self.parts]), np.concatenate([t for _, t in self.parts])
        self.parts = []
        return pts, off.astype(np.float32)

    def frames(self, m, d, robot, t, dt):
        """Scans while the robot takes its last steps of `dt` seconds until the time t. Yields the finished frames: time of the first
        point, points, times of the points. A frame has about 1380 points, and there are 15.4 per second. (A real Go2: 1410
        points, 14.9 per second.)"""
        for i, ((p, r), w) in enumerate(zip(robot.poses, robot.gyro), 1 - len(robot.poses)):
            self.slice(m, d, p, r, w, dt)
            if len(self.parts) == 13:
                yield t + (i - 13) * dt + 1 / self.rate, *self.take()


class D435i:
    """Depth image, 87 x 58 deg, valid from 0.28 m.

    Depth error: disparity error of 0.1 pixel (assumed) at the stereo base of 50 mm, half of it correlated between
    neighbouring pixels. Holes: random patches and half of the pixels at depth edges (assumed).
    """

    W, H = 424, 240
    fx = fy = 212 / np.tan(np.deg2rad(87 / 2))
    cx, cy = (W - 1) / 2, (H - 1) / 2

    def __init__(self, model, rng, pos=CAMERA_POS, pitch=10.0, holes=0.05, disparity=0.1):
        self.rng, self.pos, self.pitch = rng, np.array(pos, float), pitch
        self.holes, self.disparity = holes, disparity
        self.R = rot_y(pitch) @ OPTICAL
        self.quat = mat_quat(self.R)
        self.renderer = mujoco.Renderer(model, self.H, self.W)
        self.renderer.enable_depth_rendering()
        self.opt = mujoco.MjvOption()

    @staticmethod
    def add_to(body, pos=CAMERA_POS, pitch=10.0, name="d435i"):
        """Adds the camera to the MjSpec body of the robot."""
        fovy = np.rad2deg(2 * np.arctan(D435i.H / 2 / D435i.fy))
        q = mat_quat(rot_y(pitch) @ OPTICAL @ np.diag([1.0, -1, -1]))  # MuJoCo cameras look along -z with y up
        body.add_camera(name=name, pos=pos, quat=q, fovy=fovy)

    def capture(self, d, name="d435i"):
        self.renderer.update_scene(d, camera=name, scene_option=self.opt)
        z = self.renderer.render().astype(np.float32)
        return self.degrade(z)

    def degrade(self, z):
        rng = self.rng
        h, w = z.shape
        edge = np.zeros_like(z, bool)
        gx = np.abs(np.diff(z, axis=1)) > 0.08 * z[:, 1:]
        gy = np.abs(np.diff(z, axis=0)) > 0.08 * z[1:]
        edge[:, 1:] |= gx
        edge[:, :-1] |= gx
        edge[1:] |= gy
        edge[:-1] |= gy
        coarse = np.kron(rng.normal(size=(h // 8, w // 8)), np.ones((8, 8)))
        noise = self.disparity * (0.7 * coarse + 0.7 * rng.normal(size=z.shape))
        fb = 2 * self.fx * 0.05  # focal length of the 848 pixel wide stereo images times the base
        disp = fb / np.maximum(z, 0.05) + noise
        out = fb / np.maximum(disp, 1e-3)
        bad = (z < 0.28) | (z > 10.0) | (edge & (rng.random(z.shape) < 0.5))
        bad |= np.kron(rng.random((h // 8, w // 8)) < self.holes, np.ones((8, 8), bool))
        out[bad] = 0.0
        return out.astype(np.float32)


class Odometry:
    """Pose from lidar-inertial odometry: true pose + jitter + drift that grows with the distance walked.

    Assumed: jitter 4 mm and 0.1 deg; drift about 5 cm and 0.5 deg after 10 m.
    With `slip`, it is like Point-LIO with the lidar of the Go2. That lidar sees little more than the floor and the wall when
    the robot looks at the wall with the dock (x = 0) from less than 2.2 m. The motion along the wall appears 0.35 s late
    then, and with errors of 0.2 m/s that last for half a second (measured in the simulation, without people).
    """

    slip = False

    def __init__(self, rng, jitter=0.004, jitter_deg=0.1, drift=0.016, drift_deg=0.16):
        self.rng, self.jitter, self.jitter_ang = rng, jitter, np.deg2rad(jitter_deg)
        self.drift, self.drift_ang = drift, np.deg2rad(drift_deg)
        self.p, self.yaw = np.zeros(3), 0.0  # error: odometry frame relative to the world
        self.last = None
        self.way, self.wrong = [0.0] * 18, 0.0  # along the wall: the last steps, 0.02 s each, and the velocity of the error

    def __call__(self, p, r):
        """True pose -> (position, quaternion w x y z) in the odometry frame."""
        if self.last is not None:
            s = np.sqrt(np.linalg.norm(p[:2] - self.last[:2]))
            self.p += self.rng.normal(0, 1, 3) * self.drift * s * [1, 1, 0.5]
            self.yaw += self.rng.normal() * self.drift_ang * s
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        if self.slip and self.last is not None:
            near = p[0] > -2.2 and r[0, 0] > 0.8
            self.way = self.way[1:] + [p[1] - self.last[1] if near else 0.0]
            self.wrong = 0.95 * self.wrong + self.rng.normal(0, 0.0625) if near else 0.0
            self.p[:2] += (self.way[0] - self.way[-1] + 0.02 * self.wrong) * np.array([-s, c])
        self.last = p.copy()
        e = self.rng.normal(0, self.jitter_ang, 3)
        rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        small = np.array([[1, -e[2], e[1]], [e[2], 1, -e[0]], [-e[1], e[0], 1]])
        return rz @ p + self.p + self.rng.normal(0, self.jitter, 3), mat_quat(rz @ small @ r)

    def to_world(self, xy):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, s], [-s, c]]) @ (np.asarray(xy) - self.p[:2])
