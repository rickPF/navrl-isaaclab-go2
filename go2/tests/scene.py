"""A floor, boxes and upright cylinders, seen by an ideal lidar and depth camera. No simulator is needed."""

from __future__ import annotations

import numpy as np

import navrl_go2_core as core

HEIGHT = 0.32  # of the body above the floor
OPTICAL = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def quat(r):
    """w, x, y, z of a rotation of less than 180 degrees."""
    w = 0.5 * np.sqrt(max(1e-12, 1 + np.trace(r)))
    return np.array([w, (r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w)])


def cast(origin, dirs, boxes=(), cylinders=(), far=40.0):
    """Distance along each unit vector to the floor, a box (x, y, half x, half y, height) or a cylinder (x, y, radius, height)."""
    t = np.full(len(dirs), far)
    with np.errstate(divide="ignore", invalid="ignore"):
        down = -origin[2] / dirs[:, 2]
        t = np.where((dirs[:, 2] < -1e-9) & (down < t), down, t)
        for x, y, hx, hy, h in boxes:
            lo, hi = np.array([x - hx, y - hy, 0]), np.array([x + hx, y + hy, h])
            a, b = (lo - origin) / dirs, (hi - origin) / dirs
            near, away = np.nanmax(np.minimum(a, b), 1), np.nanmin(np.maximum(a, b), 1)
            t = np.where((near < away) & (near > 0) & (near < t), near, t)
        for x, y, r, h in cylinders:
            e = origin[:2] - [x, y]
            a, b, c = (dirs[:, :2] ** 2).sum(1), dirs[:, :2] @ e, e @ e - r * r
            s = (-b - np.sqrt(b * b - a * c)) / a
            ok = (s > 0) & (origin[2] + s * dirs[:, 2] < h) & (origin[2] + s * dirs[:, 2] > 0)
            t = np.where(ok & (s < t), s, t)
    return t


class Robot:
    """A body with both sensors that is moved by hand."""

    lidar_pos, camera_pos = np.array([0.161, 0, 0.123]), np.array([0.345, 0, 0.03])

    def __init__(self, lidar_pitch=13.0, camera_pitch=10.0, camera_error=(0, 0, 0, 0, 0, 0), change=None, policy=None):
        self.cfg = core.NavigatorConfig()
        self.lidar_rot, self.camera_rot = rpy(0, np.deg2rad(lidar_pitch), 0), rpy(0, np.deg2rad(camera_pitch), 0) @ OPTICAL
        e = np.array(camera_error, float)
        self.cfg.lidar.set_mount(self.lidar_pos, quat(self.lidar_rot))
        self.cfg.camera.set_mount(self.camera_pos + e[:3], quat(rpy(*np.deg2rad(e[3:])) @ self.camera_rot))
        self.cfg.camera.min_range, self.cfg.camera.max_range, self.cfg.lidar.max_range = 0.25, 3.5, 6.5
        if change:
            change(self.cfg)
        self.nav = core.Navigator(self.cfg)
        if policy:
            self.nav.load_policy(policy)
        self.t, self.p, self.rot = 0.0, np.array([0.0, 0, HEIGHT]), np.eye(3)
        self.boxes, self.cylinders = [], []
        self.sees = {"lidar": True, "camera": True, "odometry": True}
        self.blind = False  # the camera sends images without depth
        self.walk = None  # velocity of the cylinders during a lidar frame; the points then get their times
        rng = np.random.default_rng(0)
        self.az, self.el = rng.uniform(-np.pi, np.pi, 40000), np.deg2rad(rng.uniform(-7, 52, 40000))
        v, u = np.mgrid[0:60, 0:106]
        self.f = 53 / np.tan(np.deg2rad(43.5))
        d = np.stack([(u - 52.5) / self.f, (v - 29.5) / self.f, np.ones_like(u)], -1).reshape(-1, 3)
        self.z_of = np.linalg.norm(d, axis=1)
        self.pixels = d / self.z_of[:, None]
        self.k = 0

    def look(self):
        """0.1 s: odometry at 50 Hz, one lidar frame, one depth image. The scene does not move during that time, unless `walk` is set."""
        self.k += 1
        for i in range(5):
            if self.sees["odometry"]:
                self.nav.add_odometry(self.t + 0.02 * i, self.p, quat(self.rot))
        if self.sees["lidar"]:
            s = slice(10000 * (self.k % 4), 10000 * (self.k % 4) + 10000)
            a, e = self.az[s], self.el[s]
            d = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], 1)
            o, u = self.p + self.rot @ self.lidar_pos, d @ (self.rot @ self.lidar_rot).T
            if self.walk is None:
                r = cast(o, u, self.boxes, self.cylinders)
                self.nav.add_lidar(self.t, (d * r[:, None])[r < 39].astype(np.float32))
            else:
                at = 0.01 * (np.arange(len(d)) // 1000)
                r = np.concatenate([cast(o, u[at == t], self.boxes, [(x + t * self.walk[0], y + t * self.walk[1], *c) for x, y, *c in self.cylinders]) for t in np.unique(at)])
                self.nav.add_lidar(self.t, (d * r[:, None])[r < 39].astype(np.float32), at[r < 39].astype(np.float32))
        if self.sees["camera"]:
            r = cast(self.p + self.rot @ self.camera_pos, self.pixels @ (self.rot @ self.camera_rot).T, self.boxes, self.cylinders)
            z = np.where(r < 10, r / self.z_of, 0) * (0 if self.blind else 1)
            self.nav.add_depth(self.t, z.reshape(60, 106).astype(np.float32), self.f, self.f, 52.5, 29.5)
        self.t += 0.1

    def blocked(self, x0, x1, y0, y1):
        """Number of blocked cells in a rectangle."""
        a, c = self.nav.grid()
        i, j = np.nonzero(a)
        x, y = c[0] + 0.1 * (i + 0.5), c[1] + 0.1 * (j + 0.5)
        return int(((x > x0) & (x < x1) & (y > y0) & (y < y1)).sum())
