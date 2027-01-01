"""Pose of a dock from the markers on it (AprilTag or ArUco).

Frame of the dock: origin on the floor below the middle of the board, x away from the robot into the board, y to the
left, z up. The markers lie in the plane x = 0.

The pose of a single flat marker that is seen from the front is ambiguous: mirrored orientations give nearly the same
image. Odometry knows which way is up, and a dock stands upright, so only the position and one angle are really unknown.
The other two angles are kept close to upright (1.5 degrees: the camera is never mounted perfectly). That removes most
of the ambiguity and makes the angle more accurate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Marker:
    id: int
    size: float  # edge of the black square [m]
    y: float = 0.0  # centre, to the left of the middle of the board [m]
    z: float = 0.3  # centre above the floor [m]

    def corners(self):
        """Top left, top right, bottom right, bottom left, as the robot sees them."""
        s = self.size / 2
        return np.array([[0, self.y + s, self.z + s], [0, self.y - s, self.z + s], [0, self.y - s, self.z - s], [0, self.y + s, self.z - s]])


@dataclass
class Camera:
    K: np.ndarray  # 3 x 3
    pos: np.ndarray  # in the body frame [m]
    rot: np.ndarray  # optical frame (z forward, x right, y down) -> body frame
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))


@dataclass
class Sighting:
    """The dock in the levelled body frame: origin at the body, x forward, z up."""

    x: float
    y: float
    z: float  # height of the floor at the dock relative to the body
    yaw: float
    cov: np.ndarray  # of x, y, yaw
    error: float  # mean reprojection error [pixel]
    ids: tuple


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def yaw_of(r):
    return float(np.arctan2(r[1, 0], r[0, 0]))


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _dictionary(name):
    code = getattr(cv2.aruco, "DICT_" + name.upper())
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        return cv2.aruco.getPredefinedDictionary(code)
    return cv2.aruco.Dictionary_get(code)


def marker_image(name, marker_id, pixels):
    """The black and white picture of a marker, without its white border."""
    d = _dictionary(name)
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    return draw(d, marker_id, pixels)


def board_image(dictionary, markers, width, bottom, top, scale):
    """The front of the dock as the robot sees it: white, with the markers. Sizes in metres, scale in pixels per metre."""
    img = np.full((round((top - bottom) * scale), round(width * scale)), 255, np.uint8)
    for m in markers:
        n = round(m.size * scale)
        u, v = round((width / 2 - m.y - m.size / 2) * scale), round((top - m.z - m.size / 2) * scale)
        img[v:v + n, u:u + n] = marker_image(dictionary, m.id, n)
    return img


class MarkerDetector:
    def __init__(self, dictionary="APRILTAG_36h11", max_error=1.5, sigma=0.4):
        """max_error: a sighting with a larger reprojection error [pixel] is rejected. sigma: error of a corner [pixel]."""
        self.max_error, self.sigma, self.tilt = max_error, sigma, np.deg2rad(1.5)
        d = _dictionary(dictionary)
        new = hasattr(cv2.aruco, "ArucoDetector")  # OpenCV 4.7 and later
        self.refine = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.02)
        p = cv2.aruco.DetectorParameters() if new else cv2.aruco.DetectorParameters_create()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.cornerRefinementWinSize = 4
        if new:
            self._detect = cv2.aruco.ArucoDetector(d, p).detectMarkers
        else:
            self._detect = lambda img: cv2.aruco.detectMarkers(img, d, parameters=p)

    def find(self, gray):
        """[(id, 4 x 2 pixels)], corners in the order of Marker.corners(), whichever way the marker is turned.

        Large markers are found at half the resolution: faster, and noise in their wide black border does no harm.
        """
        half = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        corners, ids, _ = self._detect(half)
        if len(corners) and min(np.ptp(np.reshape(c, (4, 2)), axis=0).min() for c in corners) > 40:
            c = (2.0 * np.concatenate(corners).reshape(-1, 1, 2) + 0.5).astype(np.float32)
            corners = cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), self.refine).reshape(-1, 4, 2)
        else:
            corners, ids, _ = self._detect(gray)
        out = []
        for c, i in zip(corners, [] if ids is None else np.ravel(ids)):
            c = np.asarray(c, float).reshape(4, 2)
            out.append((int(i), np.roll(c, -int(np.argmin(c.sum(1))), axis=0)))
        return out

    def locate(self, gray, markers, camera: Camera, body_rot) -> Sighting | None:
        """body_rot: orientation of the body in the odometry frame (only roll and pitch are used)."""
        known = {m.id: m for m in markers}
        seen = [(known[i], c) for i, c in self.find(gray) if i in known]
        if not seen:
            return None
        pts = np.concatenate([m.corners() for m, _ in seen])
        px = np.concatenate([c for _, c in seen])
        flat = cv2.undistortPoints(px.reshape(-1, 1, 2), camera.K, camera.dist).reshape(-1, 2)
        f = 0.5 * (camera.K[0, 0] + camera.K[1, 1])
        level = rot_z(-yaw_of(body_rot)) @ body_rot
        r_cam, t_cam = level @ camera.rot, level @ camera.pos

        # First guess: the direction of the largest marker, and its distance from the height of its image.
        m, c = max(seen, key=lambda q: q[0].size)
        c = flat[:4] if m is seen[0][0] else flat[4 * [q[0].id for q in seen].index(m.id):][:4]
        h = 0.5 * (np.linalg.norm(c[0] - c[3]) + np.linalg.norm(c[1] - c[2]))
        p = r_cam @ np.append(c.mean(0), 1.0) * m.size / max(h, 1e-6) + t_cam
        bearing = np.arctan2(p[1] - t_cam[1], p[0] - t_cam[0])
        found = []
        for off in (0.0, -0.7, 0.7):
            s = self._refine(pts, flat, f, r_cam, t_cam, p, bearing + off, m)
            if s is not None and abs(wrap(s[0][3] - bearing)) < 1.4 and all(abs(wrap(s[0][3] - q[0][3])) > 0.01 for q in found):
                found.append(s)
        if not found or min(s[1] for s in found) > self.max_error:
            return None
        # From far away two directions may fit almost equally well. Then the mean is returned, with a large error.
        best, err, _, cost = min(found, key=lambda s: s[3])
        w = np.array([np.exp(-0.5 * (s[3] - cost)) for s in found])
        w /= w.sum()
        e = np.array([[*(s[0][:3] - best[:3]), wrap(s[0][3] - best[3])] for s in found])
        mean, cov = w @ e, np.zeros((4, 4))
        for a, d, s in zip(w, e, found):
            cov += a * (np.linalg.inv(s[2])[:4, :4] * max(1.0, s[1] / self.sigma) ** 2 + np.outer(d - mean, d - mean))
        x, y, z, yaw = best[:4] + mean
        return Sighting(float(x), float(y), float(z), float(wrap(yaw)), cov[np.ix_([0, 1, 3], [0, 1, 3])], err, tuple(q[0].id for q in seen))

    def _refine(self, pts, flat, f, r_cam, t_cam, p, yaw, m):
        """Gauss-Newton for x, y, z, yaw of the dock and two small tilts of the camera.

        Returns the solution, its reprojection error [pixel], its information matrix and the sum of the squared errors."""
        s = np.concatenate([p - rot_z(yaw) @ [0, m.y, m.z], [yaw, 0.0, 0.0]])
        weight = self.sigma / self.tilt  # the tilts are measured, too: as zero, with this error
        for _ in range(15):
            r, tilt = rot_z(s[3]), np.array([s[4], 0.0, s[5]])
            c = (pts @ r.T + s[:3] - t_cam) @ r_cam  # the corners in the camera frame
            c = c + np.cross(c, tilt)
            if c[:, 2].min() < 0.03:
                return None
            u = c[:, :2] / c[:, 2:]
            e = f * (u - flat)
            dr = pts @ np.array([[-r[1, 0], -r[0, 0], 0], [r[0, 0], -r[1, 0], 0], [0, 0, 0]]).T @ r_cam  # by yaw
            o = np.zeros(len(c))
            d = np.concatenate([np.repeat(r_cam[None, :, :], len(pts), 0), dr[:, None, :],  # by x, y, z, yaw, tilts
                                np.stack([o, c[:, 2], -c[:, 1]], 1)[:, None, :], np.stack([c[:, 1], -c[:, 0], o], 1)[:, None, :]], 1)
            jac = f * (d[:, :, :2] - d[:, :, 2:] * u[:, None, :]) / c[:, 2][:, None, None]
            jac = np.vstack([jac.transpose(0, 2, 1).reshape(-1, 6), np.eye(6)[4:] * weight])
            step = np.linalg.lstsq(jac, -np.concatenate([e.reshape(-1), weight * s[4:]]), rcond=None)[0]
            s += np.clip(step, -0.5, 0.5)
            if np.abs(step).max() < 1e-6:
                break
        cost = (e**2).sum() / self.sigma**2 + (s[4:] ** 2).sum() / self.tilt**2
        return s, float(np.sqrt((e**2).sum(1)).mean()), jac.T @ jac / self.sigma**2, float(cost)
