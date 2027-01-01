"""Where to put the Mid-360 and the D435i on the Go2.

Casts the directions of the lidar against the meshes of the robot and the housing of the camera, and reports how much of
the view is lost and which obstacles each sensor can see at which distance.

python -m sim.placement            # table
"""

from __future__ import annotations

import argparse
import json

import mujoco
import numpy as np

from .robot import STAND, JOINTS, robot_spec

HEIGHT = 0.32  # body frame above the floor when walking [m]
LIDAR_V = (-7.0, 52.0)  # vertical field of view of the Mid-360 [deg]
CAM_FOV = (87.0, 58.0)  # depth field of view of the D435i [deg]
CAM_BOX = (0.0125, 0.045, 0.0125)  # half sizes of the D435i housing [m]

# Unitree's bracket for the Mid-360, as published by two users: (0.187, 0, 0.0803) m and 13 degrees nose down in the
# frame of the robot's IMU. The IMU sits at (-0.026, 0, 0.042) in the body frame. (Read as body frame, the optical
# centre of the lidar would lie in the surface of the robot, which cannot be: it is 4 to 5 cm above the lidar's foot.)
# Measure the mount on the real robot.
LIDAR_POS, LIDAR_PITCH = (0.161, 0.0, 0.123), 13.0
CAMERA_POS = (0.345, 0.0, 0.03)


def rot_y(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def robot_model(camera=None, cam_pitch=0.0):
    spec = robot_spec()
    if camera is not None:
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, np.array([0.0, 1, 0]), np.deg2rad(cam_pitch))
        spec.body("base").add_geom(name="d435i", type=mujoco.mjtGeom.mjGEOM_BOX, size=CAM_BOX, pos=camera, quat=q,
                                   group=2, contype=0, conaffinity=0, mass=0.075)
    m = spec.compile()
    d = mujoco.MjData(m)
    d.qpos[:3] = 0, 0, HEIGHT
    for n, q in zip(JOINTS, STAND):
        d.qpos[m.joint(n).qposadr[0]] = q
    mujoco.mj_forward(m, d)
    return m, d


def cast(m, d, origin, dirs, groups=(0, 0, 1, 0, 0, 0)):
    """Distance to the robot's visible parts along dirs (n x 3, world), -1 without hit."""
    n = len(dirs)
    dist, geom = np.full(n, -1.0), np.full(n, -1, np.int32)
    mujoco.mj_multiRay(m, d, origin, dirs.astype(np.float64).ravel(), np.array(groups, np.uint8), 1, -1, geom, dist, None, n, 2.0)
    return dist


def lidar_mask(lidar, pitch, camera=None, cam_pitch=0.0, step=1.0):
    """Blocked directions of the lidar: [azimuth, elevation] in the sensor frame, grid of `step` degrees."""
    m, d = robot_model(camera, cam_pitch)
    az, el = np.arange(-180, 180, step), np.arange(LIDAR_V[0], LIDAR_V[1] + 1e-6, step)
    a, e = np.meshgrid(np.deg2rad(az), np.deg2rad(el), indexing="ij")
    dirs = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3) @ rot_y(pitch).T
    hit = cast(m, d, np.array(lidar) + [0, 0, HEIGHT], dirs) >= 0
    return az, el, hit.reshape(a.shape), dirs.reshape(*a.shape, 3)


def analyse(lidar, pitch, camera, cam_pitch):
    az, el, hit, dirs = lidar_mask(lidar, pitch, camera, cam_pitch)
    w = np.cos(np.deg2rad(el))
    own = lidar_mask(lidar, pitch)[2]
    out = {"lost_robot": float((own * w).sum() / (w.sum() * len(az))), "lost_total": float((hit * w).sum() / (w.sum() * len(az)))}
    h = HEIGHT + lidar[2]
    for name, lo, hi in (("front", -30, 30), ("side", 60, 120), ("rear", 150, 210)):
        a = np.abs(np.rad2deg(np.arctan2(dirs[..., 1], dirs[..., 0])))
        sel = (a >= lo) & (a <= hi) & ~hit
        down = np.rad2deg(np.arcsin(dirs[..., 2][sel]))
        if down.size == 0:
            continue
        low = np.percentile(down, 1)  # steepest free direction
        out[name] = {"lowest_deg": float(low), "floor_from_m": float(h / np.tan(np.deg2rad(-low))) if low < 0 else None,
                     # lowest obstacle that is hit at a distance of 1 and 2 m
                     "sees_height_at_1m": float(max(0, h + np.tan(np.deg2rad(low)))),
                     "sees_height_at_2m": float(max(0, h + 2 * np.tan(np.deg2rad(low))))}
    # camera: directions of the depth image that hit the robot, and the nearest floor
    m, d = robot_model()
    u, v = np.meshgrid(np.linspace(-1, 1, 45) * np.tan(np.deg2rad(CAM_FOV[0] / 2)), np.linspace(-1, 1, 31) * np.tan(np.deg2rad(CAM_FOV[1] / 2)))
    cd = np.stack([np.ones_like(u), -u, -v], -1).reshape(-1, 3)
    cd = cd / np.linalg.norm(cd, axis=1, keepdims=True) @ rot_y(cam_pitch).T
    front = np.array(camera) + [CAM_BOX[0] + 0.003, 0, HEIGHT]
    out["camera_lost"] = float((cast(m, d, front, cd) >= 0).mean())
    down = np.deg2rad(CAM_FOV[1] / 2 + cam_pitch)
    out["camera_floor_from_m"] = float((HEIGHT + camera[2]) / np.tan(down))
    out["camera_top_deg"] = CAM_FOV[1] / 2 - cam_pitch
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = {}
    LIDARS = {"bracket, 13 deg": (LIDAR_POS, LIDAR_PITCH), "bracket, level": (LIDAR_POS, 0),
              "10 cm higher, 13 deg": ((0.161, 0, 0.223), 13), "middle of the back": ((0.0, 0, 0.11), 0)}
    CAMS = {"on the head": ((0.285, 0, 0.092), 0), "in front of the head": (CAMERA_POS, 0),
            "in front, 10 deg down": (CAMERA_POS, 10), "in front, 20 deg down": (CAMERA_POS, 20)}
    for ln, (lp, la) in LIDARS.items():
        for cn, (cp, ca) in CAMS.items():
            r = rows[f"{ln} | {cn}"] = analyse(lp, la, cp, ca)
            if "front" not in r or "rear" not in r:
                continue
            print(f"{ln:20s} | {cn:22s} lost: robot {100*r['lost_robot']:4.1f}% with camera {100*r['lost_total']:4.1f}% | lowest front {r['front']['lowest_deg']:5.1f} "
                  f"side {r['side']['lowest_deg']:5.1f} rear {r['rear']['lowest_deg']:5.1f} deg | front sees height at 1 m {r['front']['sees_height_at_1m']:.2f}, 2 m {r['front']['sees_height_at_2m']:.2f} "
                  f"| camera lost {100*r['camera_lost']:.0f}% floor from {r['camera_floor_from_m']:.2f} m")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
