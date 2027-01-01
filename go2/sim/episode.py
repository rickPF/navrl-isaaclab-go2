"""One walk through a scene with simulated sensors and the navigator of core/."""

from __future__ import annotations

import heapq
import os
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

import navrl_go2_core as core

from .placement import CAMERA_POS, LIDAR_PITCH, LIDAR_POS
from .robot import DECIMATION, SIM_DT, Go2
from .sensors import L1, D435i, Mid360, Odometry, mat_quat
from .world import make_scene, scene_spec

MODELS = Path(__file__).resolve().parents[1] / "models"
STEP = SIM_DT * DECIMATION  # 0.02 s


@dataclass
class Options:
    sensors: str = "both"  # lidar | camera | both
    policy: str = str(MODELS / "navrl_policy.bin")
    lidar_pitch: float = LIDAR_PITCH
    camera_pitch: float = 10.0
    # errors of the assumed mounting of the camera: x, y, z [m], roll, pitch, yaw [deg]
    camera_error: tuple = (0, 0, 0, 0, 0, 0)
    lidar_delay: float = 0.02  # from the end of a frame until it arrives [s]
    camera_delay: float = 0.05
    odom_delay: float = 0.02
    fine_lidar: bool = False  # the pose of the lidar changes every 5 ms within a frame, not every 20 ms
    gyro: bool = False  # the navigator also gets the gyroscope of the lidar (200 Hz)
    own_lidar: bool = False  # the lidar in the head of the Go2 in place of the Mid-360, with the poses of CMU's SLAM (see Odometry)
    odom_every: int = 1  # steps of 0.02 s: 1 = 50 Hz; FAST-LIO gives a pose at the end of each lidar frame: 5 = 10 Hz
    camera_every: int = 3  # frames of 0.02 s: about 17 Hz
    camera_off_after: float = 1e9  # [s], for the failure test
    lidar_off_after: float = 1e9
    careful: bool = False  # people wait when the robot is close in front of them. Otherwise they do not see it
    true_tracks: bool = False  # the navigator is told where the people are and how fast they walk
    set: dict = field(default_factory=dict)  # changes to NavigatorConfig, e.g. {"shield.margin": 0.1}
    max_time: float = 60.0


def rpy_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def navigator_config(opt: Options, lidar: Mid360, camera_pos, camera_rot):
    cfg = core.NavigatorConfig()
    cfg.lidar.set_mount(lidar.pos, lidar.quat)
    e = opt.camera_error
    cfg.camera.set_mount(np.array(camera_pos) + e[:3], mat_quat(rpy_mat(*np.deg2rad(e[3:])) @ camera_rot))
    cfg.camera.min_range, cfg.camera.max_range = 0.25, 3.5
    cfg.lidar.max_range = 6.5
    if opt.own_lidar:  # as in config/cmu_slam.yaml
        cfg.map.view_up, cfg.tracker.min_height = -3.0, [0.12, 0.35]
    cfg.lidar.enabled, cfg.camera.enabled = opt.sensors != "camera", opt.sensors != "lidar"
    for key, value in opt.set.items():
        obj = cfg
        *path, last = key.split(".")
        for p in path:
            obj = getattr(obj, p)
        setattr(obj, last, value)
    return cfg


class Episode:
    """Physics, sensors with their delays, and the navigator."""

    def __init__(self, scene, opt: Options, seed=0, spec_hook=None):
        self.scene, self.opt = scene, opt
        self.rng = np.random.default_rng([7, seed])
        spec = scene_spec(scene)
        D435i.add_to(spec.body("base"), CAMERA_POS, opt.camera_pitch)
        if spec_hook:
            spec_hook(spec)
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.robot = Go2(self.m, self.d)
        self.robot.reset(*scene.start)
        self.people = [(self.m.body(f"person{i}").mocapid[0], p) for i, p in enumerate(scene.people)]
        self.lidar = L1(self.m, self.rng) if opt.own_lidar else Mid360(self.rng, LIDAR_POS, opt.lidar_pitch)
        self.camera = D435i(self.m, self.rng, CAMERA_POS, opt.camera_pitch) if opt.sensors != "lidar" else None
        self.odom = Odometry(self.rng)
        cam_rot = self.camera.R if self.camera else np.eye(3)
        self.nav = core.Navigator(navigator_config(opt, self.lidar, CAMERA_POS, cam_rot))
        self.nav.load_policy(opt.policy)
        self.gyro_bias = self.rng.normal(0, 0.01, 3)
        self.queue, self.n = [], 0
        self.k = 0
        self.frame_t0 = 0.0
        self.cmd = None
        self.log = {"path": [], "timing": []}
        self.obstacle = {g for g in range(self.m.ngeom) if self.m.geom_group[g] == 0 and self.m.geom(g).name != "floor"}
        self.last_depth = None
        self.trail = [self.d.qpos[:2].copy()] * 16

    @property
    def t(self):
        return self.k * STEP

    def later(self, delay, fn, *args):
        heapq.heappush(self.queue, (self.t + delay, self.n, fn, args))
        self.n += 1

    def add_odometry(self, t, p, q):
        self.nav.add_odometry(t, p, q)

    def add_gyro(self, t, w):  # four samples of 5 ms
        for i in range(DECIMATION):
            self.nav.add_gyro(t + (i + 1 - DECIMATION) * SIM_DT, w[i])

    def sense(self):
        opt, d = self.opt, self.d
        p, r = d.qpos[:3].copy(), self.robot.rot()
        if opt.gyro:
            self.later(0.005, self.add_gyro, self.t, self.robot.gyro + self.gyro_bias + self.rng.normal(0, 0.02, (DECIMATION, 3)))
        pose = self.odom(p, r)
        if self.k % opt.odom_every == opt.odom_every - 1:
            self.later(opt.odom_delay, self.add_odometry, self.t, *pose)
        if opt.own_lidar:
            for t, points, offsets in self.lidar.frames(self.m, d, self.robot, self.t, SIM_DT):
                self.later(opt.odom_delay, self.nav.add_lidar, t, points @ self.lidar.turn, offsets)
        elif opt.sensors != "camera" and self.t < opt.lidar_off_after:
            for q in self.robot.poses if opt.fine_lidar else [(p, r)]:
                self.lidar.slice(self.m, d, *q, SIM_DT if opt.fine_lidar else STEP)
            if self.k % 5 == 4:
                dt = SIM_DT if opt.fine_lidar else STEP
                pts = np.concatenate(self.lidar.parts)
                off = np.concatenate([np.full(len(q), dt * i, np.float32) for i, q in enumerate(self.lidar.parts)])
                self.later(opt.lidar_delay, self.nav.add_lidar, self.t - (len(self.lidar.parts) - 1) * dt, pts, off)
                self.lidar.parts = []
        if self.camera and self.k % opt.camera_every == 0 and self.t < opt.camera_off_after:
            z = self.last_depth = self.camera.capture(d)
            c = self.camera
            self.later(opt.camera_delay, self.nav.add_depth, self.t, z, c.fx, c.fy, c.cx, c.cy)

    def step(self):
        """0.02 s of physics, then the sensors."""
        for i, p in self.people:
            p.look(self.t, STEP, self.d.qpos[:2])
            self.d.mocap_pos[i, :2] = p.state(self.t)[0]
        self.robot.step()
        self.k += 1
        self.trail = self.trail[1:] + [self.d.qpos[:2].copy()]
        self.sense()
        while self.queue and self.queue[0][0] <= self.t + 1e-9:
            _, _, fn, args = heapq.heappop(self.queue)
            fn(*args)

    def tell_tracks(self):
        c, s = np.cos(self.odom.yaw), np.sin(self.odom.yaw)
        r = np.array([[c, -s], [s, c]])
        out = []
        for _, q in self.people:
            x, v = q.state(self.t)
            if np.linalg.norm(x - self.d.qpos[:2]) < 6.0:
                out.append([*(r @ x + self.odom.p[:2]), *(r @ v), 2 * q.radius, q.height])
        self.nav.set_true_tracks(self.t, out)

    def contact(self):
        """Name of the obstacle that the robot touches, or None."""
        for c in range(self.d.ncon):
            g = self.d.contact.geom[c]
            for a, b in ((g[0], g[1]), (g[1], g[0])):
                if a in self.obstacle and b in self.robot.geoms:
                    return self.m.geom(a).name
        return None

    def blame(self, hit):
        """What was hit. Did the robot walk into the person, or the person into the robot? (motion of the last 0.3 s)

        Returns a name, the speed of the robot toward the person and that of the person toward the robot."""
        if not hit.startswith("person"):
            return (self.scene.statics[int(hit[6:])].kind if hit.startswith("static") else hit), None, None
        p = self.d.qpos[:2]
        x, v = self.scene.people[int(hit[6:])].state(self.t)
        e = (x - p) / np.linalg.norm(x - p)
        robot, person = float((p - self.trail[0]) @ e / 0.3), float(-v @ e)
        return "person" if robot > 0.15 else "person walked into it", robot, person

    def command(self, cmd):
        self.robot.cmd[:] = cmd.vx, cmd.vy, cmd.wz
        self.cmd = cmd


def run(kind, seed, opt: Options, on_step=None):
    """Walks to the goal. Returns a dict with the outcome."""
    scene = make_scene(kind, seed)
    for p in scene.people:
        p.careful = opt.careful
    ep = Episode(scene, opt, seed)
    for _ in range(50):  # stand still for a second: the sensors see the surroundings, the filters settle
        ep.step()
    c, s = np.cos(ep.odom.yaw), np.sin(ep.odom.yaw)
    ep.nav.set_goal(np.array([[c, -s], [s, c]]) @ scene.goal + ep.odom.p[:2])
    out = {"kind": kind, "seed": seed, "sensors": opt.sensors, "outcome": "timeout", "hit": None}
    travelled, last, shielded, impatient, steps = 0.0, ep.d.qpos[:2].copy(), 0, 0, 0
    times = []
    while ep.t < opt.max_time:
        if ep.k % 2 == 0:
            if opt.true_tracks:
                ep.tell_tracks()
            cmd = ep.nav.step(ep.t)
            ep.command(cmd)
            shielded += cmd.shielded
            impatient += cmd.impatient
            steps += 1
            tm = ep.nav.timing
            times.append([tm.lidar, tm.camera, tm.map, tm.guide, tm.policy, tm.shield])
        ep.step()
        p = ep.d.qpos[:2].copy()
        travelled += np.linalg.norm(p - last)
        last = p
        if on_step:
            on_step(ep)
        hit = ep.contact()
        if hit:
            out["outcome"] = "collision"
            out["hit"], out["robot_speed"], out["person_speed"] = ep.blame(hit)
            break
        if ep.robot.fallen():
            out["outcome"] = "fall"
            break
        if ep.cmd.state == core.State.REACHED:
            out["goal_error"] = float(np.linalg.norm(p - scene.goal))
            out["outcome"] = "success" if out["goal_error"] < 1.0 else "wrong place"
            break
    t = np.array(times)
    out.update(time=ep.t - 1.0, path=travelled, shielded=shielded / max(1, steps), impatient=impatient / max(1, steps), x=float(p[0]), y=float(p[1]),
               ms=[float(v) for v in t.mean(0)], ms_max=[float(v) for v in t.max(0)])
    if ep.camera:
        ep.camera.renderer.close()
    return out
