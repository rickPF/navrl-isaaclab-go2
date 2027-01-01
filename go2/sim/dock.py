"""Docking and whole missions in the simulation.

python -m sim.dock --n 50                          # from random places in front of the dock
python -m sim.dock --n 50 --error --teach          # with a badly mounted camera, after teaching
python -m sim.dock --n 26 --mission config/mission_example.yaml [--battery 27]     # whole missions in random rooms
python -m sim.dock --n 1 --mission config/mission_example.yaml --video out/mission.mp4

The dock is a board with markers behind a flat pad. The world frame of the simulation is the frame of the dock. Charging
starts if the robot lies within CONTACT of the right place. That tolerance is assumed: Unitree gives no number.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np

from .batch import parallel
from .episode import STEP, Episode, Options, core, mujoco, rpy_mat
from .placement import CAMERA_POS, rot_y
from .sensors import OPTICAL, mat_quat
from .world import Person, Scene, Static

from navrl_go2.docking import Action, DockConfig, Docking
from navrl_go2.marker import Camera, Marker, board_image, wrap
from navrl_go2.mission import Mission, dock_config, load

CONTACT = (0.04, 0.03, np.deg2rad(6))
BOARD = 0.44, 0.10, 0.50  # width, lower and upper edge [m]
COLOUR_POS = np.array(CAMERA_POS) + [0, 0.015, 0]  # the colour image is taken 15 mm to the left of the depth image


class ColourCamera:
    """The colour camera of the D435i: 848 x 480, 69 deg wide. Assumed: blur, noise, changing light, 60 ms delay."""

    W, H = 848, 480
    f = W / 2 / np.tan(np.deg2rad(69 / 2))
    K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]])

    def __init__(self, model, rng, pitch=10.0):
        self.rng, self.R = rng, rot_y(pitch) @ OPTICAL
        self.renderer = mujoco.Renderer(model, self.H, self.W)
        self.light = rng.uniform(0.5, 1.2)
        self.last = None

    @staticmethod
    def add_to(body, pitch=10.0):
        fovy = np.rad2deg(2 * np.arctan(ColourCamera.H / 2 / ColourCamera.f))
        body.add_camera(name="colour", pos=COLOUR_POS, quat=mat_quat(rot_y(pitch) @ OPTICAL @ np.diag([1.0, -1, -1])), fovy=fovy)

    def capture(self, d, turn_rate=0.0):
        import cv2

        self.renderer.update_scene(d, camera="colour")
        g = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2GRAY).astype(np.float32)
        smear = abs(turn_rate) * self.f * 0.01  # exposure of 10 ms
        if smear > 1.0:
            g = cv2.blur(g, (int(round(smear)), 1))
        g = cv2.GaussianBlur(g, (0, 0), 0.7) * self.light + self.rng.normal(0, 5.0, g.shape)
        self.last = np.clip(g, 0, 255).astype(np.uint8)
        return self.last


def add_dock(spec, cfg: DockConfig):
    """The board stands at x = 0 and faces the robot, which comes from -x."""
    w, lo, hi = BOARD
    img = np.repeat(board_image(cfg.dictionary, cfg.markers, w, lo, hi, 1500)[:, :, None], 3, 2)
    tex = spec.add_texture(name="board", type=mujoco.mjtTexture.mjTEXTURE_2D, width=img.shape[1], height=img.shape[0], nchannel=3)
    tex.data = img.tobytes()
    mat = spec.add_material(name="board", specular=0.0, shininess=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "board"
    # A box whose local z axis points to the robot, x to its right, y up.
    r = np.array([[0, 0, -1.0], [-1, 0, 0], [0, 1, 0]])
    spec.worldbody.add_geom(name="board", type=mujoco.mjtGeom.mjGEOM_BOX, size=[w / 2, (hi - lo) / 2, 0.01], pos=[0.01, 0, (hi + lo) / 2],
                            quat=mat_quat(r), material="board")
    # 1 cm high. It goes on below the floor: feet get stuck in the edge of a thin box.
    spec.worldbody.add_geom(name="pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=[*PAD, 0.05], pos=[cfg.docked[0], cfg.docked[1], -0.04],
                            rgba=[0.25, 0.27, 0.3, 1])


PAD = 0.45, 0.30  # half length and half width of the plate on which the robot lies [m]
ASIDE = {"yield": core.Aside.YIELD, "along": core.Aside.ALONG, "never": core.Aside.NEVER}
FAST_LIO = dict(gyro=True, odom_every=5, odom_delay=0.05)  # 10 poses per second, 50 ms late


class DockWorld(Episode):
    """The robot, its sensors, the navigator and the mission."""

    def __init__(self, scene, seed, cfg: DockConfig, camera_error=np.zeros(6), focal_error=0.0, opt=None):
        self.cfg = cfg

        def hook(spec):
            add_dock(spec, cfg)
            ColourCamera.add_to(spec.body("base"))
            if self.imu_mount is not None:
                spec.body("base").add_site(name="lidar_imu", pos=self.imu_mount[0], quat=self.imu_mount[1])
                spec.add_sensor(name="accelerometer", type=mujoco.mjtSensor.mjSENS_ACCELEROMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="lidar_imu")

        super().__init__(scene, opt or Options(**FAST_LIO), seed, hook)
        for name in ("board", "pad"):
            self.obstacle.discard(self.m.geom(name).id)
        self.colour = ColourCamera(self.m, self.rng)
        k = self.colour.K.copy()
        k[0, 0] *= 1 + focal_error
        k[1, 1] *= 1 + focal_error
        e = np.asarray(camera_error, float)
        self.docking = Docking(cfg, Camera(k, COLOUR_POS + e[:3], rpy_mat(*np.deg2rad(e[3:])) @ self.colour.R))
        self.odom.p[:2], self.odom.yaw = self.rng.uniform(-5, 5, 2), self.rng.uniform(-np.pi, np.pi)
        self.odom.slip = self.opt.own_lidar
        self.mission, self.images = None, False
        self.battery, self.goal, self.cmd = 60.0, None, None
        self.track = []

    def close(self):
        self.camera.renderer.close()
        self.colour.renderer.close()

    def to_odom(self, pose):
        """x, y, heading: world -> odometry frame."""
        c, s = np.cos(self.odom.yaw), np.sin(self.odom.yaw)
        return np.array([c * pose[0] - s * pose[1] + self.odom.p[0], s * pose[0] + c * pose[1] + self.odom.p[1], wrap(pose[2] + self.odom.yaw)])

    def pose(self):
        return np.array([*self.d.qpos[:2], self.robot.yaw])

    def error(self):
        """Of the body relative to the docked position: forward, left [m], turn [rad]."""
        e = self.pose() - self.cfg_true
        return np.array([e[0], e[1], wrap(e[2])])

    cfg_true = np.array([-0.75, 0.0, 0.0])
    imu_mount = None  # position and quaternion in the body frame: then the robot has an accelerometer there

    def add_odometry(self, t, p, q):
        super().add_odometry(t, p, q)
        self.tell_pose()

    def add_gyro(self, t, w):
        super().add_gyro(t, w)
        self.tell_pose()

    def tell_pose(self):
        """The docking and the mission get the poses of the navigator, as in ROS: it fills the gaps of a slow odometry."""
        pose = self.nav.pose()
        if pose is not None:
            t, *self.body = pose
            self.docking.add_odometry(t, *self.body)

    def sense(self):
        super().sense()
        if self.images and self.k % 5 == 0:
            g = self.colour.capture(self.d, self.d.qvel[5])
            self.later(0.06, self.docking.add_image, self.t + self.rng.normal(0, 0.005), g)

    @property
    def charging(self):
        return bool(self.robot.mode == "lie" and self.d.time - self.robot.t_mode > 1.5 and (np.abs(self.error()) < CONTACT).all())

    def act(self, a):
        """Does what an Action says."""
        r, t = self.robot, self.t
        if a.mode in ("lie", "stand"):
            if a.mode == "lie" and r.mode != "lie":
                r.cmd[:] = r.cmd_now[:] = 0
                r.set_mode("lie")
            elif a.mode == "stand" and r.mode == "lie":
                r.set_mode("stand")
            return
        if a.mode == "goto":
            if self.goal is None or np.hypot(*(np.array(a.goal) - self.goal)) > 0.01:
                self.goal = np.array(a.goal)
                self.nav.set_goal(self.goal)
            self.command(self.nav.step(t))
            return
        self.goal = None
        x, y, radius = self.docking.keep_out
        self.nav.set_keep_out((x, y), radius)
        self.command(self.nav.drive(t, *(a.vel if a.mode == "drive" else (0.0, 0.0, 0.0)), a.margin, ASIDE[a.aside]))
        if self.cmd.state == core.State.YIELDING:
            self.docking.yielded()

    def tick(self):
        """One cycle of the mission (0.04 s)."""
        m, (p, q) = self.mission, self.body
        yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        reached = self.goal is not None and self.cmd.state == core.State.REACHED
        self.battery += (2.0 if self.charging else -0.1) * 2 * STEP
        a = m.step(self.t, p, yaw, reached, self.battery, self.charging)
        self.images = self.docking.wants_images
        self.act(a)
        for _ in range(2):
            self.step()


def start_pose(rng):
    """In front of the dock, 2 to 5 m away, looking anywhere."""
    r, a = rng.uniform(2.0, 5.0), rng.uniform(-1.0, 1.0)
    return -0.75 - r * np.cos(a), r * np.sin(a), rng.uniform(-np.pi, np.pi)


def bad_camera(rng):
    """Errors of a mount that was measured with a ruler, and of the focal length."""
    return np.r_[rng.normal(0, 0.008, 3), rng.normal(0, 1.2, 3)], rng.normal(0, 0.004)


def teach(seed, cfg, err, focal, opt):
    """The robot lies in the right place and measures it."""
    w = DockWorld(Scene("dock", seed, start=(*DockWorld.cfg_true[:2], 0.0)), seed + 100000, cfg, err, focal, opt)
    w.act(Action("lie"))
    while w.t < 3.0:
        w.step()
    e = w.error()  # it does not lie exactly in the right place; a person would correct that
    w.docking.teach(w.t)
    while not w.docking.done:
        w.images = w.docking.wants_images
        w.act(w.docking.step(w.t))
        w.step()
    w.close()
    docked, shift = w.docking.taught
    return tuple(np.array(docked) - e), shift


def one(job):
    seed, error, taught, person, markers, opt = job
    opt = Options(**{**FAST_LIO, **opt})
    rng = np.random.default_rng([99, seed])
    cfg = DockConfig(markers=[Marker(**m) for m in markers], own_steps=opt.own_lidar, look_ahead=0.0)
    err, focal = bad_camera(rng) if error else (np.zeros(6), 0.0)
    if taught:
        cfg.docked, cfg.lie_shift = teach(seed, cfg, err, focal, opt)
    people = []
    if person:  # walks back and forth between the robot and the dock
        y = rng.uniform(2.0, 3.0)
        people = [Person(np.array([rng.uniform(-2.0, -1.5), -y]), np.array([rng.uniform(-2.0, -1.5), y]), rng.uniform(0.5, 1.0), rng.uniform(0, 10),
                         careful=person == "careful")]
    w = DockWorld(Scene("dock", seed, people=people, start=start_pose(rng)), seed, cfg, err, focal, opt)
    for _ in range(50):
        w.step()
    guess = w.to_odom(np.r_[rng.normal(0, 0.25, 2), rng.normal(0, np.deg2rad(8))])
    log = []
    spec = load("frame: odom\nsteps: [dock]\ndock: {pose: [%f, %f, %f]}\n" % (*guess[:2], np.rad2deg(guess[2])))
    w.mission = Mission(spec, w.docking, log.append)
    out = {"seed": seed, "outcome": "timeout", "hit": None}
    before, reasons = None, []
    while w.t < 180:
        w.tick()
        if w.docking.state == "settle":
            before = w.error()
        if w.docking.attempt > len(reasons) + 1:
            reasons.append(w.docking.reason)
        hit = w.contact()
        if hit or w.robot.fallen():
            out.update(outcome="fall" if not hit else "collision", hit=w.blame(hit)[0] if hit else None)
            break
        if w.mission.done:
            out["outcome"] = "docked" if not w.mission.failed else w.mission.failed
            break
    e = w.error()
    out.update(time=w.t - 1.0, attempts=w.docking.attempt, reasons=reasons, error=[float(e[0]), float(e[1]), float(np.rad2deg(e[2]))],
               before=None if before is None else [float(before[0]), float(before[1]), float(np.rad2deg(before[2]))], log=log)
    w.close()
    return out


def room(spec, rng, person, furniture=False):
    """A room of 9 x 8 m with the dock at one wall, obstacles and two people. It is at x < 0, the mission's x at -x. The walls are bare,
    or there is furniture along them. A SLAM needs something like that if its lidar sees only the lower part of the room."""
    out = [Static("wall", 0.17, 0, (0.05, 4.2), 1.2), Static("wall", -9.1, 0, (0.05, 4.2), 1.2),
           Static("wall", -4.5, 4.15, (4.6, 0.05), 1.2), Static("wall", -4.5, -4.15, (4.6, 0.05), 1.2)]
    keep = [(np.array([-v[0], -v[1]]), 0.7) for k, v in spec["steps"] if k == "goto"] + [(np.array([-1.0, 0]), 1.8)]
    things = []
    for what in ["pillar"] * 4 + ["low"] * 4 + ["pole"] * 2:
        for _ in range(500):
            c = np.array([rng.uniform(-8.2, -2.4), rng.uniform(-3.4, 3.4)])
            h = {"pillar": rng.uniform(0.4, 1.8), "low": rng.uniform(0.12, 0.28), "pole": rng.uniform(1.0, 1.8)}[what]
            o = Static(what, *c, (0.02,), h, 0.0, "cylinder") if what == "pole" else Static(what, *c, tuple(rng.uniform(0.15, 0.35, 2)), h, rng.uniform(0, np.pi))
            if all(np.linalg.norm(c - k) > o.radius + r for k, r in keep) and all(np.hypot(o.x - s.x, o.y - s.y) > o.radius + s.radius + 0.8 for s in things):
                things.append(o)
                break
    people = []
    while person and len(people) < 2:
        x = rng.uniform(-7.5, -1.6, 2)
        a, b = np.array([x[0], -3.6]), np.array([x[1], 3.6])
        u = (b - a) / np.linalg.norm(b - a)
        if all(abs((np.array([s.x, s.y]) - a) @ [-u[1], u[0]]) > s.radius + 0.35 for s in things) or rng.random() < 0.01:
            people.append(Person(a, b, rng.uniform(0.5, 1.0), rng.uniform(0, 20), careful=person == "careful"))
    if furniture:  # 0.3 to 0.6 m deep, not in the way of the mission, and not beside the dock, where the robot needs room
        for x, y, along, length in ((0.12, 0, 1, 4.0), (-9.05, 0, 1, 4.0), (-4.5, 4.1, 0, 4.3), (-4.5, -4.1, 0, 4.3)):
            a = -length
            while a < length - 0.4:
                w, d, h = rng.uniform(0.4, 1.2), rng.uniform(0.3, 0.6), rng.uniform(0.4, 1.6)
                b = min(length, a + w)
                c = np.array([x, y]) + 0.5 * (a + b) * np.eye(2)[along] - 0.5 * d * np.sign([x + 4.5, y]) * np.eye(2)[1 - along]
                half = (0.5 * d, 0.5 * (b - a)) if along else (0.5 * (b - a), 0.5 * d)
                gap = [np.linalg.norm(np.maximum(np.abs(c - k) - half, 0)) for k, _ in keep[:-1]]
                if not (along and x > 0 and a < 1.0 and b > -1.0) and min(gap, default=9) > 0.8 and rng.random() < 0.7:
                    out.append(Static("furniture", *c, half, h))
                a = b + rng.uniform(0.0, 0.8)
    return out + things, people


def building(spec, rng, person, furniture=False):
    """The room with the dock, and behind its door a corridor that leads straight towards a second room but is closed at its
    end, 11 m behind the last junction. The way around is about 30 m long. The map of the navigator reaches 8 m. The walls are bare,
    or there are pillars and cupboards along them. A SLAM needs something like that to measure how far it goes along a wall."""
    out, people = room(spec, rng, person, furniture)
    wall = lambda a, b, c, d: Static("wall", 0.5 * (a + b), 0.5 * (c + d), (max(0.05, 0.5 * (b - a)), max(0.05, 0.5 * (d - c))), 1.2)
    out = [s for s in out if s.x > -9.0 and np.hypot(s.x + 9.1, s.y) > 1.5]
    if furniture:
        for along, at, a, b, into in ((0, -1.05, -21.7, -9.5, 1), (0, 1.05, -21.7, -12.2, -1), (1, -10.05, 1.4, 6.8, -1), (1, -11.95, 1.4, 5.0, 1),
                                      (0, 7.15, -29.7, -10.4, -1), (0, 5.25, -25.2, -12.2, 1), (1, -29.95, -3.7, 6.8, 1), (1, -22.05, -3.7, 5.0, -1)):
            a += rng.uniform(0.0, 1.5)
            while a < b - 0.9:
                w, d, h = rng.uniform(0.2, 0.9), rng.uniform(0.1, 0.3), rng.choice([1.2, rng.uniform(0.3, 0.9)])
                c = (a + 0.5 * w, at + 0.5 * d * into)
                out.append(Static("furniture", *(c, c[::-1])[along], ((0.5 * w, 0.5 * d), (0.5 * d, 0.5 * w))[along], h))
                a += w + rng.uniform(1.0, 3.0)
    return out + [
        wall(-9.1, -9.1, -4.2, -0.7), wall(-9.1, -9.1, 0.7, 4.2),  # with a door
        wall(-22.0, -9.1, -1.1, -1.1), wall(-10.0, -9.1, 1.1, 1.1), wall(-22.0, -12.0, 1.1, 1.1), wall(-22.0, -22.0, -4.0, 5.2),  # the closed corridor
        wall(-10.0, -10.0, 1.1, 7.2), wall(-12.0, -12.0, 1.1, 5.2),  # from the junction
        wall(-30.0, -10.0, 7.2, 7.2), wall(-25.4, -12.0, 5.2, 5.2), wall(-30.0, -26.8, 5.2, 5.2),  # the other corridor, and a door
        wall(-30.0, -30.0, -4.0, 7.2), wall(-30.0, -22.0, -4.0, -4.0)], people


class Film:
    """Video of a mission: the scene, the image of the colour camera, and what the robot is doing."""

    def __init__(self, path, world, title=""):
        import subprocess

        self.w, self.size, self.title = world, (1280, 720), title
        self.r = mujoco.Renderer(world.m, 720, 1280)
        self.cam = mujoco.MjvCamera()
        self.look = None
        self.pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "25", "-i", "-",
                                      "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart", path], stdin=subprocess.PIPE)

    def frame(self):
        import cv2

        w = self.w
        p = w.d.qpos[:3].copy()
        p[2] = 0.25
        self.look = p if self.look is None else self.look + 0.03 * (p - self.look)
        self.cam.lookat, self.cam.distance, self.cam.azimuth, self.cam.elevation = self.look, 4.6, 35.0, -38.0
        self.r.update_scene(w.d, self.cam)
        img = self.r.render().copy()
        if w.colour.last is not None and w.docking.wants_images:
            g = cv2.cvtColor(w.colour.last, cv2.COLOR_GRAY2BGR)
            for i, c in w.docking.detector.find(w.colour.last):
                cv2.polylines(g, [np.round(c).astype(np.int32)], True, (0, 230, 0), 5, cv2.LINE_AA)
            g = cv2.resize(g, (424, 240), interpolation=cv2.INTER_AREA)
            img[16:256, 840:1264] = g
        t = f"{w.t - 1.0:5.1f} s   {self.title}{w.mission.text if not w.mission.done else 'mission done'}"
        if w.mission.step_name in ("dock", "undock") and w.docking.state not in ("idle",):
            t += f"  -  {w.docking.state}"
        t += f"      battery {w.battery:.0f} %" + ("  charging" if w.charging else "")
        img[672:] = (0.35 * img[672:]).astype(np.uint8)
        cv2.putText(img, t, (24, 704), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        self.pipe.stdin.write(img.tobytes())

    def close(self):
        self.pipe.stdin.close()
        self.pipe.wait()
        self.r.close()


def whole(job):
    """A whole mission, from the dock and back."""
    seed, path, person, battery, furniture, video, limit, opt = job
    rng = np.random.default_rng([98, seed])
    spec = load(path)
    cfg = dock_config(spec.get("dock"))
    cfg.own_steps |= opt.get("own_lidar", False)
    cfg.look_ahead = 0.0  # the odometry does not slip that much here, and each image takes time
    statics, people = room(spec, rng, person, furniture)
    w = DockWorld(Scene("mission", seed, statics, people, start=(*DockWorld.cfg_true[:2], 0.0)), seed, cfg, opt=Options(**{**FAST_LIO, **opt}))
    w.robot.set_mode("lie")
    while w.t < 3.0:
        w.step()
    w.battery = battery
    log = []
    w.mission = Mission(spec, w.docking, lambda s: log.append(f"{w.t - 3.0:.1f} s: {s}"))
    out = {"seed": seed, "outcome": "timeout", "hit": None, "docked": [], "goals": []}
    film = Film(video, w) if video else None
    wp, state, path_ = None, "", []
    t0 = w.t
    while w.t < limit:
        kind, value = w.mission.steps[0]
        w.tick()
        if film:
            film.frame()
        if w.k % 10 == 0:
            path_.append([round(float(v), 2) for v in w.pose()] + [w.mission.step_name])
        if kind == "goto" and w.goal is not None and w.cmd.state == core.State.REACHED and wp is not w.mission.steps[0]:
            wp = w.mission.steps[0]  # how far is it from the waypoint in the frame of the dock?
            out["goals"].append(float(np.hypot(*(w.pose()[:2] + np.array(value[:2])))))
        if w.docking.state != state:
            state = w.docking.state
            if state == "docked":
                out["docked"].append([*map(float, w.error()), w.docking.attempt])
        hit = w.contact()
        if hit or w.robot.fallen():
            out.update(outcome="fall" if not hit else "collision", hit=w.blame(hit)[0] if hit else None)
            break
        if w.mission.done:
            out["outcome"] = w.mission.failed or "done"
            break
    out.update(time=w.t - t0, log=log, path=path_, statics=[[s.kind, s.x, s.y, *s.size, s.yaw, s.shape] for s in statics])
    if film:
        for _ in range(50):
            w.step()
            if w.k % 2 == 0:
                film.frame()
        film.close()
    w.close()
    return out


def whole_summary(name, rows):
    ok = [r for r in rows if r["outcome"] == "done"]
    d = np.array([x for r in rows for x in r["docked"]])
    g = np.array([x for r in rows for x in r["goals"]])
    print(f"{name}: completed {len(ok)} of {len(rows)}, median time {np.median([r['time'] for r in ok]) if ok else 0:.0f} s")
    if len(d):
        print(f"  dockings {len(d)}, at the first attempt {int((d[:, 3] == 1).sum())}; waypoints reached {len(g)}, "
              f"distance from them: median {100 * np.median(g):.0f} cm, largest {100 * g.max():.0f} cm")
    bad = {}
    for r in rows:
        if r["outcome"] != "done":
            bad.setdefault(r["outcome"] + (f" ({r['hit']})" if r["hit"] else ""), []).append(r["seed"])
    for k, v in bad.items():
        print(f"  {k}: seeds {v}")


def summary(name, rows):
    ok = [r for r in rows if r["outcome"] == "docked"]
    print(f"{name}: docked {len(ok)} of {len(rows)}, at the first attempt {sum(r['attempts'] == 1 for r in ok)}, "
          f"median time {np.median([r['time'] for r in ok]) if ok else 0:.0f} s")
    for key, what in (("before", "standing"), ("error", "lying   ")):
        e = np.array([r[key] for r in ok if r[key]])
        if len(e):
            a = np.abs(e)
            print(f"  {what}: mean x {100*e[:,0].mean():+.1f} cm, y {100*e[:,1].mean():+.1f} cm, turn {e[:,2].mean():+.1f} deg; "
                  f"95 % within x {100*np.quantile(a[:,0],.95):.1f} cm, y {100*np.quantile(a[:,1],.95):.1f} cm, turn {np.quantile(a[:,2],.95):.1f} deg; "
                  f"largest {100*a[:,0].max():.1f} cm, {100*a[:,1].max():.1f} cm, {a[:,2].max():.1f} deg")
    again = {}
    for r in rows:
        for x in r["reasons"]:
            again[x] = again.get(x, 0) + 1
    if again:
        print("  further attempts: " + ", ".join(f"{k} {v}" for k, v in sorted(again.items(), key=lambda x: -x[1])))
    bad = {}
    for r in rows:
        if r["outcome"] != "docked":
            bad.setdefault(r["outcome"] + (f" ({r['hit']})" if r["hit"] else ""), []).append(r["seed"])
    for k, v in bad.items():
        print(f"  {k}: seeds {v}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--error", action="store_true", help="the camera is not mounted where the software thinks it is")
    ap.add_argument("--teach", action="store_true", help="the docked position is taught first")
    ap.add_argument("--person", choices=("careful", "blind"), help="a person walks back and forth between the robot and the dock. "
                    "A careful one waits when the robot is in the way, a blind one walks into it")
    ap.add_argument("--markers", default="[{id: 0, size: 0.16, y: 0.0, z: 0.30}]")
    ap.add_argument("--odom-delay", type=float, default=FAST_LIO["odom_delay"], help="how late the poses arrive [s]")
    ap.add_argument("--own-lidar", action="store_true", help="the lidar in the head of the Go2 in place of the Mid-360, and an odometry like that of CMU's "
                    "SLAM with it: wrong to the side in front of the dock")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="changes to the NavigatorConfig, for example shield.margin=0.1")
    ap.add_argument("--mission", help="mission file: whole missions instead of dockings")
    ap.add_argument("--battery", type=float, default=60.0, help="at the start of the mission [%%]")
    ap.add_argument("--furniture", action="store_true", help="missions: furniture along the walls, not bare walls")
    ap.add_argument("--video", help="mp4 of the first mission")
    ap.add_argument("--limit", type=float, default=300.0, help="longest mission [s]")
    ap.add_argument("--out")
    a = ap.parse_args()
    import yaml

    opt = {"odom_delay": a.odom_delay, "set": {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}}
    if a.own_lidar:
        opt |= {"own_lidar": True, "gyro": False, "odom_every": 1, "odom_delay": 0.09}
    t0 = time.time()
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.mission:
        jobs = [(s, a.mission, a.person, a.battery, a.furniture, a.video if s == a.first else None, a.limit, opt) for s in range(a.first, a.first + a.n)]
        rows = parallel(whole, jobs, a.jobs, renew=10)
        if a.out:
            Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
        whole_summary(f"mission {Path(a.mission).name}, people {a.person}, battery {a.battery:.0f} %", rows)
        print(f"{time.time() - t0:.0f} s")
        return
    jobs = [(s, a.error, a.teach, a.person, yaml.safe_load(a.markers), opt) for s in range(a.first, a.first + a.n)]
    rows = parallel(one, jobs, a.jobs, renew=10)
    if a.out:
        Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary(f"camera error {a.error}, taught {a.teach}, person {a.person}", rows)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
