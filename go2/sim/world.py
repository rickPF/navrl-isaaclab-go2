"""Random test scenes: the robot walks 12 m from (0, 0) to (12, 0) through a field of obstacles.

pillars  static obstacles, 0.4 to 1.8 m high: both sensors can see them
low      boxes, 0.12 to 0.28 m high: too high to walk over, and hard to see for the lidar
people   5 cylinders as large as a person that walk back and forth across the field at 0.4 to 1.2 m/s, as dense as the
         moving obstacles in NavRL's training. They do not avoid the robot, and they come from all sides
mixed    pillars, low boxes, thin poles and people
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .robot import robot_spec

KINDS = ("pillars", "low", "people", "mixed")
GOAL = np.array([12.0, 0.0])


@dataclass
class Static:
    kind: str
    x: float
    y: float
    size: tuple  # box: half x, half y; cylinder: radius
    height: float
    yaw: float = 0.0
    shape: str = "box"

    @property
    def radius(self):
        return float(np.hypot(*self.size)) if self.shape == "box" else self.size[0]


@dataclass
class Person:
    a: np.ndarray
    b: np.ndarray
    speed: float
    phase: float  # [s]
    radius: float = 0.25
    height: float = 1.7
    accel: float = 1.0
    pause: float = 0.5
    careful: bool = False  # waits while the robot is in the way. Otherwise it does not see the robot
    lag: float = 0.0  # how long it has waited [s]
    rate: float = 1.0  # 1: walks, 0: waits
    ahead: np.ndarray | None = None  # direction in which it walks

    def _leg(self):
        length = float(np.linalg.norm(self.b - self.a))
        v = min(self.speed, np.sqrt(self.accel * length))
        return length, v, length / v + v / self.accel

    def state(self, t):
        """Position and velocity at time t: walks to b, waits, walks back, waits."""
        length, v, leg = self._leg()
        t = (t - self.lag + self.phase) % (2 * (leg + self.pause))
        back = t >= leg + self.pause
        t = t - (leg + self.pause) if back else t
        ta = v / self.accel
        if t < ta:
            s, u = 0.5 * self.accel * t * t, self.accel * t
        elif t < leg - ta:
            s, u = v * (t - 0.5 * ta), v
        elif t < leg:
            s, u = length - 0.5 * self.accel * (leg - t) ** 2, self.accel * (leg - t)
        else:
            s, u = length, 0.0
        d = (self.b - self.a) / length
        u *= self.rate
        return (self.b - s * d, -u * d) if back else (self.a + s * d, u * d)

    def look(self, t, dt, robot):
        """To be called at every step: a careful person slows down and waits when the robot is close in front."""
        if not self.careful:
            return
        p, v = self.state(t)
        if np.linalg.norm(v) > 0.01:
            self.ahead = v / np.linalg.norm(v)
        blocked = False
        if self.ahead is not None:
            e = robot - p
            along, side = e @ self.ahead, abs(e @ [-self.ahead[1], self.ahead[0]])
            blocked = -0.2 < along < 1.0 + 0.3 * self.speed and side < 0.7
        self.rate = float(np.clip(self.rate + (-dt if blocked else dt) / 0.4, 0.0, 1.0))
        self.lag += (1.0 - self.rate) * dt


@dataclass
class Scene:
    kind: str
    seed: int
    statics: list = field(default_factory=list)
    people: list = field(default_factory=list)
    start: tuple = (0.0, 0.0, 0.0)
    goal: np.ndarray = field(default_factory=lambda: GOAL.copy())


def _path_exists(statics, clearance=0.33, res=0.1):
    """Is there a way for a robot of this half width?"""
    xs, ys = np.arange(-1, 13.5, res), np.arange(-6, 6.01, res)
    free = np.ones((len(xs), len(ys)), bool)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    for s in statics:
        free &= np.hypot(gx - s.x, gy - s.y) > s.radius + clearance
    i0, j0 = int(1 / res), int(6 / res)
    seen = np.zeros_like(free)
    seen[i0, j0] = True
    stack = [(i0, j0)]
    while stack:
        i, j = stack.pop()
        if xs[i] > 12.0:
            return True
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < len(xs) and 0 <= b < len(ys) and free[a, b] and not seen[a, b]:
                seen[a, b] = True
                stack.append((a, b))
    return False


def make_scene(kind, seed):
    rng = np.random.default_rng([KINDS.index(kind), seed])
    counts = {"pillars": (18, 0, 0, 0), "low": (0, 18, 0, 0), "people": (0, 0, 0, 5), "mixed": (7, 7, 4, 4)}[kind]
    while True:
        statics = []
        for what, n in zip(("pillar", "low", "pole"), counts):
            tries = 0
            while n and tries < 2000:
                tries += 1
                x, y = rng.uniform(1.8, 10.8), rng.uniform(-3.5, 3.5)
                yaw = rng.uniform(0, np.pi)
                if what == "pole":
                    o = Static(what, x, y, (0.02,), rng.uniform(1.0, 1.8), 0.0, "cylinder")
                else:
                    h = rng.uniform(0.4, 1.8) if what == "pillar" else rng.uniform(0.12, 0.28)
                    if rng.random() < 0.3:
                        o = Static(what, x, y, (rng.uniform(0.15, 0.35),), h, 0.0, "cylinder")
                    else:
                        o = Static(what, x, y, tuple(rng.uniform(0.15, 0.4, 2)), h, yaw)
                if all(np.hypot(x - s.x, y - s.y) > o.radius + s.radius + 0.75 for s in statics):
                    statics.append(o)
                    n -= 1
        if _path_exists(statics):
            break
    people = []
    while len(people) < counts[3]:
        c = np.array([rng.uniform(1.5, 11.0), rng.uniform(-3, 3)])
        ang, length = rng.uniform(0, 2 * np.pi), rng.uniform(4, 8)
        d = np.array([np.cos(ang), np.sin(ang)]) * length / 2
        p = Person(c - d, c + d, rng.uniform(0.4, 1.2), rng.uniform(0, 30))
        near = [np.linalg.norm(p.state(t)[0]) for t in np.arange(0, 3, 0.25)]
        if min(near) < 2.0:
            continue
        u = (p.b - p.a) / length
        clear = True
        for s in statics:  # they walk around nothing, so their paths avoid the static obstacles
            q = np.array([s.x, s.y]) - p.a
            k = np.clip(q @ u, 0, length)
            clear &= np.linalg.norm(q - k * u) > s.radius + p.radius + 0.1
        if clear or rng.random() < 0.02:
            people.append(p)
    return Scene(kind, seed, statics, people)


def scene_spec(scene: Scene) -> mujoco.MjSpec:
    """MjSpec with the robot, the floor and the obstacles. Obstacles are in geom group 0."""
    spec = robot_spec()
    w = spec.worldbody
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.map.znear, spec.visual.map.zfar = 0.005, 40.0
    spec.stat.extent, spec.stat.center = 2.0, [0, 0, 0.3]
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.62, 0.64, 0.66], rgb2=[0.54, 0.56, 0.58], width=256, height=256)
    mat = spec.add_material(name="grid", texrepeat=[60, 60])
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[30, 30, 0.1], material="grid", friction=[0.8, 0.02, 0.01])
    w.add_light(pos=[5, -3, 8], dir=[0, 0.3, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.6, 0.6, 0.6], castshadow=False)
    color = {"pillar": [0.35, 0.45, 0.6, 1], "low": [0.8, 0.5, 0.2, 1], "pole": [0.2, 0.2, 0.2, 1], "wall": [0.8, 0.8, 0.78, 1],
             "furniture": [0.62, 0.5, 0.38, 1]}
    for i, s in enumerate(scene.statics):
        q = [np.cos(s.yaw / 2), 0, 0, np.sin(s.yaw / 2)]
        if s.shape == "box":
            w.add_geom(name=f"static{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[*s.size, s.height / 2], pos=[s.x, s.y, s.height / 2],
                       quat=q, rgba=color[s.kind])
        else:
            w.add_geom(name=f"static{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[s.size[0], s.height / 2, 0],
                       pos=[s.x, s.y, s.height / 2], rgba=color[s.kind])
    for i, p in enumerate(scene.people):
        b = w.add_body(name=f"person{i}", mocap=True, pos=[*p.state(0)[0], p.height / 2])
        b.add_geom(name=f"person{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[p.radius, p.height / 2, 0], rgba=[0.75, 0.25, 0.3, 1])
    return spec
