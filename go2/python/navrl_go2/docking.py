"""Docking with markers: finds the dock, stands in front of it, walks onto it, lies down, checks that it is charging.

The robot docks nose first. Everything happens in the odometry frame: each sighting of the markers corrects an estimate
of where the dock is (DockFilter), and the robot walks to that estimate. So it can go on for a moment when it does not
see the markers, and the walk is smooth even with few images per second.

Docking does not move the robot itself. step() returns an Action, and whoever runs it (the simulation or the ROS 2 node)
sends its velocity through the shield of the navigator, tells it keep_out, and calls yielded() while the navigator steps
aside for somebody.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .marker import Camera, Marker, MarkerDetector, quat_mat, wrap, yaw_of


@dataclass
class Action:
    mode: str = "stay"  # stay | goto | drive | lie | stand
    goal: tuple | None = None  # goto: x, y in the odometry frame
    vel: tuple = (0.0, 0.0, 0.0)  # drive: forward, left [m/s], turn [rad/s]
    margin: float = 0.0  # drive: added to the margin of the shield [m]
    # stay, drive: what to do about somebody who would walk into the robot even if it stood still.
    aside: str = "yield"  # yield: step aside, but not into Docking.keep_out | along: only forwards or backwards | never


@dataclass
class DockConfig:
    dictionary: str = "APRILTAG_36h11"
    markers: list = field(default_factory=lambda: [Marker(0, 0.16)])
    # x, y [m] and heading [rad] of the body in the frame of the dock when it lies there and charges, and how the body
    # moves while it lies down. teach() measures both.
    docked: tuple = (-0.75, 0.0, 0.0)
    lie_shift: tuple = (0.0, 0.0, 0.0)
    staging: float = 0.8  # the robot first stands this far in front of the docked position [m]
    speed: float = 0.25  # of the approach [m/s]
    speed_align: float = 0.4
    edge: float = 1.15  # so near to the docked position, it would stumble over the edge if it stepped aside for people [m]
    near: float = 0.3  # within this distance the approach goes on without seeing the markers [m]
    tol: tuple = (0.022, 0.02, 0.05)  # allowed error of the position before lying down [m, m, rad]
    margin: float = 0.0  # added to the margin of the shield within `staging` of the docked position [m]
    attempts: int = 3
    make_room: int = 8  # how often it walks away and tries again when something is in the way in front of the dock
    give_up: float = 300.0  # for all of this together: it starts over each time it has to step aside for somebody [s]
    lie_time: float = 3.0  # to lie down [s]
    stand_time: float = 2.5  # to get up [s]
    own_steps: bool = False  # for an odometry that is wrong along the wall with the dock, see Steps
    look_ahead: float = 8.0  # so far from the dock, the robot looks for the markers while it still walks there, see look() [m]
    charge_wait: float = 8.0  # charging must start within this time [s]


class Poses:
    """The last second of odometry. Images arrive late, so their pose is looked up."""

    def __init__(self, keep=1.5):
        self.keep, self.q = keep, deque()

    def add(self, t, p, quat):
        if self.q and t <= self.q[-1][0]:
            if t > self.q[-1][0] - 1.0:
                return
            self.q.clear()  # the clock was set back
        self.q.append((t, np.array(p, float), np.array(quat, float)))
        while self.q[0][0] < t - self.keep:
            self.q.popleft()

    def at(self, t):
        """(position, orientation) or None if t is not covered."""
        if not self.q or t < self.q[0][0] - 0.02 or t > self.q[-1][0] + 0.3:
            return None
        prev = self.q[0]
        for x in self.q:
            if x[0] >= t:
                a = 0.0 if x[0] == prev[0] else np.clip((t - prev[0]) / (x[0] - prev[0]), 0, 1)
                q1 = x[2] if x[2] @ prev[2] >= 0 else -x[2]
                q = (1 - a) * prev[2] + a * q1
                return (1 - a) * prev[1] + a * x[1], quat_mat(q / np.linalg.norm(q))
            prev = x
        return prev[1], quat_mat(prev[2])

    def velocity(self, span=0.5):
        """Mean velocity over the last `span` seconds in the body frame: forward, left, turn."""
        if len(self.q) < 2:
            return np.zeros(3)
        t1, p1, q1 = self.q[-1]
        old = next(x for x in self.q if x[0] >= t1 - span)
        dt = t1 - old[0]
        if dt < 0.1:
            return np.zeros(3)
        y0, y1 = yaw_of(quat_mat(old[2])), yaw_of(quat_mat(q1))
        v = (p1 - old[1]) / dt
        m = y0 + 0.5 * wrap(y1 - y0)
        return np.array([np.cos(m) * v[0] + np.sin(m) * v[1], -np.sin(m) * v[0] + np.cos(m) * v[1], wrap(y1 - y0) / dt])

    def _last(self, span):
        q = [x for x in self.q if x[0] >= self.q[-1][0] - span] if self.q else []
        return np.array([x[1][:2] for x in q]), [quat_mat(x[2]) for x in q]

    def still(self, span=0.5):
        """Whether the body stood still over the last `span` seconds.

        Its angles tell: it rocks while the robot steps on the spot. The position is less certain, by 2 cm with a lidar
        odometry of 10 Hz, because it is extrapolated from the last two poses. So only its means are compared."""
        p, r = self._last(span)
        if len(p) < 4:
            return False
        turn = np.array([[d[2, 1], d[0, 2], d[1, 0]] for d in (r[0].T @ x for x in r)])  # small angles
        k = len(p) // 2
        return bool((np.ptp(turn, 0) < np.deg2rad(1.5)).all() and np.linalg.norm(p[k:].mean(0) - p[:k].mean(0)) < 0.015)

    def rest(self, span=0.5):
        """Mean position and heading of the last `span` seconds, for a robot that stands or lies still."""
        p, r = self._last(span)
        yaw = np.array([yaw_of(x) for x in r])
        return p.mean(0), wrap(yaw[0] + wrap(yaw - yaw[0]).mean())


def place(dock, pose):
    """A pose (x, y, heading) given in the frame of the dock, in the frame in which the dock is given."""
    c, s = np.cos(dock[2]), np.sin(dock[2])
    return np.array([dock[0] + c * pose[0] - s * pose[1], dock[1] + s * pose[0] + c * pose[1], wrap(dock[2] + pose[2])])


class Steps:
    """The odometry, but along the wall with the dock, the robot counts on having walked as it was told.

    The lidar in the head of the Go2 sees little more than the floor and one bare wall when the robot looks at its dock. How far
    it moves along this wall cannot be seen there. Point-LIO notices it up to 0.4 s late, with errors of 10 cm and more. With
    these errors, the robot swings from side to side in front of the dock and never gets there.
    """

    def __init__(self, on):
        self.on, self.raw, self.want, self.t_want = on, Poses(), np.zeros(2), -1e18
        self.reset()

    def reset(self):
        self.shift, self.v = np.zeros(2), np.zeros(2)  # what was added to the odometry so far; how the robot walks

    def tell(self, t, v):
        """v: the velocity that the robot is told to have, forwards and to the left. None: somebody else moves it."""
        self.want, self.t_want = np.zeros(2) if v is None else np.array(v, float), -1e18 if v is None else t

    def add(self, t, p, quat, dock):
        """Returns the position to count on. dock: x, y, heading of the dock, or None."""
        p, old = np.array(p, float), self.raw.q[-1] if self.raw.q else None
        self.raw.add(t, p, quat)
        if self.on and old is not None and 0.0 < t - old[0] < 0.5:
            dt = t - old[0]
            self.v += min(1.0, dt / 0.3) * (self.want - self.v)  # a robot needs a moment
            if dock is not None and t - self.t_want < 0.5:
                yaw, wall = yaw_of(quat_mat(quat)), np.array([-np.sin(dock[2]), np.cos(dock[2])])
                walked = np.array([np.cos(yaw) * self.v[0] - np.sin(yaw) * self.v[1], np.sin(yaw) * self.v[0] + np.cos(yaw) * self.v[1]]) * dt
                self.shift += wall @ (walked - (p - old[1])[:2]) * wall
        p[:2] += self.shift
        return p


class DockFilter:
    """Position and direction of the dock in the odometry frame, from many sightings (Kalman filter).

    moves: if the odometry is wrong along the wall (see Steps), the dock moves in this frame. The sightings are farther apart
    then than their errors explain. This tells how fast the estimate must follow them.
    """

    drift = np.array([0.01, 0.01, np.deg2rad(0.3)])  # of the odometry relative to the dock [per square root of a second]
    jitter = np.array([0.005, 0.005, np.deg2rad(0.3)])
    tilt = np.deg2rad(1.0)  # error of the direction of the camera: far sightings count less

    def __init__(self, moves=False):
        self.moves = moves
        self.reset()

    def reset(self):
        self.x, self.P, self.t, self.n, self.rejected = None, None, -1e18, 0, 0
        self.slip, self.path = 0.0, deque()  # how much the dock moves [m^2/s]; the last estimates

    def velocity(self, t, span=0.5):
        """How fast the dock moves in the odometry frame: x, y [m/s]."""
        old = [x for x in self.path if x[0] >= self.t - span]
        if not self.moves or self.n < 5 or t - self.t > 0.5 or len(old) < 3 or self.t - old[0][0] < 0.5 * span:
            return np.zeros(2)
        return (self.x[:2] - old[0][1]) / (self.t - old[0][0])

    def add(self, t, s, p, yaw):
        """s: Sighting; p, yaw: the body in the odometry frame at the time of the image."""
        c, sn = np.cos(yaw), np.sin(yaw)
        r = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.0]])
        z = np.array([p[0], p[1], yaw]) + r @ [s.x, s.y, s.yaw]
        side = np.array([-s.y, s.x, 0.0]) * self.tilt
        cov = r @ (s.cov + np.outer(side, side) + np.diag([0, 0, self.tilt**2])) @ r.T + np.diag(self.jitter**2)
        if self.x is not None:
            dt, q = max(0.0, t - self.t), self.drift**2
            e = z - self.x
            e[2] = wrap(e[2])
            if self.moves and dt > 0.0:
                more = (e[:2] @ e[:2] - np.trace((self.P + cov)[:2, :2])) / max(dt, 0.1)
                self.slip += 0.2 * (np.clip(more, 0.0, 0.1) - self.slip)
            P = self.P + np.diag([*np.maximum(q[:2], self.slip), q[2]] if self.moves else q) * dt
            S = P + cov
            if e @ np.linalg.solve(S, e) > 16.0:
                self.rejected += 1
                if self.rejected < 5:
                    return False
                self.x = None
            else:
                K = P @ np.linalg.inv(S)
                self.x = self.x + K @ e
                self.P = (np.eye(3) - K) @ P
                self.n += 1
        if self.x is None:
            self.x, self.P, self.n = z, cov, 1
            self.path.clear()
        self.x[2] = wrap(self.x[2])
        self.t, self.rejected = t, 0
        self.path.append((t, self.x[:2].copy()))
        while self.path[0][0] < t - 1.0:
            self.path.popleft()
        return True

    @property
    def ready(self):
        return self.n >= 5 and self.P[2, 2] < np.deg2rad(3.0) ** 2

    def place(self, pose, t=None):
        """A pose (x, y, heading) given in the frame of the dock, in the odometry frame, at time t."""
        return place(self.x if t is None else self.x + [*self.velocity(t) * (t - self.t), 0.0], pose)


class Servo:
    """Legged robots walk slower than asked at low speed. The missing velocity is added up and asked for as well."""

    def __init__(self, gain=1.8, limit=(0.2, 0.15, 0.3)):
        self.gain, self.limit, self.i, self.t = gain, np.array(limit), np.zeros(3), None

    def __call__(self, t, want, now):
        dt = 0.0 if self.t is None else np.clip(t - self.t, 0.0, 0.2)
        self.t = t
        self.i = np.clip(self.i + self.gain * dt * (want - now), -self.limit, self.limit)
        self.i[np.abs(want) < 1e-3] *= 0.9
        return want + self.i

    def reset(self):
        self.i[:] = 0.0
        self.t = None


def clip_norm(v, top):
    n = np.linalg.norm(v)
    return v * top / n if n > top else v


class Docking:
    """start() or undock(), then step() at 10 to 50 Hz until `done`. `state` says what the robot is doing."""

    SEARCH = np.deg2rad([0, 40, -40, 80, -80, 120, -120, 160, 200])
    IN_THE_WAY = "something is in the way in front of the dock"
    AIM = 0.01  # the approach ends when the robot is near enough, so always a little before the goal: aim behind it [m]

    def __init__(self, cfg: DockConfig, camera: Camera):
        self.cfg, self.camera = cfg, camera
        self.detector = MarkerDetector(cfg.dictionary)
        self.poses, self.dock, self.servo = Poses(), DockFilter(cfg.own_steps), Servo()
        self.steps = Steps(cfg.own_steps)
        self.reason, self.attempt = "", 0
        self.docked = False
        self.last_sighting = None
        self.lie_shift = np.array(cfg.lie_shift, float)
        self._lies = int(self.lie_shift.any())  # how often it was measured
        self.stop_shift = np.zeros(3)  # how the body moves while it stops stepping; learned at each stop
        self.taught = None  # the result of teach()
        self.guess = None  # x, y, heading of the dock in the odometry frame, from before it saw the markers
        self._corrections, self._t_start, self._pushed, self._t_pushed = 0, 0.0, False, -1e9
        self._go("idle", 0.0)

    # ---- data

    def add_odometry(self, t, p, quat):
        self.poses.add(t, self.steps.add(t, p, quat, self.dock.x), quat)

    def add_image(self, t, gray):
        """gray: 8 bit image. Returns the Sighting, or None."""
        pose = self.poses.at(t)
        if pose is None:
            return None
        s = self.detector.locate(gray, self.cfg.markers, self.camera, pose[1])
        if s is not None and self.dock.add(t, s, pose[0], yaw_of(pose[1])):
            self.last_sighting = (t, s)
        return s

    @property
    def keep_out(self):
        """x, y, radius in the odometry frame: where the robot must not step to get out of somebody's way, because it would
        stumble over the edge of the dock. Radius 0: it does not know where the dock is."""
        dock = self.guess if self.dock.x is None else self.dock.x
        return (0.0, 0.0, 0.0) if dock is None else (*map(float, place(dock, self.cfg.docked)[:2] - self.steps.shift), float(self.cfg.edge))

    @property
    def wants_images(self):
        return self.state not in ("idle", "docked", "failed", "lie down", "check", "taught")

    # ---- what the caller starts

    def look(self, t):
        """On the way to the dock, look for the markers already. Nobody calls step() until start(), but seen() tells what was found.

        If the odometry has slipped by a few metres, the robot would never get to the place where it expects the dock: it may
        be behind the wall."""
        self._own_frame()
        self.dock.reset()
        self._go("look", t)

    def seen(self, t):
        """After look(): x, y, heading of the dock in the odometry frame, or None if it is not in view. From more than 4 m away, its
        direction is too uncertain."""
        if self.state != "look" or not self.dock.ready or t - self.dock.t > 0.5:
            return None
        s = self.last_sighting[1]
        return self.dock.x.copy() if np.hypot(s.x, s.y) < 4.0 else None

    def start(self, t, guess=None):
        """guess: x, y, heading of the dock in the odometry frame, used to look for the markers in the right direction."""
        self._own_frame()
        self.guess = None if guess is None else np.array(guess, float)
        if self.guess is None and self.dock.x is not None:
            self.guess = self.dock.x.copy()
        self.dock.reset()
        self.attempt, self.docked, self.reason, self._blocked = 1, False, "", 0
        self._t_start, self._t_pushed = t, -1e9
        self._go("search", t)

    def yielded(self):
        """To be called at every step in which the navigator steps aside for somebody. That is no failed attempt."""
        self._pushed = True

    def undock(self, t):
        self._own_frame()
        self.dock.reset()
        self._go("get up", t)

    def teach(self, t):
        """Measures DockConfig.docked and lie_shift. The robot must lie on the dock, by hand put where it charges.

        It gets up, looks at the markers for 3 s and lies down again. The result is in `taught`. It contains all constant
        errors: the mount of the camera, its intrinsics, the places of the markers. So they do not matter any more.
        """
        self._own_frame()
        self.dock.reset()
        self.taught = None
        self._go("teach up", t)

    @property
    def done(self):
        return self.state in ("idle", "docked", "failed", "taught")

    def staging_point(self, dock, extra=0.4):
        """Where to walk with the navigator before docking, for a dock at (x, y, heading) in the odometry frame."""
        d = self.cfg.docked[0] - self.cfg.staging - extra
        return dock[0] + d * np.cos(dock[2]), dock[1] + d * np.sin(dock[2])

    # ---- the states

    def _go(self, state, t):
        self.state, self._t0, self._t_sub, self._k = state, t, t, 0
        self._ok_since = self._heading = self._from = self._mean = self._left = self._goal = None
        self.servo.reset()
        if self.done:
            self._own_frame()

    def _own_frame(self):
        """From now on, everything is in the frame of the odometry again, without the steps that were added."""
        for x in (self.dock.x, self.guess):
            if x is not None:
                x[:2] -= self.steps.shift
        self.dock.path.clear()
        self.poses.q = deque(self.steps.raw.q)
        self.steps.reset()

    def _fail(self, t, reason):
        self.reason = reason
        self._go("failed", t)
        return Action()

    def _again(self, t, reason):
        """This attempt did not work: walk back and try again."""
        self.reason = reason
        if self.attempt >= self.cfg.attempts:
            return self._fail(t, reason)
        self.attempt += 1
        self._go("walk back", t)
        return Action()

    def _drive(self, t, v, margin=0.0):
        """v: wanted velocity of the body relative to the dock."""
        v, now = np.asarray(v, float), self.poses.velocity()
        yaw, slip = yaw_of(self.poses.at(t)[1]), self.dock.velocity(t)
        now[:2] -= np.cos(yaw) * slip[0] + np.sin(yaw) * slip[1], -np.sin(yaw) * slip[0] + np.cos(yaw) * slip[1]
        self.steps.tell(t, v[:2])
        return Action("drive", vel=tuple(self.servo(t, v, now)), margin=margin)

    def _aside(self, p, yaw):
        """How the robot may get out of the way of somebody. In line with the dock, it may also walk onto it."""
        if self.state in ("settle", "lie down", "check"):
            return "never"  # it stands still to lie down
        if self.dock.x is not None:
            e = self._error(p, yaw)
        elif self.state == "leave":
            e = -self._moved(p, yaw)
        else:
            return "yield"
        near = np.linalg.norm(e[:2]) < self.cfg.edge
        return "along" if near and abs(e[1]) < 0.1 and abs(e[2]) < np.deg2rad(10) else "yield"

    def step(self, t, charging=None) -> Action:
        """charging: True, False, or None if the robot cannot tell."""
        pose = self.poses.at(t)
        if pose is None or self.done:
            return Action()
        self.steps.tell(t, (0.0, 0.0))
        if self._pushed:
            self._pushed, self._t_pushed, self._left = False, t, None
            self.servo.reset()  # the robot did not do what was asked
        if self.state in ("search", "align", "approach") and t - self._t_start > self.cfg.give_up:
            return self._fail(t, self.reason or "it took too long")
        p, yaw, self._t = pose[0][:2], yaw_of(pose[1]), t
        a = getattr(self, "_" + self.state.replace(" ", "_"))(t, p, yaw, charging)
        if t - self._t_pushed < 1.0 or a.mode == "goto":
            self.steps.tell(t, None)
        if a.mode == "goto":
            a.goal = tuple(map(float, np.array(a.goal) - self.steps.shift))
        a.aside = self._aside(p, yaw)
        return a

    def _error(self, p, yaw, back=0.0, stop=False):
        """Way to the place where it lies down (or a point `back` metres in front of it) in the body frame, and the turn.

        stop: to the place where it has to stop stepping in order to stand there."""
        x, y, a = self.cfg.docked
        sx, sy, sa = self.lie_shift + (self.stop_shift if stop else 0.0)
        c, s = np.cos(a - sa), np.sin(a - sa)
        goal = self.dock.place((x - c * sx + s * sy - back, y - s * sx - c * sy, a - sa), self._t)
        c, s = np.cos(yaw), np.sin(yaw)
        e = goal[:2] - p
        return np.array([c * e[0] + s * e[1], -s * e[0] + c * e[1], wrap(goal[2] - yaw)])

    def _search(self, t, p, yaw, _):
        if self.dock.n and t - self.dock.t < 0.7:  # it is in view: stand still until its place is certain
            if self.dock.ready:
                self._go("align", t)
            elif t - self._t0 > 40.0:
                return self._fail(t, "the markers are seen too badly")
            return Action()
        if self._heading is None:
            if self.guess is None:
                self._base = yaw
            else:
                e = self.guess[:2] - p
                self._base = np.arctan2(e[1], e[0]) if np.linalg.norm(e) > 0.3 else self.guess[2]
            self._heading = self._base
        err = wrap(self._heading - yaw)
        if abs(err) > np.deg2rad(6):
            if self._in_the_way(t, abs(err)):
                return self._go_away(t)
            self._t_sub = t
            return self._drive(t, (0, 0, np.clip(1.5 * err, -0.6, 0.6)))
        if t - self._t_sub > 0.7:  # nothing here: look in the next direction
            self._k += 1
            if self._k >= len(self.SEARCH):
                return self._fail(t, "no marker found")
            self._heading, self._left = self._base + self.SEARCH[self._k], None
        self.servo.reset()
        return Action()

    def _align(self, t, p, yaw, _):
        c = self.cfg
        if t - self.dock.t > 2.5:
            self.guess = self.dock.x.copy()
            self._go("search", t)
            return Action()
        e = self._error(p, yaw, c.staging)
        if self._in_the_way(t, np.linalg.norm(e[:2])):
            return self._go_away(t, "could not line up with the dock" if np.linalg.norm(e[:2]) < 0.15 else self.IN_THE_WAY)
        look = wrap(np.arctan2(*(self.dock.x[:2] - p)[::-1]) - yaw)  # keep the markers in view
        turn = look if np.linalg.norm(e[:2]) > 0.25 else e[2]
        # It is there, or nearer to the dock and in line with it, because it had to step aside: no need to go back.
        if -c.staging < e[0] < 0.06 and np.hypot(max(0.0, e[0]), e[1]) < 0.06 and abs(e[2]) < np.deg2rad(4):
            self._ok_since = self._ok_since or t
            if t - self._ok_since > 0.3:
                self._go("approach", t)
                return Action()
        else:
            self._ok_since = None
        v = clip_norm(1.2 * e[:2], c.speed_align)
        return self._drive(t, (v[0], v[1], np.clip(1.5 * turn, -0.6, 0.6)))

    def _approach(self, t, p, yaw, _):
        c = self.cfg
        e = self._error(p, yaw, stop=True)
        e[0] += self.AIM
        k = 1.0 - np.exp(-(t - self._t_sub) / 0.25)  # the body sways while it steps
        self._mean = e if self._mean is None else self._mean + k * (e - self._mean)
        self._t_sub = t
        age = t - self.dock.t
        if t - self._t_pushed < 1.0:  # it had to step aside
            self._t0 = t
            if abs(e[1]) > 0.13 or abs(e[2]) > np.deg2rad(12):
                self._go("align", t)
                return Action()
        if age > 1.0 and e[0] > c.near:
            if age > 4.0:
                return self._again(t, "lost sight of the markers")
            self.servo.reset()
            return Action()
        if t - self._t0 > 45.0:
            return self._again(t, "the approach took too long")
        if e[0] < 0.25 and (abs(e[1]) > 0.13 or abs(e[2]) > np.deg2rad(12)):  # smaller errors are corrected on the spot
            return self._again(t, "too far to the side")
        if (np.abs(self._mean) < 0.4 * np.array(c.tol)).all():
            self._go("settle", t)
            self._from = p.copy(), yaw
            return Action()
        # Far to the side: get onto the axis first.
        ahead = c.speed * np.clip(1.0 - (abs(e[1]) - 0.02 - 0.05 * max(0.0, e[0])) / 0.05, 0.0, 1.0)
        vx = np.clip(0.8 * e[0], -0.1, ahead)
        vy = np.clip(1.0 * e[1], -0.15, 0.15)
        return self._drive(t, (vx, vy, np.clip(1.5 * e[2], -0.4, 0.4)), c.margin)

    def _settle(self, t, p, yaw, _):
        # It must not lie down before all feet stand: it would slip to the side.
        if t - self._t0 < 1.0 or not self.poses.still():
            self._ok_since = None
        elif self._ok_since is None:
            self._ok_since = t
        if t - self._t0 < 5.0 and (self._ok_since is None or t - self._ok_since < 0.4):
            return Action()
        p, yaw = self.poses.rest()
        self.stop_shift += 0.5 * (np.clip(self._moved(p, yaw), -0.06, 0.06) - self.stop_shift)
        if (np.abs(self._error(p, yaw)) < np.array(self.cfg.tol)).all():
            self._go("lie down", t)
            self._from = p.copy(), yaw
            return Action("lie")
        self._corrections += 1
        if self._corrections > 5:
            self._corrections = 0
            return self._again(t, "could not reach the position")
        self._go("approach", t)
        return Action()

    def _lie_down(self, t, p, yaw, charging):
        self._corrections = 0
        if t - self._t0 > self.cfg.lie_time:
            self._learn_shift(*self.poses.rest())
            self._go("check", t)
        return Action("lie")

    def _moved(self, p, yaw):
        """Since _from was set, in the frame of the body at that time."""
        p0, y0 = self._from
        c, s = np.cos(y0), np.sin(y0)
        d = p - p0
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], wrap(yaw - y0)])

    def _learn_shift(self, p, yaw):
        m = self._moved(p, yaw)
        if abs(m[0]) < 0.12 and abs(m[1]) < 0.03 and abs(m[2]) < 0.06:  # to the side: a foot has slipped, nothing to learn
            self._lies += 1
            self.lie_shift = self.lie_shift + max(0.3, 1 / self._lies) * (m - self.lie_shift)

    def _check(self, t, p, yaw, charging):
        if charging is None or charging:
            self.docked = True
            self.reason = "" if charging else "the robot cannot tell whether it is charging"
            self._go("docked", t)
        elif t - self._t0 > self.cfg.charge_wait:
            self.reason = "not charging"
            if self.attempt >= self.cfg.attempts:
                return self._fail(t, self.reason)
            self.attempt += 1
            self._go("get up again", t)
        return Action("lie")

    def _get_up_again(self, t, p, yaw, _):
        if t - self._t0 > self.cfg.stand_time:
            self._go("walk back", t)
        return Action("stand")

    def _walk_back(self, t, p, yaw, _):
        action = self._backwards(t, p, yaw, self.cfg.staging)
        if action is None:
            self.guess = None if self.dock.x is None else self.dock.x.copy()
            self._go("align" if self.dock.ready and t - self.dock.t < 2.5 else "search", t)
        return action or Action()

    def _in_the_way(self, t, left):
        """Whether the rest of the way, or of the turn, has not become smaller for 8 s. Then somebody is in the way, and may
        be waiting for the robot to go."""
        if self._left is None or left < self._left - 0.05:
            self._left, self._t_left = left, t
        return t - self._t_left > 8.0

    def _go_away(self, t, reason=IN_THE_WAY):
        self.reason = reason
        self._blocked += 1
        if self._blocked > self.cfg.make_room:
            return self._fail(t, self.reason)
        self._go("make room", t)
        return Action()

    def _make_room(self, t, p, yaw, _):
        """Away from the dock, each time farther, up to 2 m, then nearer again: something may stand there, too. The navigator
        finds the way around people, also where the robot can neither turn nor walk back."""
        dock = self.guess if self.dock.x is None else self.dock.x
        if self._goal is None:
            self._goal = (p[0] - np.cos(yaw), p[1] - np.sin(yaw)) if dock is None else self.staging_point(dock, 0.8 + 0.4 * ((self._blocked - 1) % 4))
        if np.hypot(self._goal[0] - p[0], self._goal[1] - p[1]) < 0.4 or t - self._t0 > 15.0:
            self.guess = None if dock is None else np.array(dock, float)
            self._go("search", t)
            return Action()
        return Action("goto", goal=tuple(map(float, self._goal)))

    def _get_up(self, t, p, yaw, _):
        if t - self._t0 > self.cfg.stand_time:
            self._go("leave", t)
            self._from = p.copy(), yaw
            x, y, a = self.cfg.docked
            self.guess = place((*p, yaw - a), (-x, -y, 0.0))  # it has been lying in the docked position
        return Action("stand")

    def _leave(self, t, p, yaw, _):
        action = self._backwards(t, p, yaw, self.cfg.staging + 0.4)
        if action is None:
            self.docked = False
            self._go("idle", t)
        return action or Action()

    def _backwards(self, t, p, yaw, distance):
        """Walks straight back, away from the dock. None when it is `distance` in front of the docked position."""
        if self._from is None:
            self._from = p.copy(), yaw
        p0, y0 = self._from
        if self.dock.n and t - self.dock.t < 1.0:  # it sees the dock
            gone, side, turn = self._error(p, yaw)
        else:
            gone, side, turn = (p0 - p) @ [np.cos(y0), np.sin(y0)], (p0 - p) @ [-np.sin(y0), np.cos(y0)], wrap(y0 - yaw)
        if gone > distance - 0.03 or t - self._t0 > 25.0:
            return None
        v = -np.clip(distance - gone, 0.1, 0.3)
        return self._drive(t, (v, np.clip(side, -0.1, 0.1), np.clip(1.5 * turn, -0.4, 0.4)))

    def _teach_up(self, t, p, yaw, _):
        if self._from is None:
            self._from = self.poses.rest()
        if t - self._t0 > self.cfg.stand_time + 1.0:
            up = self._moved(*self.poses.rest())
            self._go("teach look", t)
            self._up, self._seen = up, []
        return Action("stand")

    def _teach_look(self, t, p, yaw, _):
        if self.dock.ready and t - self.dock.t < 0.5:  # the body in the frame of the dock
            x = self.dock.x
            c, s = np.cos(x[2]), np.sin(x[2])
            d = p - x[:2]
            self._seen.append((c * d[0] + s * d[1], -s * d[0] + c * d[1], wrap(yaw - x[2])))
        if t - self._t0 < 3.0:
            return Action()
        if len(self._seen) < 10:
            return self._fail(t, "the markers are not seen from the dock")
        x, y, a = np.median(self._seen, 0)
        if self.cfg.own_steps:
            self._up[1] = 0.0  # it got up straight, whatever the odometry says
        a -= self._up[2]  # back to where it lay
        c, s = np.cos(a), np.sin(a)
        docked = x - c * self._up[0] + s * self._up[1], y - s * self._up[0] - c * self._up[1], a
        self._go("teach down", t)
        self._from, self._docked = self.poses.rest(), docked
        return Action("lie")

    def _teach_down(self, t, p, yaw, _):
        if t - self._t0 > self.cfg.lie_time:
            self._lies = 0
            self._learn_shift(*self.poses.rest())
            self.taught = tuple(float(v) for v in self._docked), tuple(float(v) for v in self.lie_shift)
            self._go("taught", t)
        return Action("lie")
