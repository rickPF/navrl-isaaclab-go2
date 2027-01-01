"""Marker detection, docking and missions with a robot that does exactly what it is told, and images made with OpenCV."""

import re
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from navrl_go2.board import drawing  # noqa: E402
from navrl_go2.docking import Action, DockConfig, DockFilter, Docking, Poses  # noqa: E402
from navrl_go2.marker import Camera, Marker, MarkerDetector, Sighting, board_image, rot_z, wrap  # noqa: E402
from navrl_go2.mission import Mission, MissionError, load  # noqa: E402
from scene import HEIGHT, OPTICAL, quat, rpy  # noqa: E402

K = np.array([[617.0, 0, 423.5], [0, 617, 239.5], [0, 0, 1]])
POS, ROT = np.array([0.345, 0.0, 0.03]), rpy(0, np.deg2rad(10), 0) @ OPTICAL
BOARD = 0.44, 0.10, 0.50


def picture(markers, body_p, body_r, rng=None):
    """What the camera sees of a board whose foot is at the origin and that faces -x."""
    s = 1000
    img = board_image("APRILTAG_36h11", markers, *BOARD, s)
    w, lo, hi = BOARD
    # pixel of the board -> world: (0, w/2 - u/s, hi - v/s)
    to_world = np.array([[0, 0, 0], [-1 / s, 0, w / 2 - 0.5 / s], [0, -1 / s, hi - 0.5 / s]])
    r = (body_r @ ROT).T
    h = K @ (r @ to_world - np.outer(r @ (body_p + body_r @ POS), [0, 0, 1]))
    if (h @ [img.shape[1] / 2, img.shape[0] / 2, 1])[2] <= 0.1:
        return np.full((480, 848), 110, np.uint8)
    out = cv2.warpPerspective(img, h, (848, 480), flags=cv2.INTER_AREA, borderValue=110)
    if rng is not None:
        out = np.clip(cv2.GaussianBlur(out.astype(np.float32), (0, 0), 0.7) + rng.normal(0, 4, out.shape), 0, 255).astype(np.uint8)
    return out


@pytest.mark.parametrize("markers", [[Marker(0, 0.16)], [Marker(0, 0.12, 0.12), Marker(1, 0.12, -0.12)]], ids=["one", "two"])
def test_pose_of_the_dock(markers):
    rng = np.random.default_rng(0)
    det = MarkerDetector()
    for x, y, yaw in [(-0.75, 0.0, 0.0), (-1.2, 0.2, -0.15), (-1.8, -0.4, 0.2)]:
        r = rpy(0.02, -0.03, yaw)
        s = det.locate(picture(markers, np.array([x, y, HEIGHT]), r, rng), markers, Camera(K, POS, ROT), r)
        assert s is not None and len(s.ids) == len(markers)
        want = rot_z(-yaw) @ [-x, -y, 0]
        assert np.hypot(s.x - want[0], s.y - want[1]) < 0.02 and abs(s.z + HEIGHT) < 0.02
        assert abs(wrap(s.yaw + yaw)) < np.deg2rad(2.5 if len(markers) == 1 else 1.5)


def test_no_marker_no_sighting():
    img = np.random.default_rng(0).integers(0, 255, (480, 848), np.uint8)
    assert MarkerDetector().locate(img, [Marker(0, 0.16)], Camera(K, POS, ROT), np.eye(3)) is None
    other = picture([Marker(5, 0.16)], np.array([-1.0, 0, HEIGHT]), np.eye(3))
    assert MarkerDetector().locate(other, [Marker(0, 0.16)], Camera(K, POS, ROT), np.eye(3)) is None


def test_filter_ignores_single_errors_but_follows_a_new_place():
    f, cov = DockFilter(), np.diag([0.01, 0.01, 0.02]) ** 2
    for i in range(20):
        f.add(0.1 * i, Sighting(1.0, 0.1, -0.3, 0.05, cov, 0.1, (0,)), np.zeros(3), 0.0)
    assert f.ready
    assert not f.add(2.0, Sighting(2.0, 0.1, -0.3, 0.05, cov, 0.1, (0,)), np.zeros(3), 0.0)
    assert np.allclose(f.x, [1.0, 0.1, 0.05], atol=0.01)
    for i in range(10):
        f.add(2.1 + 0.1 * i, Sighting(2.0, 0.1, -0.3, 0.05, cov, 0.1, (0,)), np.zeros(3), 0.0)
    assert np.allclose(f.x, [2.0, 0.1, 0.05], atol=0.01)


@pytest.mark.parametrize("what", ["stands", "steps on the spot", "walks slowly"])
def test_standing_still_with_ten_poses_per_second(what):
    """As with FAST-LIO: each pose is off by a few mm, and the position between the poses is extrapolated from the last two."""
    rng, right, n = np.random.default_rng(1), 0, 0
    q, new, v = Poses(), np.zeros(2), np.zeros(2)
    for i in range(1000):
        t = 0.02 * i
        x = np.array([0.1 * t if what == "walks slowly" else 0.0, 0.0])
        roll = np.deg2rad(3.0) * np.sin(2 * np.pi * 2.5 * t) if what == "steps on the spot" else 0.0
        if i % 5 == 0:
            old, new, t_new, tilt = new, x + rng.normal(0, 0.004, 2), t, rng.normal(0, np.deg2rad(0.2), 3)
            v += 0.6 * ((new - old) / 0.1 - v)
        q.add(t, [*(new + (t - t_new) * v), HEIGHT], quat(rpy(roll + tilt[0], tilt[1], tilt[2])))
        if i > 50:
            n += 1
            right += q.still() == (what == "stands")
    assert right > 0.98 * n
    if what == "stands":
        assert np.abs(q.rest()[0]).max() < 0.01 and abs(q.rest()[1]) < np.deg2rad(0.5)


def test_learns_how_it_lies_down_but_not_from_a_slip():
    d = Docking(DockConfig(lie_shift=(-0.04, 0.0, 0.0)), Camera(K, POS, ROT))
    d._from = np.zeros(2), 0.0
    d._learn_shift(np.array([-0.03, -0.08]), 0.05)  # a foot slipped off the edge of the plate
    assert np.allclose(d.lie_shift, [-0.04, 0, 0])
    d._learn_shift(np.array([-0.05, 0.004]), 0.0)
    assert -0.05 < d.lie_shift[0] < -0.04


class IdealRobot:
    """Walks as it is told and lies down where it stands, except that it slides back by `slide` then."""

    def __init__(self, cfg, start, camera=None, slide=0.0, truth=(-0.75, 0, 0)):
        self.cfg, self.pose, self.t, self.lying, self.slide, self.truth = cfg, np.array(start, float), 0.0, False, slide, truth
        self.docking = Docking(cfg, camera or Camera(K, POS, ROT))
        self.v, self.rng = np.zeros(3), np.random.default_rng(0)

    @property
    def charging(self):
        e = self.pose - self.truth
        return self.lying and abs(e[0]) < 0.04 and abs(e[1]) < 0.03 and abs(wrap(e[2])) < np.deg2rad(6)

    def do(self, a: Action):
        if a.mode == "goto":  # looks where it walks, as the navigator does
            e = rot_z(self.pose[2])[:2, :2].T @ (np.array(a.goal) - self.pose[:2])
            v = e * min(1.0, 0.6 / max(1e-6, np.linalg.norm(e)))
            a = Action("drive", vel=(v[0], v[1], np.clip(2 * np.arctan2(e[1], e[0]), -1.0, 1.0)))
        if a.mode in ("lie", "stand") and self.lying != (a.mode == "lie"):
            self.lying = a.mode == "lie"
            self.pose[:2] += (-1 if self.lying else 1) * self.slide * np.array([np.cos(self.pose[2]), np.sin(self.pose[2])])
        want = np.array(a.vel) if a.mode == "drive" and not self.lying else np.zeros(3)
        self.v += 0.3 * (want - self.v)
        c, s = np.cos(self.pose[2]), np.sin(self.pose[2])
        self.pose += 0.05 * np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1], self.v[2]])

    def odometry(self):
        return self.pose[:2]

    def tick(self, a=None):
        """0.05 s"""
        d = self.docking
        p, r = np.array([*self.pose[:2], 0.12 if self.lying else HEIGHT]), rot_z(self.pose[2])
        d.add_odometry(self.t, np.array([*self.odometry(), p[2]]), quat(r))
        if d.wants_images and round(self.t / 0.05) % 2 == 0:
            d.add_image(self.t, picture(self.cfg.markers, p, r, self.rng))
        self.do(d.step(self.t, self.charging) if a is None else a)
        self.t += 0.05


def test_docks_from_the_side():
    r = IdealRobot(DockConfig(), (-2.4, 0.7, 0.8))
    r.tick(Action())
    r.docking.start(r.t)
    while not r.docking.done and r.t < 90:
        r.tick()
    assert r.docking.docked and r.docking.attempt == 1 and r.charging
    assert r.t < 60


class Slips(IdealRobot):
    """In front of a bare wall, the odometry notices only the part `seen` of the way along the wall. Or it is late, with errors
    of 0.2 m/s."""

    seen, off, wrong = 0.2, 0.0, 0.0

    def odometry(self):
        if self.seen != "late":
            return self.pose[:2] * [1.0, self.seen] + [0.0, 0.03 * np.sin(2.0 * self.t)]  # it is never quite still
        self.way = [self.pose[1]] * 8 if self.t == 0.0 else self.way[1:] + [self.pose[1]]
        self.wrong = 0.88 * self.wrong + self.rng.normal(0, 0.095)
        self.off += 0.05 * self.wrong
        return np.array([self.pose[0], self.way[0] + self.off])


@pytest.mark.parametrize("seen", [0.2, 0.0, 1.0, 1.6, "late"])
def test_docks_although_the_odometry_slips_along_the_wall(seen):
    r = Slips(DockConfig(own_steps=True), (-2.0, 0.6, 0.0))
    r.seen = seen
    r.tick(Action())
    r.docking.start(r.t)
    while not r.docking.done and r.t < 60:
        r.tick()
    assert r.docking.docked and r.docking.attempt == 1 and r.charging
    at = r.docking.dock.x[:2] - (r.odometry() - r.pose[:2])  # the mission gets the place of the dock in the frame of the odometry
    assert np.linalg.norm(at) < 0.05


def test_teaches_although_the_odometry_slips_along_the_wall():
    r = Slips(DockConfig(own_steps=True), (-0.75, 0, 0), slide=0.045)
    r.seen, r.lying = "late", True
    r.tick(Action("lie"))
    r.docking.teach(r.t)
    while not r.docking.done:
        r.tick()
    docked, shift = r.docking.taught
    assert np.allclose(docked[:2], (-0.75, 0), atol=0.01) and np.allclose(shift[:2], (-0.045, 0), atol=0.01)


class Blocked(IdealRobot):
    """Somebody stands so close to the robot that it can neither turn nor walk on. Only the navigator finds a way out. The
    person walks on when the robot has made room, or never."""

    waits, leaves = True, True

    def do(self, a: Action):
        self.waits = self.waits and not (self.leaves and self.pose[0] < -1.9)
        super().do(Action("drive") if self.waits and a.mode == "drive" else a)


@pytest.mark.parametrize("heading", [0.0, 1.5])
@pytest.mark.parametrize("leaves", [True, False])
def test_makes_room_for_somebody_in_front_of_the_dock(leaves, heading):
    r = Blocked(DockConfig(make_room=2), (-1.4, -0.25, heading))  # with the second heading, it has to look for the marker
    r.leaves = leaves
    r.tick(Action())
    r.docking.start(r.t, (0.0, 0.0, 0.0))
    while not r.docking.done and r.t < 100:
        r.tick()
    if leaves:
        assert r.docking.docked and r.docking.attempt == 1 and r.t < 45
    else:
        assert r.docking.state == "failed" and "in the way" in r.docking.reason


def test_tries_another_place_if_it_cannot_turn_at_the_first_one():
    """Something stands 2 m in front of the dock, too. The robot has made room up to there, and must not stay for ever."""
    class Caught(IdealRobot):
        def do(self, a: Action):
            super().do(Action("drive") if a.mode == "drive" and (self.pose[0] < -3.1 or self.docking._blocked < 4) else a)

    r = Caught(DockConfig(), (-1.4, -0.25, 1.5))
    r.tick(Action())
    r.docking.start(r.t, (0.0, 0.0, 0.0))
    while not r.docking.done and r.t < 150:
        r.tick()
    assert r.docking.docked and r.docking._blocked == 5


class Dodges(IdealRobot):
    """Somebody comes `times` times while the docking is in the state `when` and the robot has reached x. The navigator gets it
    out of the way with the velocity `dodge` for 1 s."""

    times, when, x, dodge, left = 1, "approach", -1.3, (-0.5, 0.0, 0.0), 0

    def do(self, a: Action):
        if self.times and not self.left and self.docking.state == self.when and self.pose[0] > self.x:
            self.times, self.left = self.times - 1, 20
        if self.left:
            self.left -= 1
            self.docking.yielded()
            a = Action("drive", vel=self.dodge)
        super().do(a)

    def dock(self, limit=120):
        self.tick(Action())
        self.docking.start(self.t)
        while not self.docking.done and self.t < limit:
            self.tick()


@pytest.mark.parametrize("dodge", [(-0.5, 0.0, 0.0), (-0.3, 0.5, 0.0)])
def test_stepping_aside_is_no_failed_attempt(dodge):
    r = Dodges(DockConfig(), (-1.8, 0.1, 0.1))
    r.dodge, r.times = dodge, 5
    r.dock()
    assert r.times == 0 and r.docking.docked and r.docking.attempt == 1 and r.charging


def test_lines_up_again_after_a_step_to_the_side():
    """Just before the end, being so far to the side is a failed attempt in any other case."""
    r = Dodges(DockConfig(), (-1.8, 0.1, 0.1))
    r.x, r.dodge = -0.95, (0.0, 0.4, 0.0)
    r.dock()
    assert r.times == 0 and r.docking.docked and r.docking.attempt == 1 and r.charging


def test_goes_on_if_it_had_to_step_towards_the_dock():
    """It is in line with the dock then. If it wanted to go back to the staging point, somebody who walks to and fro behind it
    could hold it up without end."""
    r = Dodges(DockConfig(), (-1.9, 0.0, 0.0))
    r.when, r.x, r.dodge = "align", -1.62, (0.6, 0.0, 0.0)
    xs, do = [], r.do
    r.do = lambda a: (xs.append(r.pose[0]) if not r.times and not r.left else None, do(a))
    r.dock()
    assert r.docking.docked and r.docking.attempt == 1 and xs[0] > -1.25 and min(xs) > xs[0] - 0.02


def test_gives_up_if_it_always_has_to_step_aside():
    r = Dodges(DockConfig(give_up=40.0), (-1.8, 0.1, 0.1))
    r.times = 1000
    r.dock()
    assert r.docking.state == "failed" and "too long" in r.docking.reason and r.t < 60


@pytest.mark.parametrize("guess", [(0.1, -0.1, 0.05), None])
def test_does_not_step_onto_the_edge_of_the_dock(guess):
    """Within 1.15 m of the docked position, it walks only forwards or backwards if it is in line with the dock, and not at all
    when it is about to lie down. Otherwise it keeps out. For that, it is enough to know roughly where the dock is."""
    r = IdealRobot(DockConfig(), (-2.4, 0.3, 1.8))
    seen, do = [], r.do
    r.do = lambda a: (seen.append((r.docking.state, a.aside, *r.docking.keep_out, *r.pose)), do(a))
    r.tick(Action())
    r.docking.start(r.t, guess)
    while not r.docking.done and r.t < 60:
        r.tick()
    assert r.docking.docked
    r.docking = Docking(DockConfig(), r.docking.camera)  # it has been switched off and on again, and it is dark now
    r.cfg = DockConfig(markers=[])
    r.tick(Action())
    assert r.docking.keep_out == (0.0, 0.0, 0.0)
    r.docking.undock(r.t)
    while not r.docking.done and r.t < 90:
        r.tick()
    for state, aside, u, v, radius, x, y, yaw in seen:
        side = abs(-np.sin(yaw) * (-0.75 - x) - np.cos(yaw) * y)  # so far beside the right place if it walks straight on
        if state in ("settle", "lie down", "check"):
            assert aside == "never"
        elif x < -1.95 or side > 0.12 or abs(yaw) > 0.2:
            assert aside == "yield"
        elif state in ("align", "approach", "leave") and x > -1.85 and side < 0.08 and abs(yaw) < 0.15:
            assert aside == "along"
        known = state not in ("search", "idle", "get up")
        if known or (state == "search" and guess):
            assert radius == 1.15 and np.hypot(u + 0.75, v) < (0.06 if known else 0.2), (state, u, v)
        elif state == "search":
            assert radius == 0.0 or np.hypot(u + 0.75, v) < 0.06  # it does not know the place before it has seen the markers
    assert {a for _, a, *_ in seen} == {"never", "along", "yield"} and {"search", "leave"} < {s for s, *_ in seen}


def test_teaching_removes_a_badly_mounted_camera():
    """The software thinks the camera is 1.5 cm and 2 degrees away from where it is, and the robot slides when it lies down."""
    wrong = Camera(K, POS + [-0.015, -0.015, 0.01], rpy(0, np.deg2rad(1.0), np.deg2rad(2.0)) @ ROT)
    teacher = IdealRobot(DockConfig(), (-0.75, 0, 0), wrong, slide=0.045)
    teacher.lying = True
    teacher.tick(Action("lie"))
    teacher.docking.teach(teacher.t)
    while not teacher.docking.done:
        teacher.tick()
    docked, shift = teacher.docking.taught
    assert abs(shift[0] + 0.045) < 0.01
    first = []
    for cfg in (DockConfig(), DockConfig(docked=docked, lie_shift=shift)):
        r = IdealRobot(cfg, (-2.2, -0.3, 0.1), wrong, slide=0.045)
        r.tick(Action())
        r.docking.start(r.t)
        while not r.docking.done and r.t < 200:
            r.tick()
        first.append(r.docking.docked and r.docking.attempt == 1)
    assert first == [False, True]


def test_gives_up_without_markers():
    r = IdealRobot(DockConfig(markers=[Marker(7, 0.16)]), (-2.0, 0, 0))
    r.docking.detector.find = lambda g: []
    r.tick(Action())
    r.docking.start(r.t)
    while not r.docking.done and r.t < 120:
        r.tick()
    assert r.docking.state == "failed" and "no marker" in r.docking.reason


# ---- missions

def test_mission_files():
    spec = load(str(Path(__file__).resolve().parents[1] / "config" / "mission_example.yaml"))
    assert spec["steps"][0] == ("undock", None) and spec["steps"][-1] == ("charge", 65)
    for text, word in [("steps: []\n", "no steps"), ("steps: [fly]\n", "unknown step"), ("steps: [{goto: 3}]\n", "goto needs"),
                       ("steps: [{wait: long}]\n", "needs a number"), ("frame: dock\nsteps: [{goto: [1, 2]}]\n", "must be undock"),
                       ("steps: [dock]\n", "dock.pose"), ("frame: moon\nsteps: [dock]\n", "frame must be")]:
        with pytest.raises(MissionError, match=word):
            load(text)


class FakeDocking:
    """Docks and leaves the dock at once. The dock is at (1, 2) and faces along y."""

    cfg = DockConfig()

    def __init__(self):
        self.state, self.reason, self.log = "idle", "", []
        self.dock = type("D", (), {"x": np.array([1.0, 2.0, np.pi / 2]), "n": 10})()

    def undock(self, t):
        self.log.append("undock")

    def start(self, t, guess=None):
        self.log.append("dock")
        self.state = "docked"

    def look(self, t):
        self.state = "look"

    def seen(self, t):
        return None

    def staging_point(self, dock):
        return dock[0] - 2 * np.cos(dock[2]), dock[1] - 2 * np.sin(dock[2])

    def step(self, t, charging=None):
        return Action()

    done = True


def run(text, battery=lambda t: 90.0):
    d, log, goals, t = FakeDocking(), [], [], 0.0
    m = Mission(load(text), d, log.append)
    p, yaw = np.zeros(2), 0.0
    while not m.done and t < 500:
        reached = bool(goals) and np.allclose(p, goals[-1])
        a = m.step(t, p, yaw, reached, battery(t), True)
        if a.mode == "goto":
            if not goals or not np.allclose(goals[-1], a.goal):
                goals.append(a.goal)
            p = np.array(a.goal)
        yaw = wrap(yaw + 0.05 * a.vel[2])
        t += 0.05
    return m, d, log, goals


def test_mission_in_the_frame_of_the_dock():
    m, d, log, goals = run("frame: dock\nrepeat: 2\nsteps: [undock, {goto: [3, 1, 90]}, {wait: 1}, dock, {charge: 80}]\n")
    assert m.done and not m.failed and d.log == ["undock", "dock"] * 2
    # the dock faces along y: the room is at smaller y, and left (looking into the room) is at larger x
    assert np.allclose(goals[0], [2.0, -1.0]) and np.allclose(goals[1], [1.0, 0.0])


def test_goes_back_to_the_waypoint_after_stepping_aside():
    """Somebody makes the robot leave its waypoint while it waits. It goes back, turns, and waits for the rest of the time."""
    m = Mission(load("frame: odom\nsteps: [{goto: [3, 1, 90]}, {wait: 4}, {goto: [0, 0]}]\n"), FakeDocking(), lambda s: None)
    p, yaw, t, at, waited, pushed = np.zeros(2), 0.0, 0.0, [], 0.0, 0
    while not m.done and t < 100:
        reached = bool(at) and np.allclose(p, at[-1])
        a = m.step(t, p, yaw, reached)
        if a.mode == "goto":
            at.append(a.goal)
            p = np.array(a.goal)
        elif m.step_name == "wait":
            waited += 0.05 if np.allclose(p, (3, 1)) else 0.0
            if pushed < 2 and waited > 1.5 + pushed:
                p, yaw, pushed = p + [0.6, 0.0], 0.0, pushed + 1
        yaw = wrap(yaw + 0.05 * a.vel[2])
        t += 0.05
        if m.step_name == "goto" and m.steps[0][1] == [0, 0]:
            assert np.allclose(p, (3, 1)) or np.allclose(p, (0, 0))
    goals = [g for i, g in enumerate(at) if i == 0 or not np.allclose(g, at[i - 1])]
    assert m.done and pushed == 2 and goals == [(3.0, 1.0), (0.0, 0.0)] and waited == pytest.approx(4.0, abs=0.4)


class Lost(IdealRobot):
    """The odometry has slipped since the robot left its dock. The dock hangs on a wall."""

    slip = np.array([-3.0, 0.5])

    def odometry(self):
        return self.pose[:2] + self.slip

    def do(self, a: Action):
        super().do(Action("goto", tuple(np.array(a.goal) - self.slip)) if a.mode == "goto" else a)
        self.pose[0] = min(self.pose[0], -0.45)


@pytest.mark.parametrize("slip, corrected", [((-3.0, 0.5), 1), ((-5.0, -1.0), 1), ((2.0, -1.0), 0), ((0.1, -0.1), 0)])
def test_finds_the_dock_although_the_odometry_has_slipped(slip, corrected):
    """After a slip of -3 m, the place in front of the dock seems to be 3 m farther away than it is: behind the wall. The robot must
    notice the markers on its way. After a slip of 2 m, it stops too early, and finds them from there."""
    r, log, goals = Lost(DockConfig(), (-8.0, 1.0, 0.0)), [], []
    r.slip = np.array(slip)
    m = Mission(load("frame: odom\ndock: {pose: [0, 0, 0]}\nsteps: [dock]\n"), r.docking, log.append)
    while not m.done and r.t < 60:
        reached = bool(goals) and np.linalg.norm(r.odometry() - goals[-1]) < 0.3
        a = m.step(r.t, r.odometry(), r.pose[2], reached, None, r.charging)
        if a.mode == "goto" and (not goals or not np.allclose(goals[-1], a.goal)):
            goals.append(a.goal)
        r.tick(a)
    assert m.done and not m.failed and r.docking.attempt == 1 and r.charging
    assert np.allclose(m.dock[:2], slip, atol=0.05)
    assert sum("drifted" in x for x in log) == len(goals) - 1 == corrected


def test_low_battery_interrupts_the_mission():
    m, d, log, goals = run("frame: dock\nbattery: {low: 30, resume: 60}\nsteps: [undock, {goto: [3, 0]}, {wait: 20}, {goto: [5, 0]}]\n",
                           lambda t: 90.0 if t < 5 else 20.0 if t < 8 else 95.0)
    assert m.done and not m.failed and d.log == ["undock", "dock", "undock"]
    assert any("battery" in x for x in log) and np.allclose(goals[-1], [1.0, -3.0])
    assert np.allclose(goals[-2], [1.0, -1.0])  # it was waiting at the first waypoint, and goes on with that


def test_drawing_has_the_right_size():
    text = drawing("APRILTAG_36h11", Marker(0, 0.16))
    black = re.search(r'width="([\d.]+)" height="[\d.]+" fill="black"', text)
    assert float(black.group(1)) == 160.0 and "210.0mm" in text
