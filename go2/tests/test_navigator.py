"""The map, the tracker, the shield and the behaviour when something fails, with the ideal sensors of scene.py."""

from pathlib import Path

import numpy as np
import pytest

import navrl_go2_core as core
from scene import HEIGHT, Robot, quat, rpy

MOVING = 3  # label of a point, see core/fusion_map.hpp
POLICY = str(Path(__file__).resolve().parents[1] / "models" / "navrl_policy.bin")


def stand(r, seconds):
    for _ in range(round(10 * seconds)):
        r.look()
        r.nav.drive(r.t, 0, 0, 0)


def test_empty_floor_is_free_although_the_mounts_are_wrong():
    r = Robot(camera_error=(0.01, 0, 0.02, 1.0, 1.5, 0))
    stand(r, 3)
    assert r.blocked(-6, 6, -6, 6) == 0


@pytest.mark.parametrize("pitch", [0.0, 13.0])
def test_low_box_in_front_of_the_robot(pitch):
    """A level lidar does not see it. It must be in the map and stay there when the camera looks away or is blind."""
    r = Robot(lidar_pitch=pitch)
    r.boxes = [(1.0, 0.0, 0.15, 0.2, 0.18)]
    stand(r, 1.5)
    assert r.blocked(0.8, 1.2, -0.25, 0.25) >= 3
    r.blind = True
    stand(r, 3)
    assert r.blocked(0.8, 1.2, -0.25, 0.25) >= 3
    r.blind = False
    r.rot = rpy(0, 0, np.pi / 2)
    stand(r, 3)
    assert r.blocked(0.8, 1.2, -0.25, 0.25) >= 3


def test_box_that_was_taken_away_is_forgotten_when_the_camera_sees_the_floor():
    r = Robot(lidar_pitch=0.0)
    r.boxes = [(1.2, 0.0, 0.15, 0.2, 0.18)]
    stand(r, 4)
    assert r.blocked(1.0, 1.4, -0.25, 0.25) >= 3
    r.boxes = []
    stand(r, 3)
    assert r.blocked(1.0, 1.4, -0.25, 0.25) == 0


def test_table_does_not_block():
    """The robot fits below it. Its legs are obstacles."""
    r = Robot()
    r.cylinders = [(1.5, s * 0.6, 0.03, 0.72) for s in (-1, 1)]
    r.boxes = []
    stand(r, 2)
    assert r.blocked(1.3, 1.7, -0.4, 0.4) == 0
    assert r.blocked(1.3, 1.7, 0.45, 0.75) >= 1


@pytest.mark.parametrize("sensor", ["lidar", "camera", "both"])
def test_person_is_tracked_and_leaves_no_trail(sensor):
    def only(cfg):
        cfg.lidar.enabled, cfg.camera.enabled = sensor != "camera", sensor != "lidar"

    r = Robot(change=only)
    r.boxes = [(4.0, 0.0, 0.1, 3.5, 1.0)]  # a wall behind
    stand(r, 2)
    for i in range(30):
        y = -1.2 + 0.08 * i
        r.cylinders = [(2.0, y, 0.25, 1.7)]
        stand(r, 0.1)
    m = r.nav.moving(r.t)
    assert len(m) == 1
    assert np.allclose(m[0].v, [0, 0.8], atol=0.2) and np.allclose(m[0].p, [2.0, y + 0.08], atol=0.2)
    assert r.blocked(1.6, 2.4, -1.3, y - 1.0) == 0
    r.cylinders = []
    stand(r, 2)
    assert not r.nav.moving(r.t) and r.blocked(1.6, 2.4, -1.5, 1.8) == 0


def test_points_for_a_route_planner():
    """The wall and somebody who has always stood there, but not after he or she has started to walk. No wall that has been gone
    for more than two seconds. And always the floor under the robot, which no sensor sees."""
    r = Robot()
    r.nav.keep_cloud(True)
    r.boxes = [(4.0, 0.0, 0.1, 3.5, 1.0)]

    def points():
        c = r.nav.cloud()
        assert np.allclose(c[0], [0, 0, 0, 0], atol=0.02) and np.allclose(c[:, 2], c[:, 3], atol=0.02) and c[:, 3].max() < 0.6
        c = c[c[:, 3] > 0.15]
        assert len(np.unique(np.floor(10 * c[:, [0, 1, 3]]), axis=0)) == len(c)
        return np.sum(c[:, 0] > 3.8), np.sum(np.hypot(c[:, 0] - 2.0, c[:, 1] - r.cylinders[0][1]) < 0.4)

    r.cylinders = [(2.0, -1.2, 0.25, 1.7)]
    stand(r, 3)
    wall, person = points()
    assert wall > 200 and person > 15
    for i in range(30):
        r.cylinders = [(2.0, -1.2 + 0.08 * i, 0.25, 1.7)]
        stand(r, 0.1)
    wall, person = points()
    assert wall > 200 and person < 3
    r.boxes = []
    stand(r, 1.5)
    assert points()[0] > 200
    stand(r, 0.8)
    assert points()[0] == 0


@pytest.mark.parametrize("turns_back", [False, True])
def test_person_in_the_open_is_seen_as_a_whole(turns_back):
    """Nothing is behind the person, so no ray has passed at the height of the chest before the person comes. Points there
    must count as moving all the same, because the floor showed that the place is free. Otherwise, only the rear part of
    the person is tracked, and the track is too narrow and lags behind."""
    r = Robot()
    stand(r, 2)
    way = [-1.6 + 0.1 * i for i in range(33)]
    for i, y in enumerate(way + way[::-1][:20] if turns_back else way):
        r.cylinders = [(2.0, y, 0.25, 1.7)]
        stand(r, 0.1)
    p, a = r.nav.scan(0)
    body = (a[:, 0] > 0) & (p[:, 2] > 0.4)
    assert body.sum() > 100 and np.mean(a[body, 1] == MOVING) > 0.95
    m = r.nav.moving(r.t)
    assert len(m) == 1 and m[0].width > 0.42 and np.allclose(m[0].p, [2.0, y], atol=0.12)


@pytest.mark.parametrize("x", [-1.2, -1.8])
def test_person_who_passes_behind_the_robot_in_the_open(x):
    """There, no sensor has seen the floor, and no ray comes back from the sky. So nothing shows that the place was free before.
    The points belong to the person all the same, because the track arrives there at the same time."""
    r = Robot()
    stand(r, 2)
    for i in range(48):
        y = 2.4 - 0.08 * i
        r.cylinders = [(x, y, 0.25, 1.7)]
        stand(r, 0.1)
        m = r.nav.moving(r.t)
        if -1.2 < y < 1.2:
            assert len(m) == 1 and m[0].width > 0.4, (round(y, 2), [(t.p, t.width) for t in m])
            assert np.allclose(m[0].p, [x, y - 0.08], atol=0.12) and np.allclose(m[0].v, [0, -0.8], atol=0.2)


def test_part_of_a_person_at_the_edge_of_the_picture():
    """The camera sees only half of the person. The lidar sees the whole, so the half must not pull the track aside."""
    r = Robot()
    stand(r, 2)
    for y in np.arange(0.4, 1.65, 0.05):
        r.cylinders = [(2.0, y, 0.25, 1.7)]
        stand(r, 0.1)
    p, a = r.nav.scan(1)
    seen = p[(a[:, 0] > 0) & (p[:, 2] > 0.4), 1]
    assert len(seen) and seen.max() < y + 0.12  # the test is about this case
    m = r.nav.moving(r.t)
    assert len(m) == 1 and m[0].width > 0.42 and np.allclose(m[0].p, [2.0, y], atol=0.06)


def test_two_people_who_pass_each_other():
    """The nearer one hides a part of the other. The middle of the visible part is not the middle of the person: if it were taken
    for that, the person would seem to stop, or to be much faster."""
    r = Robot()
    stand(r, 2)
    worst, known = 0.0, 0
    for i in range(44):
        y = 1.8 - 0.08 * i
        q = [np.array([1.6, y]), np.array([2.4, -y])]
        r.cylinders = [(*c, 0.25, 1.7) for c in q]
        stand(r, 0.1)
        if not -1.2 < y < 1.0:
            continue
        for c, v in zip(q, (-0.8, 0.8)):
            m = min(r.nav.moving(r.t), key=lambda k: np.linalg.norm(k.p - c - [0, 0.1 * v]), default=None)
            worst = max(worst, np.linalg.norm(m.v - [0, v]) if m else 9)
            known += m is not None
    assert worst < 0.35, worst


@pytest.mark.parametrize("away,speed,middle,stop,pause", [(0.5, 0.7, 0.0, 0.45, 8), (0.6, 0.7, 0.1, 0.6, 8), (0.6, 0.8, 0.0, 0.45, 12)])
def test_somebody_who_was_hidden_does_not_seem_to_be_farther_away(away, speed, middle, stop, pause):
    """He or she stands in front of the robot. Another person comes between them, stands there so long that the track of the hidden
    one ends, and walks on. Then the points of both are one group. As one track, both would seem to be in the middle."""
    r = Robot()
    r.boxes = [(s * 5.0, 0, 0.1, 5, 2.0) for s in (-1, 1)] + [(0, s * 5, 5, 0.1, 2.0) for s in (-1, 1)]
    stand(r, 2)
    y, seen = -1.4, 0
    for i in range(100):
        a = np.array([1.4, 0.08 * max(0, 14 - i)])
        if i > 14 and (y < middle or pause == 0):
            y = min(stop, y + 0.1 * speed)
        elif i > 14:
            pause -= 1
        r.cylinders = [(*a, 0.25, 1.7), (1.4 - away, y, 0.25, 1.7)]
        stand(r, 0.1)
        if i > 20 and abs(np.arctan2(y, 1.24 - away)) > np.arcsin(0.25 / np.hypot(1.24 - away, y)):  # his or her middle is visible
            g, c = r.nav.grid()
            cells = [0.1 * np.array(q) + c[:2] for q in np.argwhere(g)]
            near = [k.p[0] - 0.5 * k.width for k in r.nav.moving(r.t) if np.linalg.norm(k.p - a) < 0.6]
            near += [q[0] for q in cells if np.linalg.norm(q + 0.05 - a) < 0.4]
            assert near and min(near) < a[0] - 0.25 + 0.1, (i, near)
            seen += 1
    assert seen > 50


def test_track_does_not_stay_at_a_pillar():
    """Somebody walks past behind a pillar. The robot walks around it and sees more and more of it at the same time. The new
    points belong to the pillar. Otherwise, they would pull the track to it, and a part would stay there as a person."""
    r = Robot()
    for i in range(90):
        q = np.array([3.25, -2.5 + 0.06 * i])
        r.cylinders = [(2.4, 0.9, 0.5, 1.9), (*q, 0.25, 1.7)]
        stand(r, 0.1)
        r.p = np.array([0.07 * max(0, i - 10), 0.0, HEIGHT])
        if i > 20:
            assert all(np.linalg.norm(k.p - q) < 0.25 for k in r.nav.moving(r.t)), (i, [(k.p, k.width) for k in r.nav.moving(r.t)])
    assert len(r.nav.moving(r.t)) == 1


def test_pole_does_not_cut_a_person_into_two():
    r = Robot()
    r.boxes = [(1.0, 0.0, 0.04, 0.04, 1.9), (4.0, 0.0, 0.1, 4.0, 2.0)]
    stand(r, 2)
    for i in range(60):
        r.cylinders = [(2.0, -1.2 + 0.04 * i, 0.25, 1.7)]
        r.look()
        assert i < 10 or len(r.nav.tracks) == 1, i


@pytest.mark.parametrize("a,b,stop,most", [((2.0, -2.5, 0.8), (2.0, -3.05, 0.8), 16, 1.3),  # one behind the other, who stops
                                           ((1.2, -2.0, 0.4), (1.75, -2.0, 0.8), 99, 1.2),  # one overtakes the other
                                           ((2.0, -2.0, 0.8), (2.55, -1.7, 0.5), 99, 0.6)])
def test_two_people_who_walk_side_by_side_part(a, b, stop, most):
    """For the sensors, they are one thing at first. When they part, both must be known soon. a, b: x, y and velocity."""
    r = Robot()
    r.boxes = [(s * 5.0, 0, 0.1, 5, 2.0) for s in (-1, 1)] + [(0, s * 5, 5, 0.1, 2.0) for s in (-1, 1)]
    stand(r, 2)
    q, v = np.array([a[:2], b[:2]]), np.array([[0.0, a[2]], [0.0, b[2]]])
    unknown = 0.0
    for i in range(45):
        if i == stop:
            v[1] = 0.0
        q += 0.1 * v
        r.cylinders = [(*x, 0.25, 1.7) for x in q]
        r.look()
        m = r.nav.moving(r.t)
        if i >= 8:
            unknown += 0.1 * any(all(np.linalg.norm(k.p - x) > 0.3 or np.linalg.norm(k.v - u) > 0.4 for k in m) for x, u in zip(q, v))
    assert unknown < most


def test_somebody_who_comes_out_from_behind_a_wall_does_not_seem_to_come_closer():
    """First, only the edge is visible of him or her. It is farther away than the nearest point, but nearer than the middle."""
    r = Robot(change=lambda c: setattr(c.camera, "enabled", False))
    r.boxes = [(1.2, -0.7, 0.05, 1.0, 1.9), (5.0, 0.0, 0.1, 5.0, 2.0)]
    stand(r, 2)
    off, v = [], []
    for i in range(40):
        y = 2.0 - 0.05 * i  # walks behind the wall and vanishes there
        r.cylinders = [(2.4, y, 0.25, 1.7)]
        r.look()
        if y - 0.2 < 0.6 < y + 0.15:  # a part of him or her is hidden
            off += [k.p[0] - 2.4 for k in r.nav.moving(r.t)]
            v += [k.v[0] for k in r.nav.moving(r.t)]
    assert len(off) > 4 and abs(np.mean(off)) < 0.035 and min(v) > -0.07, (np.mean(off), min(v))


def test_somebody_beside_the_robot_is_where_the_lidar_sees_him_or_her():
    """The lidar is not in the middle of the robot, so it looks at him or her in another direction."""
    r = Robot(change=lambda c: setattr(c.camera, "enabled", False))
    r.boxes = [(s * 5.0, 0, 0.1, 5, 2.0) for s in (-1, 1)] + [(0, s * 5, 5, 0.1, 2.0) for s in (-1, 1)]
    stand(r, 2)
    for i in range(25):
        away = 0.08 * max(0, 14 - i)
        r.cylinders = [(0.1 + 0.3 * away, 0.6 + away, 0.25, 1.7)]
        r.look()
    m = r.nav.moving(r.t)
    assert len(m) == 1 and abs(m[0].p[0] - 0.1) < 0.02 and abs(m[0].p[1] - 0.6) < 0.05


def test_knows_since_when_somebody_stands():
    r = Robot()
    stand(r, 2)
    for i in range(80):
        r.cylinders = [(2.0, -2.0 + 0.08 * min(i, 40), 0.25, 1.7)]
        r.look()
    m = r.nav.moving(r.t)
    assert len(m) == 1 and 3.2 < r.t - m[0].t_walked < 4.0  # the tracker notices it late


@pytest.mark.parametrize("speed", [-1.5, 1.5])
def test_people_walk_on_during_a_scan(speed):
    """A frame of the lidar takes 0.1 s, and its points show somebody where he or she was in the middle of it, on average."""
    def only(cfg):
        cfg.camera.enabled = False

    r = Robot(change=only)
    stand(r, 2)
    r.walk, off = np.array([0.0, speed]), []
    for i in range(30):
        y = speed * (-1.6 + 0.1 * i)
        r.cylinders = [(2.5, y, 0.25, 1.7)]
        t = r.t  # the first points are taken now
        r.look()
        if i > 12:
            off += [(k.p[1] - y - speed * (r.t - t)) * np.sign(speed) for k in r.nav.moving(r.t)]
    assert len(off) == 17 and abs(np.mean(off)) < 0.03, np.mean(off)


def test_shield_stops_in_front_of_a_wall():
    r = Robot()
    r.boxes = [(2.0, 0.0, 0.1, 2.0, 1.0)]
    stand(r, 1)
    for _ in range(60):
        r.look()
        c = r.nav.drive(r.t, 1.0, 0.0, 0.0)
        r.p = r.p + 0.1 * np.array([c.vx, c.vy, 0])
    gap = 1.9 - (r.p[0] + 0.42)
    assert 0.0 < gap < 0.32 and c.shielded  # margin 0.05, cells of 0.1 m, reaction
    assert c.state == core.State.ACTIVE and c.lidar_ok and c.camera_ok  # although it does not see the floor any more


def move(r, c):
    """The robot does exactly what it is told for 0.1 s."""
    r.p = r.p + 0.1 * r.rot @ [c.vx, c.vy, 0]
    r.rot = r.rot @ rpy(0, 0, 0.1 * c.wz)


def gap_to(r, x, radius):
    """Between the outline of the robot, three discs, and a disc around x."""
    return min(np.linalg.norm(x - r.p[:2] - s * r.rot[:2, 0]) for s in (-0.22, 0, 0.22)) - radius - 0.18


def test_shield_lets_a_person_pass():
    r = Robot(change=lambda c: setattr(c, "use_policy", False))
    stand(r, 2)
    r.nav.set_goal([9.0, 0.0])
    gap = 9
    for i in range(70):
        q = np.array([5.0 - 0.08 * i, 0.0])  # comes straight toward the robot
        r.cylinders = [(*q, 0.25, 1.7)]
        r.look()
        move(r, r.nav.step(r.t))
        gap = min(gap, gap_to(r, q, 0.25))
    assert gap > 0.0 and r.p[0] > 3.0


def walk_among(r, goal, people, n):
    """The robot walks to a goal. people(i): where each person is at step i, and with which velocity; the robot knows both. It
    answers as the real one does: late, and with at most 2 m/s^2. Returns the smallest gap."""
    v, gap = np.zeros(2), 9.0
    r.nav.set_goal(goal)
    for i in range(n):
        q = people(i)
        r.cylinders = [(*a, 0.25, 1.7) for a, _ in q]
        r.look()
        r.nav.set_true_tracks(r.t, [[*a, *b, 0.5, 1.7] for a, b in q])
        c = r.nav.step(r.t)
        d = 0.33 * (np.array([c.vx, c.vy]) - v)
        v = v + d * min(1.0, 0.2 / max(1e-9, np.linalg.norm(d)))
        r.p = r.p + 0.1 * r.rot @ [*v, 0]
        r.rot = r.rot @ rpy(0, 0, 0.1 * c.wz)
        gap = min([gap] + [gap_to(r, a + 0.1 * np.array(b), 0.25) for a, b in q])
    return gap


@pytest.mark.parametrize("speed,x", [(0.8, 8.0), (0.8, 10.0), (1.0, 10.0)])
def test_does_not_enter_a_passage_while_somebody_comes(speed, x):
    """The passage is too narrow for both and 4 m long, and the robot walks backwards slower than people walk forwards. So the robot must
    not wait until it has no safe velocity any more: then it is too late to get out."""
    r = Robot(change=lambda c: setattr(c, "use_policy", False))
    r.boxes = [(4.0, s * 1.1, 2.0, 0.5, 1.5) for s in (-1, 1)] + [(2.0 + s * 9.0, 0, 0.1, 6, 2.0) for s in (-1, 1)] + [(2.0, s * 6, 9, 0.1, 2.0) for s in (-1, 1)]
    stand(r, 2)
    gap = walk_among(r, [8.0, 0.0], lambda i: [((x - 0.1 * speed * i, 0.0), (-speed, 0.0))], 160)
    assert gap > 0.1 and r.p[0] > 4.0


def passage(width, person):
    """The robot walks through a passage in which somebody stands at one side. Returns when it is past him or her, and the
    smallest gap."""
    r = Robot(change=lambda c: setattr(c, "use_policy", False))
    r.boxes = [(3.0, s * (0.5 * width + 0.5), 1.5, 0.5, 1.5) for s in (-1, 1)] + [(2.0 + s * 7.0, 0, 0.1, 6, 2.0) for s in (-1, 1)] + [(2.0, s * 6, 7, 0.1, 2.0) for s in (-1, 1)]
    stand(r, 2)
    past = []

    def people(i):
        past.append(r.p[0] > 3.6)
        return [((3.0, person), (0.0, 0.0))]

    gap = walk_among(r, [6.0, 0.0], people, 130)
    assert past[-1] and abs(r.p[1]) < 0.5 * width
    return 0.1 * past.index(True), gap


@pytest.mark.parametrize("width,person", [(1.3, 0.35), (1.5, 0.45), (1.7, 0.5)])
def test_passes_somebody_who_stands_in_a_narrow_passage(width, person):
    """Beside him or her, there is no way out. But it does not wait in front of the passage forever."""
    t, gap = passage(width, person)
    assert t < 10 and gap > 0.12, (t, gap)


def test_does_not_wait_where_it_has_a_way_out_as_long_as_he_or_she_stands():
    t, gap = passage(2.0, 0.6)
    assert t < 5 and gap > 0.2, (t, gap)


@pytest.mark.parametrize("x,y,start,ahead,top", [(1.9, 0.7, 0.7, 0.8, 1.0), (2.0, -1.1, 0.9, 0.9, 0.9), (2.3, 1.1, 0.2, 1.2, 1.1),
                                                 (2.5, 0.7, 1.3, 0.6, 0.9), (1.7, -0.8, 0.5, 0.6, 1.0), (1.3, -1.1, 0.2, 0.6, 1.1)])
def test_somebody_starts_to_walk_across_its_way(x, y, start, ahead, top):
    """From x, y, when the robot is at `start`, to a point ahead of it. At first he or she is slow and seems to pass behind the
    robot, but then becomes as fast as `top`. The robot cannot change its own velocity at once either."""
    r = Robot(change=lambda c: setattr(c, "use_policy", False))
    r.boxes = [(3.0 + s * 8.0, 0, 0.1, 6, 2.0) for s in (-1, 1)] + [(3.0, s * 5, 8, 0.1, 2.0) for s in (-1, 1)]
    stand(r, 1.5)
    q, v, u = np.array([x, y]), np.zeros(2), None

    def people(i):
        nonlocal q, v, u
        if u is None and r.p[0] > start:
            u = r.p[:2] + [ahead, 0] - q
            u /= np.linalg.norm(u)
        if u is not None:
            v = u * min(top, np.linalg.norm(v) + 0.1)
            q = q + 0.1 * v
        return [(q, v)]

    assert walk_among(r, [6.0, 0.0], people, 60) > 0.1


@pytest.mark.parametrize("x", [0.9, 1.2, 1.5])
def test_passes_somebody_who_has_stopped_so_that_it_could_get_away(x):
    """He or she stops beside the robot's way. When the robot is at x, he or she walks straight toward it, as fast as people do."""
    r = Robot(change=lambda c: setattr(c, "use_policy", False))
    r.boxes = [(s * 6.0, 0, 0.1, 6, 2.0) for s in (-1, 1)] + [(0, s * 6, 6, 0.1, 2.0) for s in (-1, 1)]
    stand(r, 2)
    r.nav.set_speed(0.5)
    q, v, u = None, None, None

    def people(i):
        nonlocal q, v, u
        if u is None:
            q, v = np.array([1.5, 0.6 + 0.08 * max(0, 20 - i)]), np.array([0.0, -0.8 if i < 20 else 0.0])
            if r.p[0] > x:
                u = (r.p[:2] - q) / np.linalg.norm(r.p[:2] - q)
        else:
            v = u * min(1.0, np.linalg.norm(v) + 0.1)
            q = q + 0.1 * v
        return [(q, v)]

    assert walk_among(r, [4.5, 0.0], people, 120) > 0.15 and r.p[0] > 4.0


@pytest.mark.parametrize("angle,x", [(0, 0.65), (90, 0.5), (180, 0.65)])
def test_does_not_give_up_if_a_touch_seems_certain(angle, x):
    """Somebody is so near and so fast that every way leads to a touch. The robot walks away all the same: the touch becomes
    softer, and people do not always walk on as expected."""
    r = Robot(change=lambda c: setattr(c, "use_policy", False))
    r.boxes = [(s * 6.0, 0, 0.1, 6, 2.0) for s in (-1, 1)] + [(0, s * 6, 6, 0.1, 2.0) for s in (-1, 1)]
    stand(r, 2)
    r.nav.set_goal([2.0, 3.0])
    r.look()
    u = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    r.nav.set_true_tracks(r.t, [[*(x * u), *(-0.8 * u), 0.5, 1.7]])
    c = r.nav.step(r.t)
    assert c.stuck and np.hypot(c.vx, c.vy) > 0.5 and np.dot([c.vx, c.vy], u) < -0.1 and c.wz == 0.0  # it does not even turn


@pytest.mark.parametrize("held", [True, False])
def test_waypoint_that_is_sent_again_and_again(held):
    """A route planner sends the next point of its route five times per second, always 2.5 m in front of the robot. The robot must
    still notice when it does not get on, and it must not think so while it walks."""
    r = Robot(change=lambda c: setattr(c, "use_policy", False))
    stand(r, 1)
    impatient = []
    for i in range(60):
        if i % 2 == 0:
            r.nav.set_goal(r.p[:2] + [2.5, 0.05 * np.sin(i)])
        r.look()
        c = r.nav.step(r.t)
        impatient.append(c.impatient)
        if not held:
            move(r, c)
    assert (sum(impatient) > 20) == held and (held or not any(impatient)) and (held or r.p[0] > 3.0)


@pytest.mark.parametrize("speed", [0.8, 1.6])
@pytest.mark.parametrize("angle", [0, 45])
def test_is_not_pushed_against_a_box(angle, speed):
    """The robot stands 3 cm beside a box, and somebody comes. No velocity is safe, but it must not lead into the box."""
    r = Robot(policy=POLICY)
    r.boxes = [(s * 4.5, 0, 0.1, 4, 1.5) for s in (-1, 1)] + [(0, s * 4, 4, 0.1, 1.5) for s in (-1, 1)] + [(0.0, -0.43, 0.8, 0.2, 0.5)]
    r.p[0] = -1.8
    stand(r, 3)
    for _ in range(18):
        r.p = r.p + [0.1, 0, 0]
        stand(r, 0.1)
    r.nav.set_goal((3.0, 0.5))
    stuck = 0
    for d in np.arange(3.0, 0.5, -0.1 * speed):
        r.cylinders = [(d * np.cos(np.deg2rad(angle)), d * np.sin(np.deg2rad(angle)), 0.25, 1.7)]
        r.look()
        c = r.nav.step(r.t)
        stuck += c.stuck
        assert c.vy > -0.02
    assert stuck > 3  # the test is about this case


def test_docking_stops_for_people_who_cross_in_front():
    """It lets them pass and does not step aside."""
    r = Robot()
    stand(r, 2)
    slowest = 9
    for i in range(60):
        r.cylinders = [(1.2, 2.4 - 0.08 * i, 0.25, 1.7)]
        r.look()
        c = r.nav.drive(r.t, 0.2, 0.0, 0.0)
        assert c.vy == pytest.approx(0, abs=1e-6) and -1e-6 < c.vx < 0.201 and c.state == core.State.ACTIVE
        slowest = min(slowest, c.vx)
        move(r, c)
    assert slowest < 0.1 and c.vx == pytest.approx(0.2)


def meet(r, start, step, n, aside=core.Aside.YIELD, command=None):
    """Somebody walks from start, by `step` in 0.1 s, past or into the robot, which wants to stand still. Returns the smallest
    gap, how far the robot went, and whether it was asked to step aside."""
    p0, gap, yielded = r.p.copy(), 9.0, False
    for i in range(n):
        q = np.array(start, float) + i * np.array(step)
        r.cylinders = [(*q, 0.25, 1.7)]
        r.look()
        c = command(r.t) if command else r.nav.drive(r.t, 0.0, 0.0, 0.0, 0.0, aside)
        yielded |= c.state == core.State.YIELDING
        move(r, c)
        gap = min(gap, gap_to(r, q, 0.25))
    return gap, np.linalg.norm(r.p - p0), yielded


@pytest.mark.parametrize("speed", [0.6, 1.0])
@pytest.mark.parametrize("angle", [0, 60, 90, 180])
def test_steps_aside_for_somebody_who_would_walk_into_it(angle, speed):
    """And stands still again when he or she has passed."""
    r = Robot()
    r.boxes = [(s * 6.0, 0, 0.1, 6, 2.0) for s in (-1, 1)] + [(0, s * 6, 6, 0.1, 2.0) for s in (-1, 1)]  # a room
    stand(r, 2)
    u = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    gap, way, yielded = meet(r, 4.0 * u, -0.1 * speed * u, round(80 / speed))
    assert yielded and gap > 0.0 and 0.2 < way < 1.5
    c = r.nav.drive(r.t, 0.0, 0.0, 0.0)
    assert c.vx == c.vy == 0.0 and c.state == core.State.ACTIVE


@pytest.mark.parametrize("then", ["wait", "never", "cancel"])
def test_comes_to_rest_gently_after_a_step_aside(then):
    """A legged robot may stumble if it stops from a side step at once. But if it is told to stop, it does so."""
    r = Robot()
    stand(r, 2)
    speeds, yielded = [], False
    for i in range(80):
        r.cylinders = [(0.0, 2.5 - 0.08 * i, 0.25, 1.7)]
        r.look()
        if yielded and speeds and then == "cancel":
            r.nav.cancel()
            c = r.nav.step(r.t)
        else:
            c = r.nav.drive(r.t, 0.0, 0.0, 0.0, 0.0, core.Aside.NEVER if yielded and speeds and then == "never" else core.Aside.YIELD)
        if c.state == core.State.YIELDING:
            yielded, speeds = True, []  # it may begin again
        if yielded:
            speeds.append(np.hypot(c.vx, c.vy))
        move(r, c)
    assert yielded and speeds[0] > 0.3 and speeds[-1] == 0.0
    if then == "wait":
        assert np.diff(speeds).max() < 1e-6 and np.diff(speeds).min() > -0.1 - 1e-6, speeds  # 1 m/s^2
    else:
        assert speeds[1] == 0.0


def test_stops_at_once_if_it_has_walked_on_after_a_step_aside():
    r = Robot(policy=POLICY)
    stand(r, 2)
    c, i = None, 0
    while c is None or c.state != core.State.YIELDING:
        r.cylinders, i = [(0.0, 2.5 - 0.08 * i, 0.25, 1.7)], i + 1
        r.look()
        c = r.nav.drive(r.t, 0.0, 0.0, 0.0)
        move(r, c)
    r.cylinders = []
    r.nav.set_goal(tuple(r.p[:2] + [4.0, 0.0]))
    for _ in range(20):
        r.look()
        c = r.nav.step(r.t)
        move(r, c)
    assert np.hypot(c.vx, c.vy) > 0.3
    r.look()
    c = r.nav.drive(r.t, 0.0, 0.0, 0.0)
    assert c.vx == c.vy == 0.0


@pytest.mark.parametrize("arrived", [True, False])
def test_steps_aside_at_its_goal_but_never_without_a_goal(arrived):
    """Afterwards it stays there, and it still says that it has arrived."""
    r = Robot(policy=POLICY)
    stand(r, 2)
    if arrived:
        r.nav.set_goal((0.0, 0.0))
    assert r.nav.step(r.t).state == (core.State.REACHED if arrived else core.State.IDLE)
    gap, way, yielded = meet(r, (0.0, 2.5), (0.0, -0.06), 90, command=r.nav.step)
    assert (yielded and gap > 0.0 and 0.2 < way < 1.5) if arrived else (not yielded and way == 0.0)
    c = r.nav.step(r.t)
    assert c.vx == c.vy == c.wz == 0.0 and c.state == (core.State.REACHED if arrived else core.State.IDLE)


def test_does_not_stop_in_front_of_somebody_when_it_arrives():
    r = Robot(change=lambda c: setattr(c, "use_policy", False))
    stand(r, 2)
    r.nav.set_true_tracks(r.t, [[1.2, 0.0, -1.0, 0.0, 0.5, 1.7]])
    r.nav.set_goal([0.1, 0.0])  # near enough
    c = r.nav.step(r.t)
    assert c.state == core.State.YIELDING and np.hypot(c.vx, c.vy) > 0.3


@pytest.mark.parametrize("change", [lambda c: setattr(c, "step_aside", False), None])
def test_can_be_told_not_to_step_aside(change):
    """By the settings, or for one command."""
    r = Robot(change=change)
    stand(r, 2)
    gap, way, yielded = meet(r, (0.0, 2.5), (0.0, -0.06), 40, core.Aside.YIELD if change else core.Aside.NEVER)
    assert way == 0.0 and not yielded and gap < 0.0


def test_steps_only_forwards_or_backwards_if_it_must_not_leave_the_line():
    """It walks onto its dock, for example. The place that it otherwise keeps out of does not matter then."""
    r = Robot()
    r.nav.set_keep_out((0.8, 0.0), 1.15)
    stand(r, 2)
    for i in range(35):
        r.cylinders = [(-0.2, 2.5 - 0.08 * i, 0.25, 1.7)]  # comes from the side, toward the rear end
        r.look()
        c = r.nav.drive(r.t, 0.0, 0.0, 0.0, 0.0, core.Aside.ALONG)
        assert c.vy == pytest.approx(0.0, abs=1e-9)
        move(r, c)
    assert r.p[0] > 0.2 and r.p[1] == 0.0


@pytest.mark.parametrize("away", [0.8, 1.3])
@pytest.mark.parametrize("angle", range(0, 360, 60))
def test_does_not_step_onto_the_edge_of_its_dock(angle, away):
    """No sensor sees the edge, but the robot knows where the dock is. Somebody comes from the opposite side, so that the way
    there would be the shortest."""
    u = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    side = np.array([-u[1], u[0]])
    ways = []
    for radius in (0.0, 1.15):
        r = Robot()
        r.nav.set_keep_out(tuple(away * u), radius)
        stand(r, 2)
        near, gap = away, 9.0
        for i in range(60):
            q = -2.5 * u + 0.08 * i * u + 0.2 * side
            r.cylinders = [(*q, 0.25, 1.7)]
            r.look()
            move(r, r.nav.drive(r.t, 0.0, 0.0, 0.0))
            near, gap = min(near, np.linalg.norm(r.p[:2] - away * u)), min(gap, gap_to(r, q, 0.25))
        ways.append(near)
        assert gap > 0.0
    assert ways[1] > min(away, 1.15) - 0.03, ways


def test_does_not_turn_into_somebody_who_stands_beside_it():
    r = Robot()
    stand(r, 2)
    for i in range(20):  # comes from the side and stops beside the rear end
        r.cylinders = [(-0.35, -2.05 + 0.08 * i, 0.25, 1.7)]
        r.look()
        r.nav.drive(r.t, 0.0, 0.0, 0.0, 0.0, core.Aside.NEVER)
    assert 0.02 < gap_to(r, np.array(r.cylinders[0][:2]), 0.25) < 0.12
    stand(r, 1)
    for sign in (-1, 1):
        r.rot = rpy(0, 0, 0)
        for _ in range(20):
            r.look()
            move(r, r.nav.drive(r.t, 0.0, 0.0, sign * 0.5))
        turned = np.arctan2(r.rot[1, 0], r.rot[0, 0])
        assert gap_to(r, np.array(r.cylinders[0][:2]), 0.25) > 0.01
        assert (abs(turned) < 0.2 if sign > 0 else turned < -0.5), turned  # to the left, the rear end swings to the right


@pytest.mark.parametrize("side", [-1, 1])
def test_turns_beside_a_box(side):
    """The rear end swings past it, nearer than the margin. If the robot refused to turn because of that, it would stand there
    for good: it is told only to turn, and the box does not go away."""
    r = Robot()
    r.boxes, gaps = [(-0.44, side * 0.44, 0.1, 0.1, 1.0)], []
    stand(r, 2)
    for _ in range(80):
        r.look()
        move(r, r.nav.drive(r.t, 0.0, 0.0, side * -0.5))
        gaps.append(gap_to(r, np.array([-0.34, side * 0.34]), 0.0))
    turned = np.arctan2(r.rot[1, 0], r.rot[0, 0]) * -side % (2 * np.pi)
    assert turned == pytest.approx(4.0, abs=0.1) and 0.05 < min(gaps) < 0.10, (turned, min(gaps))


@pytest.mark.parametrize("side", [-1, 1])
def test_walks_on_beside_a_box_before_it_turns(side):
    """A longer box, and it is to walk forwards, too. So it walks on while it cannot turn with the usual margin."""
    r = Robot()
    r.boxes, gaps = [(-0.1, side * 0.44, 0.4, 0.1, 1.0)], []
    stand(r, 2)
    for _ in range(160):
        r.look()
        move(r, r.nav.drive(r.t, 0.2, 0.0, side * -0.5))
        gaps.append(min(gap_to(r, np.array([x, side * 0.34]), 0.0) for x in np.linspace(-0.5, 0.3, 17)))
    turned = np.arctan2(r.rot[1, 0], r.rot[0, 0]) * -side
    assert r.p[0] > 0.4 and turned > 1.0 and min(gaps) > 0.11, (r.p[0], turned, min(gaps))


def test_stands_still_if_every_step_would_be_worse():
    """In front of it is a wall, to the side it must not go, and somebody passes close behind it."""
    r = Robot()
    r.boxes = [(0.62, 0.0, 0.1, 1.0, 1.0)]
    stand(r, 2)
    for i in range(60):
        r.cylinders = [(-0.75, 2.4 - 0.08 * i, 0.25, 1.7)]
        r.look()
        c = r.nav.drive(r.t, 0.0, 0.0, 0.0, 0.0, core.Aside.ALONG)
        assert abs(c.vx) < 0.01 and abs(c.vy) < 0.01, (i, c.vx)


def test_stays_where_it_is_for_somebody_who_passes():
    r = Robot()
    stand(r, 2)
    gap, way, yielded = meet(r, (1.1, 2.5), (0.0, -0.08), 60)
    assert way == 0.0 and not yielded and gap > 0.2


def test_is_not_pushed_around_by_somebody_who_stands_near():
    """He or she walks up to the robot and stops. The robot cannot know that, but it moves only once and not far."""
    r = Robot()
    stand(r, 2)
    way = []
    for i in range(120):
        r.cylinders = [(max(0.95, 3.0 - 0.07 * i), 0.0, 0.25, 1.7)]
        r.look()
        move(r, r.nav.drive(r.t, 0.0, 0.0, 0.0))
        way.append(np.linalg.norm(r.p[:2]))
    assert way[-1] < 0.9 and np.ptp(way[60:]) < 0.02


@pytest.mark.parametrize("gap", [0.08, 0.02, -0.03])
def test_docking_goes_on_beside_an_obstacle(gap):
    """A wall to the left: the robot may not come closer than the margin, or not at all if it is too close already, but it
    can walk back."""
    r = Robot()
    r.boxes = [(0.0, 0.3 + gap, 5.0, 0.1, 1.0)]
    stand(r, 2)
    for _ in range(100):
        r.look()
        c = r.nav.drive(r.t, -0.2, 0.3, 0.0)
        assert c.vx == pytest.approx(-0.2) and c.vy > -1e-6
        move(r, c)
    assert r.p[1] < max(0.01, gap)
    c = r.nav.drive(r.t, 0.0, -0.3, 0.0)
    assert c.vy == pytest.approx(-0.3)


@pytest.mark.parametrize("walls,x,rule", [(True, 0.0, True), (True, -0.5, True), (False, 0.3, True), (True, 0.0, False)])
def test_somebody_who_stood_beside_the_robot_leaves_nothing_in_the_map(walls, x, rule):
    """The robot walks up to a person who stands still. Close to it, both sensors see only the middle of the person."""
    def change(cfg):
        cfg.map.left_voxels = 3 if rule else 99

    r = Robot(change=change)
    if walls:  # otherwise, no ray returns that points upwards
        r.boxes = [(s * 4, 0, 0.1, 4, 2.5) for s in (-1, 1)] + [(0, s * 4, 4, 0.1, 2.5) for s in (-1, 1)]
    r.p[0], r.cylinders = -1.5, [(x, 0.62, 0.25, 1.7)]
    stand(r, 4)
    for _ in range(15):
        r.p = r.p + [0.1, 0, 0]
        stand(r, 0.1)
    stand(r, 2)
    assert r.blocked(x - 0.3, x + 0.3, 0.3, 0.9) >= 4 and not r.nav.moving(r.t)
    r.cylinders = []
    stand(r, 3)
    assert (r.blocked(x - 0.4, x + 0.4, 0.2, 1.0) == 0) == rule


def test_low_box_is_still_there_when_its_upper_edge_was_seen_now_and_then():
    """The upper edge is at the limit between two voxels, so that the upper one is hit and free by turns."""
    r = Robot(lidar_pitch=0.0)
    for i in range(12):
        r.boxes = [(1.0, 0.0, 0.15, 0.2, 0.36 if i % 2 else 0.29)]
        stand(r, 0.4)
    r.blind = True
    stand(r, 4)
    assert r.blocked(0.8, 1.2, -0.25, 0.25) >= 6


@pytest.mark.parametrize("height,rule", [(0.13, True), (0.23, True), (0.34, True), (0.23, False)])
def test_low_box_is_still_there_when_the_robot_turns_away(height, rule):
    """The lowest rays of the lidar pass just above the box, through its uppermost voxels."""
    def change(cfg):
        cfg.map.edge_margin = 0.0 if rule else 1.0

    r = Robot(change=change)
    r.boxes = [(0.95, 0.0, 0.2, 0.2, height)]
    stand(r, 2)
    before = r.blocked(0.75, 1.15, -0.2, 0.2)
    for i in range(1, 41):
        r.rot = rpy(np.deg2rad(1.5) * np.sin(i), 0, np.deg2rad(2.5 * i))  # the body rocks a little
        stand(r, 0.1)
    left = r.blocked(0.75, 1.15, -0.2, 0.2)
    assert before >= 12 and (left >= before - 2 if rule else left < 0.6 * before)


def test_free_means_that_a_ray_has_passed_close_to_the_floor():
    """Beside the robot, the lowest rays of the lidar pass above low obstacles. The map must not call this place free."""
    r = Robot()
    stand(r, 3)
    lidar = r.p + r.rot @ r.lidar_pos
    for a in np.deg2rad([50, 60, 70, 80]):
        d = np.stack([np.cos(r.el) * np.cos(r.az), np.cos(r.el) * np.sin(r.az), np.sin(r.el)], 1) @ (r.rot @ r.lidar_rot).T
        near = np.abs(np.arctan2(d[:, 1], d[:, 0]) - a) < 0.02
        slope = -(d[near, 2] / np.hypot(d[near, 0], d[near, 1])).min()
        for x in np.arange(0.6, 3.0, 0.1):
            height, v = lidar[2] - slope * x, r.nav.voxel(lidar[0] + x * np.cos(a), lidar[1] + x * np.sin(a), 0.15)
            if height > 0.16:  # of the lowest ray at the distance x
                assert v == 0.0
            if height < 0.0:
                assert v < 0.0


def test_box_is_still_there_when_somebody_who_sat_on_it_has_left():
    r = Robot()
    r.p[0], r.boxes = -1.5, [(0.0, 0.62, 0.2, 0.2, 0.3)]
    stand(r, 4)
    r.cylinders = [(0.0, 0.62, 0.18, 1.3)]
    stand(r, 4)
    for _ in range(15):
        r.p = r.p + [0.1, 0, 0]
        stand(r, 0.1)
    before = r.blocked(-0.2, 0.2, 0.42, 0.82)
    r.cylinders = []
    stand(r, 5)
    assert r.blocked(-0.2, 0.2, 0.42, 0.82) >= max(8, before - 2)


@pytest.mark.parametrize("careful", [True, False])
def test_waits_until_a_person_has_passed(careful):
    """Someone crosses close behind the robot, which wants to walk back. The robot must always be able to brake before the
    place where the person is now, although the person will be gone in time if he or she walks on."""
    def without(c):
        c.shield.margin_now, c.step_aside = -9.0, False

    r = Robot(change=None if careful else without)
    r.boxes = [(-3.0, 0.0, 0.1, 6.0, 3.0)]  # a wall: rays that end there show that the space before it is free
    stand(r, 2)
    gap = 9
    for i in range(40):
        q = np.array([-0.8, 2.0 - 0.07 * i])
        r.cylinders = [(*q, 0.25, 1.7)]
        r.look()
        move(r, r.nav.drive(r.t, -0.5 if q[1] < 0.8 else 0.0, 0.0, 0.0))
        gap = min(gap, gap_to(r, q, 0.25))
    assert gap > 0.04 if careful else gap < 0.0
    assert r.p[0] < -0.2


@pytest.mark.parametrize("careful", [True, False])
def test_looks_before_it_walks_to_the_side(careful):
    """A low box stands beside the robot, where neither sensor sees it. The next goal is behind the box."""
    r = Robot(policy=POLICY, change=None if careful else lambda c: setattr(c, "v_unseen", 9.0))
    r.boxes = [(0.1, -0.95, 0.15, 0.15, 0.2)]
    stand(r, 1)
    assert r.blocked(-0.3, 0.5, -1.3, -0.6) == 0
    r.nav.set_goal([0.0, -5.0])
    gap = 9
    for _ in range(120):
        r.look()
        move(r, r.nav.step(r.t))
        gap = min(gap, gap_to(r, np.array([0.1, -0.95]), 0.15))
    if careful:
        assert gap > 0.0 and r.p[1] < -3.5
    else:
        assert gap < 0.0  # without this rule, it hits the box

def test_robot_that_lies_on_the_floor_sees_no_obstacles():
    r = Robot()
    r.p[2] = 0.12
    stand(r, 2)
    assert r.nav.drive(r.t, 0.3, 0, 0).state == core.State.NO_DATA
    for z in np.linspace(0.12, HEIGHT, 10):  # gets up
        r.p[2] = z
        stand(r, 0.1)
    stand(r, 1)
    assert r.nav.drive(r.t, 0.3, 0, 0).state == core.State.ACTIVE
    assert r.blocked(-6, 6, -6, 6) == 0


def test_failures():
    r = Robot(policy=POLICY, change=lambda c: setattr(c, "slow_without_camera", 0.4))
    stand(r, 1)
    r.nav.set_goal([6.0, 0.0])

    def walk(seconds):
        for _ in range(round(10 * seconds)):
            r.look()
            c = r.nav.step(r.t)
        return c

    assert walk(1.5).vx > 0.9
    r.sees["camera"] = False
    c = walk(1.5)
    assert not c.camera_ok and 0.2 < c.vx < 0.45
    r.sees["camera"] = True
    assert walk(1.0).vx > 0.9
    r.sees["lidar"] = False
    c = walk(1.0)
    assert c.state == core.State.NO_DATA and c.vx == c.vy == c.wz == 0
    r.sees["lidar"] = True
    assert walk(1.0).vx > 0.9
    r.sees["odometry"] = False
    c = walk(1.0)
    assert c.state == core.State.NO_DATA and c.vx == c.vy == c.wz == 0


def test_stops_without_odometry_although_the_gyroscope_goes_on():
    """The gyroscope fills short gaps between the poses. It must not hide that the odometry has stopped."""
    r = Robot()
    stand(r, 1)
    r.sees["odometry"] = False
    stopped = None
    for i in range(1, 11):
        for k in range(20):
            r.nav.add_gyro(r.t - 0.1 + 0.005 * k, np.zeros(3))
        c = r.nav.drive(r.t, 0.3, 0, 0)
        if c.state == core.State.NO_DATA and stopped is None:
            stopped = 0.1 * i
            assert c.vx == c.vy == c.wz == 0
        r.look()
    assert stopped is not None and 0.3 < stopped <= 0.8


def test_clock_that_is_set_back():
    r = Robot()
    r.t = 100.0
    r.boxes = [(1.5, 0.0, 0.2, 0.2, 0.5)]
    stand(r, 1)
    assert r.blocked(1.2, 1.8, -0.3, 0.3) > 0
    r.t, r.boxes = 5.0, []
    stand(r, 1)
    assert r.nav.drive(r.t, 0, 0, 0).state == core.State.ACTIVE
    assert r.blocked(1.2, 1.8, -0.3, 0.3) == 0


def test_speed_limit():
    r = Robot(policy=POLICY)
    stand(r, 1)
    r.nav.set_goal([6.0, 0.0])
    r.nav.set_speed(0.5)
    for _ in range(15):
        r.look()
        c = r.nav.step(r.t)
    assert 0.4 < c.vx <= 0.5


def test_gyroscope_fills_the_gaps_of_a_slow_odometry():
    """10 poses per second that arrive 60 ms late, while the body rolls and turns as in a trot."""
    def truth(t):
        w = 2 * np.pi * 2.5
        return np.array([0.8 * t, 0.01 * np.sin(w * t), HEIGHT]), rpy(0.04 * np.sin(w * t), 0.02 * np.cos(w * t), 0.6 * t)

    def rate(t, h=1e-4):
        d = truth(t - h)[1].T @ truth(t + h)[1]
        return np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]]) / (4 * h)

    worst = {}
    for gyro in (False, True):
        nav, err = core.Navigator(core.NavigatorConfig()), []
        for k in range(1, 400):  # 5 ms steps
            t = 0.005 * k
            if gyro:
                nav.add_gyro(t, rate(t - 0.0025))
            if k % 20 == 12 and k > 20:
                p, r = truth(t - 0.06)
                nav.add_odometry(t - 0.06, p, quat(r))
            if k > 100:
                _, p, q = nav.pose()
                want = truth(t)
                err.append([np.linalg.norm(p - want[0]), 2 * np.arccos(min(1.0, abs(q @ quat(want[1]))))])
        worst[gyro] = np.max(err, 0)
    assert worst[True][0] < 0.04 and worst[True][1] < np.deg2rad(0.7)
    assert worst[False][0] > 0.08 and worst[False][1] > np.deg2rad(4)
