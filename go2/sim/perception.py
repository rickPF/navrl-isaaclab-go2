"""What each sensor configuration sees, measured on identical data.

One robot walks through a scene. All its sensor data go to several navigators at once: lidar only, camera only, both.
Ten times per second their maps and tracks are compared with the true scene.

python -m sim.perception --n 40 --kinds mixed --out out/perception.json
python -m sim.perception --n 40 --kinds people --own-lidar      # with the lidar in the head of the Go2 in place of the Mid-360
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np

from .batch import init, parallel, parse

SECTORS = ("front", "side", "rear")


def sector(v, yaw):
    a = abs(np.degrees(np.arctan2(np.sin(np.arctan2(v[1], v[0]) - yaw), np.cos(np.arctan2(v[1], v[0]) - yaw))))
    return "front" if a < 43.5 else "side" if a < 120 else "rear"  # front: the field of view of the camera


def surface(s, p):
    """Nearest point on a static obstacle to p, and the distance."""
    q = np.asarray(p) - [s.x, s.y]
    if s.shape == "cylinder":
        d = np.linalg.norm(q)
        return np.array([s.x, s.y]) + q / max(d, 1e-9) * min(d, s.size[0]), max(0.0, d - s.size[0])
    c, n = np.cos(s.yaw), np.sin(s.yaw)
    r = np.array([c * q[0] + n * q[1], -n * q[0] + c * q[1]])
    k = np.clip(r, -np.array(s.size), s.size)
    w = np.array([c * k[0] - n * k[1], n * k[0] + c * k[1]]) + [s.x, s.y]
    return w, float(np.linalg.norm(r - k))


def walk(job):
    kind, seed, configs, own = job
    import navrl_go2_core as core

    from .episode import Episode, Options, navigator_config
    from .placement import CAMERA_POS
    from .world import make_scene

    scene = make_scene(kind, seed)
    late = {"odom_delay": 0.09} if own else {}  # as in dock.py
    ep = Episode(scene, Options(sensors="both", own_lidar=own, **late), seed)
    navs = {}
    for name, opt, conf in configs:
        o = Options(set=conf, own_lidar=own, **opt)
        navs[name] = core.Navigator(navigator_config(o, ep.lidar, CAMERA_POS, ep.camera.R))
    driver = ep.nav

    class Fan:  # every message goes to all navigators
        def __getattr__(self, attr):
            fns = [getattr(n, attr) for n in (driver, *navs.values())]
            return lambda *a: [f(*a) for f in fns]

    ep.nav = Fan()
    for _ in range(50):
        ep.step()
    c, s = np.cos(ep.odom.yaw), np.sin(ep.odom.yaw)
    goal = np.array([[c, -s], [s, c]]) @ scene.goal + ep.odom.p[:2]
    driver.set_goal(goal)
    for n in navs.values():
        n.set_goal(goal)
    rec = {n: {"people": [], "static": [], "false_tracks": 0, "false_cells": 0, "near_false": 0, "frames": 0} for n in navs}
    while ep.t < 45:
        if ep.k % 2 == 0:
            ep.command(driver.step(ep.t))
        ep.step()
        if ep.contact() or ep.robot.fallen() or ep.cmd.state == core.State.REACHED:
            break
        if ep.k % 5:
            continue
        p, yaw, t = ep.d.qpos[:2].copy(), ep.robot.yaw, ep.t
        people = [q.state(t) for q in scene.people]
        for name, nav in navs.items():
            r = rec[name]
            nav.step(t)
            r["frames"] += 1
            tracks = [(ep.odom.to_world(m.p), np.array([[np.cos(ep.odom.yaw), np.sin(ep.odom.yaw)], [-np.sin(ep.odom.yaw), np.cos(ep.odom.yaw)]]) @ m.v) for m in nav.moving(t)]
            for x, v in people:
                if np.linalg.norm(x - p) > 4.0 or np.linalg.norm(v) < 0.3:
                    continue
                e = [np.linalg.norm(q - x) for q, _ in tracks]
                i = int(np.argmin(e)) if e else -1
                hit = i >= 0 and e[i] < 0.5
                r["people"].append([sector(x - p, yaw), float(np.linalg.norm(x - p)), bool(hit), float(e[i]) if hit else None,
                                    float(np.linalg.norm(tracks[i][1] - v)) if hit else None])
            for q, v in tracks:
                if np.linalg.norm(q - p) < 4.0 and min((np.linalg.norm(x - q) for x, _ in people), default=9) > 0.7:
                    r["false_tracks"] += 1
            for o in scene.statics:
                q, d = surface(o, p)
                if d > 2.5:
                    continue
                m = np.array([[np.cos(ep.odom.yaw), -np.sin(ep.odom.yaw)], [np.sin(ep.odom.yaw), np.cos(ep.odom.yaw)]]) @ q + ep.odom.p[:2]
                r["static"].append([o.kind, sector(q - p, yaw), float(d), bool(nav.distance(*m) < 0.15)])
            grid, corner = nav.grid()
            ix, iy = np.nonzero(grid)
            for i, j in zip(ix, iy):
                w = ep.odom.to_world([corner[0] + (i + 0.5) * 0.1, corner[1] + (j + 0.5) * 0.1])
                if np.linalg.norm(w - p) > 3.0:
                    continue
                gap = min([surface(o, w)[1] for o in scene.statics] + [np.linalg.norm(x - w) - 0.25 for x, _ in people] + [9])
                if gap > 0.2:
                    r["false_cells"] += 1
                    r["near_false"] += np.linalg.norm(w - p) < 1.5
    ep.camera.renderer.close()
    return rec


def summary(recs, names):
    out = {}
    for n in names:
        people = [x for r in recs for x in r[n]["people"]]
        static = [x for r in recs for x in r[n]["static"]]
        frames = sum(r[n]["frames"] for r in recs)
        o = out[n] = {"frames": frames}
        for s in SECTORS:
            q = [x for x in people if x[0] == s]
            o[f"people_{s}"] = [sum(x[2] for x in q) / max(1, len(q)), len(q)]
        o["people_all"] = [sum(x[2] for x in people) / max(1, len(people)), len(people)]
        hit = [x for x in people if x[2]]
        o["people_error"] = float(np.mean([x[3] for x in hit])) if hit else None
        o["speed_error"] = float(np.mean([x[4] for x in hit])) if hit else None
        o["speed_error_p90"] = float(np.percentile([x[4] for x in hit], 90)) if hit else None
        # tracked, and well enough to predict the next second: position + velocity error below 0.5 m
        o["people_good"] = [sum(x[2] and x[3] + x[4] < 0.5 for x in people) / max(1, len(people)), len(people)]
        o["false_tracks_per_min"] = sum(r[n]["false_tracks"] for r in recs) / max(1, frames) * 600 / 10  # 1 s of a false track = 1
        for k in ("pillar", "low", "pole"):
            for s in ("front", "other"):
                q = [x for x in static if x[0] == k and (x[1] == "front") == (s == "front") and x[2] < 1.5]
                o[f"{k}_{s}"] = [sum(x[3] for x in q) / max(1, len(q)), len(q)]
        o["false_cells"] = sum(r[n]["false_cells"] for r in recs) / max(1, frames)
        o["near_false_cells"] = sum(r[n]["near_false"] for r in recs) / max(1, frames)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="*", default=["lidar sensors=lidar", "camera sensors=camera", "both sensors=both"])
    ap.add_argument("--kinds", default="mixed")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=22)
    ap.add_argument("--own-lidar", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    init()
    configs = [parse(c) for c in a.configs]
    t0 = time.time()
    recs = parallel(walk, [(k, s, configs, a.own_lidar) for k in a.kinds.split(",") for s in range(a.first, a.first + a.n)], a.jobs, init)
    names = [c[0] for c in configs]
    out = summary(recs, names)
    print(f"{'':22s}" + "".join(f"{n[:15]:>16s}" for n in names))
    for key in out[names[0]]:
        cells = []
        for n in names:
            v = out[n][key]
            cells.append(f"{100*v[0]:9.0f}% ({v[1]:4d})" if isinstance(v, list) else f"{v:16.3f}" if v is not None else f"{'-':>16s}")
        print(f"{key:22s}" + "".join(cells))
    print(f"{time.time() - t0:.0f} s")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
