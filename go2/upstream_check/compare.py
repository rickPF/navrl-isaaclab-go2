"""The same recorded walks through NavRL's map (as it is, and with the patch) and through the fusion map.

1. python -m upstream_check.compare record OUT_DIR --n 10      (needs the simulation, see ../sim)
2. docker run --rm -v $PWD/OUT_DIR:/data -u $(id -u) -e HOME=/tmp navrl-upstream-check /go2/upstream_check/replay.sh /data
3. python -m upstream_check.compare score OUT_DIR
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import pickle
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np

SETS = ("lidar", "camera", "both")


def record(job):
    kind, seed, out = job
    global mujoco
    import navrl_go2_core as core

    from sim.episode import Episode, Options, navigator_config
    from sim.placement import CAMERA_POS, LIDAR_POS
    from sim.world import make_scene
    import mujoco

    scene = make_scene(kind, seed)
    ep = Episode(scene, Options(sensors="both"), seed)
    navs = {s: core.Navigator(navigator_config(Options(sensors=s), ep.lidar, CAMERA_POS, ep.camera.R)) for s in SETS}
    raw, events, truth, ours = {}, [], [], {s: [] for s in SETS}
    driver, mount = ep.nav, (np.asarray(LIDAR_POS), ep.lidar.R)

    def at(t):  # the odometry of time t
        return raw[min(raw, key=lambda k: abs(k - t))]

    class Tap:
        def __getattr__(self, name):
            def call(*a):
                getattr(driver, name)(*a)
                for n in navs.values():
                    getattr(n, name)(*a)
                if name == "add_odometry":
                    raw[round(a[0], 3)] = np.r_[a[1], a[2]]
                elif name == "add_lidar":  # all points at the pose of the end of the frame, as lidar-inertial odometry gives them
                    p = np.asarray(a[1], float).copy()
                    end = at(a[0] + 0.08)
                    q1, r1 = pose(end)
                    for dt in np.unique(a[2]):
                        i = np.asarray(a[2]) == dt
                        q0, r0 = pose(at(a[0] + float(dt)))
                        world = (p[i] @ mount[1].T + mount[0]) @ r0.T + q0
                        p[i] = ((world - q1) @ r1 - mount[0]) @ mount[1]
                    p = p.astype(np.float32)
                    events.append(b"L" + struct.pack("<d", ep.t) + end.tobytes() + struct.pack("<ii", len(p), 0) + p.tobytes())
                elif name == "add_depth":
                    z = np.asarray(a[1])
                    events.append(b"D" + struct.pack("<d", ep.t) + at(a[0]).tobytes() + struct.pack("<ii", z.shape[1], z.shape[0])
                                  + (1000 * z + 0.5).astype(np.uint16).tobytes())

            return call

    ep.nav = Tap()
    for _ in range(50):
        ep.step()
    driver.set_goal(scene.goal + ep.odom.p[:2])
    while ep.t < 40:
        if ep.k % 2 == 0:
            ep.command(driver.step(ep.t))
        ep.step()
        if ep.contact() or ep.robot.fallen() or ep.cmd.state == core.State.REACHED:
            break
        if ep.k % 25 == 0:  # query: what does the map contain within 4 m?
            c = np.floor((ep.d.qpos[:2] @ rot(ep.odom.yaw).T + ep.odom.p[:2]) / 0.1) * 0.1 - 4.0
            events.append(b"Q" + struct.pack("<ddd", ep.t, *c))
            truth.append((ep.t, ep.d.qpos[:2].copy(), ep.robot.yaw, c, ep.odom.p.copy(), ep.odom.yaw))
            for s, n in navs.items():
                n.step(ep.t)
                g, corner = n.grid()
                i, j = np.rint((c - corner) / 0.1).astype(int)
                ours[s].append(np.asarray(g)[i:i + 80, j:j + 80].copy())
    ep.camera.renderer.close()
    name = Path(out) / f"{kind}{seed}"
    name.with_suffix(".in").write_bytes(b"".join(events))
    with open(name.with_suffix(".pkl"), "wb") as f:
        pickle.dump((scene, truth, ours), f)
    return len(truth)


def pose(x):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, x[3:])
    return x[:3], m.reshape(3, 3)


def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def score(out):
    from sim.perception import sector, surface

    rows = {}
    for f in sorted(Path(out).glob("*.pkl")):
        scene, truth, ours = pickle.load(open(f, "rb"))
        maps = {("this repository", s): ours[s] for s in SETS}
        for tag, name in (("up", "NavRL"), ("fixed", "NavRL with the patch")):
            for s in SETS:
                p = f.with_suffix(f".{tag}_{s}")
                if p.exists():
                    maps[(name, s)] = np.fromfile(p, np.uint8).reshape(-1, 80, 80)
        for key, grids in maps.items():
            r = rows.setdefault(key, {"seen": 0, "of": 0, "false": 0, "n": 0})
            for (t, p, yaw, c, op, oy), g in zip(truth, grids):
                ix, iy = np.nonzero(g)
                w = (np.stack([c[0] + (ix + 0.5) * 0.1, c[1] + (iy + 0.5) * 0.1], 1) - op[:2]) @ rot(oy)  # to the world
                w = w[np.linalg.norm(w - p, axis=1) < 3.0]
                r["n"] += 1
                gap = np.array([min((surface(o, q)[1] for o in scene.statics), default=9.0) for q in w])
                r["false"] += int((gap > 0.2).sum())
                for o in scene.statics:
                    q, d = surface(o, p)
                    if d > 1.5:
                        continue
                    r["of"] += 1
                    r["seen"] += bool(len(w)) and np.linalg.norm(w - q, axis=1).min() < 0.2
    print(f"{'map':24s} {'sensors':8s} {'obstacles within 1.5 m that are in the map':>44s} {'cells without an obstacle':>28s}")
    for (name, s), r in sorted(rows.items()):
        print(f"{name:24s} {s:8s} {100 * r['seen'] / max(1, r['of']):36.1f}% of {r['of']:4d} {r['false'] / max(1, r['n']):27.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("record", "score"))
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--kinds", default="pillars,low")
    a = ap.parse_args()
    if a.what == "record":
        Path(a.out).mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(12, mp.get_context("spawn")) as pool:
            print(list(pool.map(record, [(k, s, a.out) for k in a.kinds.split(",") for s in range(a.n)])))
    else:
        score(a.out)
