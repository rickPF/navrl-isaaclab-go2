"""Many walks in parallel, and a table of the outcomes.

python -m sim.batch --kinds pillars,low,people,mixed --n 100 --out out/fusion.jsonl \
    "lidar sensors=lidar" "camera sensors=camera" "both sensors=both"

Each configuration is a name followed by Options (name=value). A key with a dot changes NavigatorConfig, for example
shield.margin=0.1 or map.hold=0.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
CONFIG_KEYS = {"v_max", "v_side", "v_unseen", "yaw_rate_max", "accel", "inflation", "width_margin", "slow_without_camera", "goal_tolerance",
               "slow_radius", "use_policy", "use_guide", "response", "patience", "policy_speed", "use_shield", "h_slope", "depth_step"}


def parse(text):
    name, *items = text.split()
    opt, conf = {}, {}
    for it in items:
        k, v = it.split("=", 1)
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
        (conf if "." in k or k in CONFIG_KEYS else opt)[k] = v
    return name, opt, conf


def work(job):
    from sim.episode import Options, run

    name, opt, conf, kind, seed = job
    r = run(kind, seed, Options(set=conf, **opt))
    r["config"] = name
    return r


def init():
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"


def parallel(fn, jobs, workers, init=None, renew=80):
    """map(fn, jobs) in several processes. After about `renew` jobs each, new ones are started: their memory grows with every run.

    With max_tasks_per_child, ProcessPoolExecutor hangs in Python 3.12, and a Pool does so when the system kills a process."""
    rows = []
    for i in range(0, len(jobs), workers * renew):
        part = jobs[i : i + workers * renew]
        with ProcessPoolExecutor(min(workers, len(part)), mp.get_context("spawn"), init) as pool:
            rows += pool.map(fn, part)
    return rows


def wilson(k, n):
    if n == 0:
        return 0.0, 1.0
    z, p = 1.96, k / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / (1 + z * z / n), (c + h) / (1 + z * z / n)


def table(rows, configs, kinds):
    print(f"{'config':22s} {'scene':8s} {'n':>4s} {'success':>8s} {'95% range':>12s}  outcomes{'':38s} time  path  shield")
    for c in configs:
        for k in kinds:
            r = [x for x in rows if x["config"] == c and x["kind"] == k]
            if not r:
                continue
            ok = [x for x in r if x["outcome"] == "success"]
            lo, hi = wilson(len(ok), len(r))
            out = {}
            for x in r:
                if x["outcome"] != "success":
                    key = x["outcome"] if x["outcome"] != "collision" else x["hit"] if "walked" in x["hit"] else "hit " + x["hit"]
                    out[key] = out.get(key, 0) + 1
            mean = lambda f, s: sum(f(x) for x in s) / max(1, len(s))  # noqa: E731
            print(f"{c:22s} {k:8s} {len(r):4d} {100*len(ok)/len(r):7.0f}% {100*lo:5.0f}-{100*hi:3.0f}%  "
                  f"{', '.join(f'{a} {b}' for a, b in sorted(out.items(), key=lambda q: -q[1])):46s} {mean(lambda x: x['time'], ok):4.1f}s {mean(lambda x: x['path'], ok):4.1f}m {100*mean(lambda x: x['shielded'], r):4.0f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--kinds", default="pillars,low,people,mixed")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=22)
    ap.add_argument("--out")
    a = ap.parse_args()
    kinds, configs = a.kinds.split(","), [parse(c) for c in a.configs]
    jobs = [(n, o, c, k, s) for s in range(a.first, a.first + a.n) for k in kinds for n, o, c in configs]
    init()
    t0 = time.time()
    rows = parallel(work, jobs, a.jobs, init)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    table(rows, [c[0] for c in configs], kinds)
    print(f"{len(rows)} walks in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
