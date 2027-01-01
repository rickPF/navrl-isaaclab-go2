"""Top view of walks: scene, path, and what the navigator believed at the end.

python -m sim.plot OUT.png "both sensors=both" mixed:3 pillars:7 ...
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Affine2D

from .batch import parse
from .episode import Options, run
from .world import make_scene


def draw(ax, scene, t):
    color = {"pillar": "#7489a8", "low": "#e0a45c", "pole": "#333333"}
    for s in scene.statics:
        if s.shape == "box":
            r = Rectangle((-s.size[0], -s.size[1]), 2 * s.size[0], 2 * s.size[1], fc=color[s.kind], lw=0)
            r.set_transform(Affine2D().rotate(s.yaw).translate(s.x, s.y) + ax.transData)
            ax.add_patch(r)
        else:
            ax.add_patch(Circle((s.x, s.y), max(s.size[0], 0.04), fc=color[s.kind], lw=0))
    for p in scene.people:
        ax.plot([p.a[0], p.b[0]], [p.a[1], p.b[1]], color="#c44e58", lw=0.6, alpha=0.4)
        x, v = p.state(t)
        ax.add_patch(Circle(x, p.radius, fc="#c44e58", alpha=0.6, lw=0))
        ax.annotate("", x + v, x, arrowprops=dict(arrowstyle="->", color="#c44e58"))


if __name__ == "__main__":
    out, conf, *walks = sys.argv[1:]
    name, opt, over = parse(conf)
    n = len(walks)
    fig, axes = plt.subplots((n + 1) // 2, 2, figsize=(15, 5.2 * ((n + 1) // 2)), squeeze=False)
    for ax, w in zip(axes.flat, walks):
        kind, seed = w.split(":")
        rec = []
        last = {}

        def on(ep):
            last["ep"] = ep
            rec.append([ep.t, *ep.d.qpos[:2], ep.robot.yaw, ep.cmd.vx, ep.cmd.vy, ep.cmd.wz, ep.cmd.shielded, ep.cmd.stuck])

        r = run(kind, int(seed), Options(set=over, **opt), on)
        rec, ep = np.array(rec), last["ep"]
        draw(ax, make_scene(kind, int(seed)), ep.t)
        grid, corner = ep.nav.grid()
        ix, iy = np.nonzero(grid)
        c = np.array([ep.odom.to_world([corner[0] + (i + 0.5) * 0.1, corner[1] + (j + 0.5) * 0.1]) for i, j in zip(ix, iy)]).reshape(-1, 2)
        ax.scatter(c[:, 0], c[:, 1], s=5, c="k", marker="s", lw=0, alpha=0.5)
        ax.plot(rec[:, 1], rec[:, 2], color="#2a78d6", lw=1.5)
        sh = rec[rec[:, 7] > 0]
        ax.scatter(sh[:, 1], sh[:, 2], s=6, c="#e34948", zorder=3)
        x, y, yaw = rec[-1, 1:4]
        ax.annotate("", (x + 0.35 * np.cos(yaw), y + 0.35 * np.sin(yaw)), (x - 0.35 * np.cos(yaw), y - 0.35 * np.sin(yaw)),
                    arrowprops=dict(arrowstyle="-|>", color="#1baf7a", lw=3))
        for tr in ep.nav.moving(ep.t):
            q = ep.odom.to_world(tr.p)
            ax.add_patch(Circle(q, tr.width / 2, fill=False, ec="#4a3aa7", lw=1.5))
            ax.annotate("", ep.odom.to_world(tr.p + tr.v), q, arrowprops=dict(arrowstyle="->", color="#4a3aa7", lw=1.5))
        ax.plot(*ep.scene.goal, "x", color="k", ms=8)
        ax.set(xlim=(-1, 13.5), ylim=(-5.5, 5.5), aspect="equal",
               title=f"{name}  {w}: {r['outcome']} {r['hit'] or ''} after {r['time']:.1f} s, last command {ep.cmd.vx:.2f} {ep.cmd.vy:.2f} {ep.cmd.wz:.2f}")
    fig.tight_layout()
    fig.savefig(out, dpi=70)
