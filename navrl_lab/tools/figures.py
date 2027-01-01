"""Draw the figures of docs/ from results/ and print the tables of docs/results.md (matplotlib only, no Isaac Lab).

python -m navrl_lab.tools.figures [results] [docs/figures]
"""

import csv
import json
import os
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# one colour per kind of policy, the same in every figure
DYN80, RELEASED, DYN60, CURRICULUM = "#2a78d6", "#eb6834", "#4a3aa7", "#1baf7a"
INK, INK2, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
WINDOW = 25  # rows of the training log in the moving median
COUNTS = (0, 60, 80, 100, 120)  # dynamic obstacles
PAPER = {  # Table I, 350 static obstacles: "highest navigation success rates during training" [%]
    "fixed": {60: 94.33, 80: 74.51, 100: 62.30, 120: 54.98},
    "curriculum": {60: 94.33, 80: 82.71, 100: 80.96, 120: 68.65},
}


def axes(ncols=1, size=(8, 4.4)):
    fig, ax = plt.subplots(1, ncols, figsize=size, dpi=130, squeeze=False, sharey=True)
    fig.patch.set_facecolor(BG)
    for a in ax[0]:
        a.set_facecolor(BG)
        a.grid(True, color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=INK2, labelsize=9, length=0)
        for s in a.spines.values():
            s.set_visible(False)
    return fig, ax[0]


def save(fig, path):
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    print("wrote", path)


def read_csv(path):
    with open(path) as f:
        return [{k: float(v) if k != "reach_goal_runs" else v for k, v in r.items()} for r in csv.DictReader(f)]


def moving_median(y, w=WINDOW):
    return [statistics.median(y[max(0, i - w + 1) : i + 1]) for i in range(len(y))]


def success_by_count(rows, policies, vertical_range):
    """{count: (mean, min, max)} in % over the given policies (one row per policy, map and count)."""
    out = {}
    for n in COUNTS[1:]:
        v = [100 * r["success"] for r in rows if r["policy"] in policies and r["num_dyn_obstacles"] == n and r["vertical_range"] == vertical_range]
        if v:
            out[n] = (statistics.mean(v), min(v), max(v))
    return out


def count_axis(a, title):
    a.set_title(title, color=INK, fontsize=10, loc="left")
    a.set_xticks(COUNTS[1:])
    a.set_xlabel("dynamic obstacles", color=INK2, fontsize=9)


def success_figure(res, out):
    with open(os.path.join(res, "success.jsonl")) as f:
        rows = [json.loads(x) for x in f]
    fig, ax = axes(2, (11, 4.9))
    series = [("NavRL's released policy", ["navrl_released"], RELEASED), ("trained here with 80, floating boxes", [f"seed{s}_dyn80" for s in range(3)], DYN80),
              ("trained here with 60, boxes on the ground", ["seed0_dyn60_ground"], DYN60), ("trained here with the curriculum, boxes on the ground", ["seed0_curriculum_ground"], CURRICULUM)]
    for a, title, vertical_range in ((ax[0], "Measured with boxes that float and move up and down\n(NavRL's public code)", 4.5),
                                     (ax[1], "Measured with boxes on the ground\n(probably how the released policy was trained)", 0)):
        for label, names, color in series:
            d = success_by_count(rows, names, vertical_range)
            a.fill_between(list(d), [v[1] for v in d.values()], [v[2] for v in d.values()], color=color, alpha=0.15, lw=0)
            a.plot(list(d), [v[0] for v in d.values()], color=color, lw=2, marker="o", ms=6.5, mec=BG, mew=1.5, label=label)
        a.set_ylim(45, 90)
        count_axis(a, title)
    ax[0].set_ylabel("success rate [%]", color=INK2, fontsize=9)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    save(fig, os.path.join(out, "success_by_obstacles.png"))


def stages(res, run):
    """{number of dynamic obstacles: success rates [%] in the rows of the training log}"""
    out = {}
    for r in read_csv(os.path.join(res, "runs", run, "train.csv")):
        out.setdefault(int(r["num_dyn"]), []).append(100 * r["reach_goal"])
    return out


def paper_figure(res, out):
    """The highest success rate in the training log, as in Table I of the paper."""
    fig, (a,) = axes(size=(8, 4.6))
    for names, ls, label in (("curriculum", "-", "paper, curriculum"), ("fixed", "--", "paper, fixed number")):
        a.plot(list(PAPER[names]), list(PAPER[names].values()), color=INK2, lw=2, ls=ls, marker="o", ms=6.5, mec=BG, mew=1.5, label=label)
    d = {n: max(v) for n, v in stages(res, "seed0_curriculum_ground").items()}
    a.plot(list(d), list(d.values()), color=CURRICULUM, lw=2, marker="o", ms=6.5, mec=BG, mew=1.5, label="this port, curriculum")
    for n, color, runs in ((60, DYN60, ["seed0_dyn60", "seed1_dyn60", "seed2_dyn60", "seed0_dyn60_ground"]), (80, DYN80, ["seed0_dyn80", "seed1_dyn80", "seed2_dyn80"])):
        y = [max(stages(res, r)[n]) for r in runs]
        a.scatter([n + 1.2 * (i - (len(y) - 1) / 2) for i in range(len(y))], y, s=42, color=color, edgecolor=BG, lw=0.8, zorder=3, label=f"this port, {len(y)} runs with {n}")
    a.set_ylim(40, 100)
    count_axis(a, "Highest success rate in the training log")
    a.set_ylabel("success rate [%]", color=INK2, fontsize=9)
    a.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK, handlelength=4)
    fig.tight_layout()
    save(fig, os.path.join(out, "paper_comparison.png"))


def print_tables(res):
    """The tables of docs/results.md in Markdown."""
    with open(os.path.join(res, "success.jsonl")) as f:
        rows = [json.loads(x) for x in f]
    names = sorted({r["policy"] for r in rows})
    groups = [("NavRL's released policy", ["navrl_released"])] + [
        (f"trained with {n}{' on the ground' if g else ''}", [x for x in names if x.endswith(f"_dyn{n}{g}")]) for n in (60, 80) for g in ("", "_ground")]
    groups.append(("trained with the curriculum on the ground", [x for x in names if "curriculum" in x]))
    for v in (4.5, 0):
        print(f"\nvertical range {v:g}: success [%], mean (lowest to highest)\n\n| Policy | " + " | ".join(map(str, COUNTS)) + " |\n" + "|---" * (len(COUNTS) + 1) + "|")
        for label, group in groups:
            if group:
                cells = []
                for n in COUNTS:
                    x = [100 * r["success"] for r in rows if r["policy"] in group and r["num_dyn_obstacles"] == n and r["vertical_range"] == v]
                    cells.append("" if not x else f"{x[0]:.0f}" if len(x) == 1 else f"{statistics.mean(x):.0f} ({min(x):.0f} to {max(x):.0f})")
                print(f"| {label} | " + " | ".join(cells) + " |")
    print("\none row per policy and map: success / collision / time-out [%]")
    for r in sorted(rows, key=lambda r: (r["vertical_range"], r["policy"], r["map_seed"], r["num_dyn_obstacles"])):
        print(f"  range {r['vertical_range']:g}  {r['policy']:24s} map {r['map_seed']}  {r['num_dyn_obstacles']:3d}: "
              + " / ".join(f"{100 * r[k]:.1f}" for k in ("success", "collision", "timeout")) + f"  ({r['episodes']} episodes)")
    path = os.path.join(res, "critic.jsonl")
    if os.path.exists(path):
        print("\nreturns and value network\n\n| Policy | Obstacles | Vertical range | Changed | Explained variance | Bias | Std of the returns here | at the end of training |\n" + "|---" * 8 + "|")
        with open(path) as f:
            for r in map(json.loads, f):
                print(f"| {r['policy']} | {r['num_dyn_obstacles']} | {r['vertical_range']:g} | " + (f"{r['varied']} = {r['value']:g}" if r["varied"] else "")
                      + f" | {r['explained_var']:.2f} | {r['bias']:+.0f} | {r['ppo_return_std']:.1f} | {r['checkpoint_return_std']:.1f} |")


def weights_figure(res, out):
    """Size of the obstacle network's input weights (navrl_lab.tools.input_weights): what did each policy see?"""
    with open(os.path.join(res, "input_weights.csv")) as f:
        rows = list(csv.DictReader(f))
    inputs = list(rows[0])[1:]
    names = {"dir x": "direction x", "dir y": "direction y", "dir z": "direction z", "dist xy": "distance, horizontal", "dist z": "distance, vertical",
             "vel x": "velocity x", "vel y": "velocity y", "vel z": "velocity z (vertical)", "width": "width", "height": "height"}
    fig, (ax,) = axes(size=(8, 4.8))
    y = list(range(len(inputs)))[::-1]
    ax.axvline(0.9, color=MUTED, lw=1.2, ls="--")
    ax.annotate("size before training", (0.9, 9.55), textcoords="offset points", xytext=(5, -2), color=INK2, fontsize=8.5)
    for label, rs, color, dy in (("trained here with floating boxes (6 runs)", [r for r in rows if r["policy"].endswith(("_dyn60", "_dyn80"))], DYN80, 0.22),
                                 ("trained here with boxes on the ground (2 runs)", [r for r in rows if r["policy"].endswith("_ground")], CURRICULUM, 0),
                                 ("NavRL's released policy", [r for r in rows if r["policy"] == "navrl_released"], RELEASED, -0.22)):
        if not rs:
            continue
        x = [[float(r[i]) for r in rs] for i in inputs]
        ax.scatter([v for vs in x for v in vs], [yy + dy for yy, vs in zip(y, x) for _ in vs], s=46 if len(rs) == 1 else 26, color=color, edgecolor=BG, lw=0.8, label=label, zorder=3)
    ax.set_yticks(y, [names[i] for i in inputs])
    ax.set_xlim(0, 20)
    ax.set_ylim(-0.6, 9.9)
    ax.set_title("Size of the weights of each input that describes an obstacle", color=INK, fontsize=11, loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=BG, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    save(fig, os.path.join(out, "input_weights.png"))


def training_figure(res, out):
    runs = os.path.join(res, "runs")
    panels = [(f"{n} obstacles, floating boxes", [(f"seed{s}_dyn{n}", f"seed {s}", color, (1.0, 0.7, 0.45)[s]) for s in range(3)]) for n, color in ((60, DYN60), (80, DYN80))]
    panels.append(("Boxes on the ground", [("seed0_dyn60_ground", "60 obstacles", DYN60, 1.0), ("seed0_curriculum_ground", "curriculum", CURRICULUM, 1.0)]))
    panels = [(title, [x for x in lines if os.path.exists(os.path.join(runs, x[0]))]) for title, lines in panels]
    panels = [x for x in panels if x[1]]
    fig, ax = axes(len(panels), (4.2 * len(panels), 4.2))
    for a, (title, lines) in zip(ax, panels):
        ends = []
        for name, label, color, alpha in lines:
            t = read_csv(os.path.join(runs, name, "train.csv"))
            x, y = [r["env_frames"] / 1e9 for r in t], [100 * v for v in moving_median([r["reach_goal"] for r in t])]
            a.plot(x, y, color=color, lw=1.8, alpha=alpha)
            ends.append([y[-1], label, x[-1]])
            for before, r in zip(t, t[1:]):  # where the curriculum added obstacles
                if r["num_dyn"] != before["num_dyn"]:
                    a.axvline(r["env_frames"] / 1e9, color=color, lw=1, ls=":")
                    a.annotate(f"{r['num_dyn']:.0f}", (r["env_frames"] / 1e9, 3), xytext=(3, 0), textcoords="offset points", color=INK2, fontsize=8)
        ends.sort()
        yt = [e[0] for e in ends]
        for i in range(1, len(ends)):  # keep the labels apart
            yt[i] = max(yt[i], yt[i - 1] + 4)
        for (y, label, x), yl in zip(ends, yt):
            a.annotate(label, (x, y), xytext=(x + 0.02, yl - 1), color=INK2, fontsize=8)
        a.set_xlim(0, 1.33 if "floating" in title else 1.48)
        a.set_ylim(0, 100)
        a.set_title(title, color=INK, fontsize=11, loc="left")
        a.set_xlabel("training steps [1e9]", color=INK2, fontsize=9)
    ax[0].set_ylabel(f"success during training [%]\n(moving median of {WINDOW} log rows)", color=INK2, fontsize=9)
    fig.tight_layout()
    save(fig, os.path.join(out, "training_curves.png"))


def print_training_table(res):
    """Highest success in the training logs, per run and per number of dynamic obstacles."""
    print(f"\n{'run':26s} {'obstacles':>9s} {'iterations':>14s} {'rows':>5s}   highest success: median of {WINDOW} rows / single row [%] (iteration)")
    for name in sorted(os.listdir(os.path.join(res, "runs"))):
        t = read_csv(os.path.join(res, "runs", name, "train.csv"))
        for n in sorted({r["num_dyn"] for r in t}):
            stage = [r for r in t if r["num_dyn"] == n]
            y = [100 * r["reach_goal"] for r in stage]
            med = moving_median(y)[WINDOW - 1 :]
            print(f"{name:26s} {n:9.0f} {stage[0]['iter']:6.0f}-{stage[-1]['iter']:<7.0f} {len(y):5d}   " + (f"{max(med):.1f}" if med else "too few rows")
                  + f" / {max(y):.1f} ({stage[y.index(max(y))]['iter']:.0f}), last row {y[-1]:.1f}")
        e = [100 * r["reach_goal"] for r in read_csv(os.path.join(res, "runs", name, "eval.csv"))]
        print(f"{'':26s} evaluation, mean of the last 10: {statistics.mean(e[-10:]):.1f}")


def spikes_figure(res, out):
    """Single rows of the training log against the iterations since the last evaluation (which restarts all drones)."""
    runs = os.path.join(res, "runs")
    x, y = [], []
    for name in sorted(os.listdir(runs)):
        if name.endswith(("_dyn60", "_dyn80")):
            t = [r for r in read_csv(os.path.join(runs, name, "train.csv")) if r["iter"] >= 15000]
            base = statistics.median(r["reach_goal"] for r in t)
            x += [r["iter"] % 500 for r in t]
            y += [100 * (r["reach_goal"] - base) for r in t]
    fig, (ax,) = axes(size=(8, 4))
    ax.axhline(0, color=MUTED, lw=1)
    ax.scatter(x, y, s=9, color=DYN80, alpha=0.45, lw=0)
    ax.axvspan(75, 100, color=RELEASED, alpha=0.12, lw=0)
    ax.annotate("drones that restarted together reach the time limit\ntogether, most of them at the goal", (106, 12.5), color=INK, fontsize=9)
    ax.set_ylim(-37, 19)  # leaves out a few rows from a temporary drop in one run
    ax.set_xlabel("iterations since the last evaluation, which restarts all drones at once", color=INK2, fontsize=9)
    ax.set_title("Success in single log rows, difference from the run's median [points]", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    save(fig, os.path.join(out, "log_row_spikes.png"))
    spike = [b for a, b in zip(x, y) if 75 <= a <= 100]
    print(f"rows 75-100 iterations after a restart: {len(spike)} of {len(y)}, median {statistics.median(spike):+.1f}, highest {max(spike):+.1f} points; "
          f"highest elsewhere {max(b for a, b in zip(x, y) if not 75 <= a <= 100):+.1f}")


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else "results"
    out = sys.argv[2] if len(sys.argv) > 2 else "docs/figures"
    os.makedirs(out, exist_ok=True)
    training_figure(res, out)
    spikes_figure(res, out)
    weights_figure(res, out)
    success_figure(res, out)
    paper_figure(res, out)
    print_tables(res)
    print_training_table(res)


if __name__ == "__main__":
    main()
