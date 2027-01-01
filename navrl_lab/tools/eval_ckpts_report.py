"""How much does the fixed-condition evaluation still move by chance? Reads eval_ckpts.py's output.

Two evaluators with different obstacle seeds measure the same checkpoints. The difference between their
results is pure measurement noise (the policy is the same), so sd(difference) / sqrt(2) is the sd of one
evaluation. Also compares with the evaluation logged during training (NavRL's: one run, obstacles not reset).

python -m navrl_lab.tools.eval_ckpts_report results/eval_ckpts.jsonl results/runs/seed0_dyn80_navrl_eval/eval.csv docs/figures/eval_fixed_conditions.png
"""

import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A, B, OLD = "#2a78d6", "#eb6834", "#8a8984"  # categorical slots 1, 2 (dataviz reference palette) + muted ink
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def main(path, eval_csv, out_png):
    rows = [json.loads(l) for l in open(path)]
    ck = sorted({r["ckpt"] for r in rows})
    seeds = sorted({r["obstacle_seed"] for r in rows})
    R = {(r["ckpt"], r["obstacle_seed"]): np.array(r["reach"]) for r in rows}
    runs = len(rows[0]["reach"])
    with open(eval_csv) as f:
        logged = {int(r["iter"]): float(r["reach_goal"]) for r in csv.DictReader(f)}
    old = np.array([logged.get(c, np.nan) for c in ck])  # the last checkpoint has no logged evaluation
    has = ~np.isnan(old)

    print(f"{len(ck)} checkpoints, obstacle seeds {seeds}, {runs} runs each (run i uses layout i % 4)")
    print("reach rate [%] per run (seed: runs) and mean of the first 4 / all runs")
    for c in ck:
        print(f"  {c}: " + " | ".join(f"{s}: " + " ".join(f"{100 * v:4.1f}" for v in R[c, s]) + f"  m4 {100 * R[c, s][:4].mean():4.1f} m{runs} {100 * R[c, s].mean():4.1f}"
                                     for s in seeds) + (f"  | logged {100 * logged[c]:4.1f}" if c in logged else ""))
    s0, s1 = seeds[:2]
    res = {}
    for k in sorted({1, 2, 4, runs}):
        if k > runs:
            continue
        a = np.array([R[c, s0][:k].mean() for c in ck])
        b = np.array([R[c, s1][:k].mean() for c in ck])
        sd = np.std(a - b, ddof=1) / np.sqrt(2)
        res[k] = (a, b)
        print(f"mean of {k} run(s): sd of one evaluation (from seed difference) {100 * sd:.1f} pts; "
              f"mean |difference| {100 * np.abs(a - b).mean():.1f} pts; correlation between seeds {np.corrcoef(a, b)[0, 1]:.2f}")
    best = np.array([np.concatenate([R[c, s] for s in seeds]).mean() for c in ck])
    print(f"checkpoint means over all {runs * len(seeds)} runs: " + " ".join(f"{100 * v:.1f}" for v in best)
          + f"; sd across checkpoints {100 * best.std(ddof=1):.1f} pts")
    print(f"logged evaluation (1 run, {has.sum()} checkpoints): sd across checkpoints {100 * old[has].std(ddof=1):.1f} pts, "
          f"correlation with the {runs * len(seeds)}-run means {np.corrcoef(old[has], best[has])[0, 1]:.2f}")
    for k in res:
        if k == 1:
            continue
        sd1 = np.std(res[1][0] - res[1][1], ddof=1) / np.sqrt(2)
        print(f"  expected sd of a {k}-run mean if runs were independent: {100 * sd1 / np.sqrt(k):.1f} pts")
    for k, (a, b) in res.items():
        print(f"  {k}-run evaluation: sd across checkpoints {100 * a.std(ddof=1):.1f} / {100 * b.std(ddof=1):.1f} pts, "
              f"correlation with the {runs * len(seeds)}-run means {np.corrcoef(a, best)[0, 1]:.2f} / {np.corrcoef(b, best)[0, 1]:.2f}")

    # figure: logged (old) vs the 4-run evaluation with each obstacle seed
    a, b = res[4]
    x = np.array(ck) * 1024 * 32 / 1e9
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.plot(x, 100 * old, color=OLD, lw=1.5, ls="--", marker="o", ms=5, mec=BG, mew=1.5, label="NavRL's evaluation, logged during training (1 run)")
    ax.plot(x, 100 * a, color=A, lw=2, marker="o", ms=6, mec=BG, mew=2, label=f"fixed conditions, mean of 4 runs, obstacle seed {s0}")
    ax.plot(x, 100 * b, color=B, lw=2, marker="o", ms=6, mec=BG, mew=2, label=f"fixed conditions, mean of 4 runs, obstacle seed {s1}")
    ax.set_ylim(30, 80)
    ax.set_title("Success in the evaluation [%]", color=INK, fontsize=11, loc="left")
    ax.set_xlabel("training steps [1e9]", color=INK2, fontsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.tick_params(colors=INK2, labelsize=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=1, frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    print("figure", out_png)


if __name__ == "__main__":
    main(*sys.argv[1:4])
