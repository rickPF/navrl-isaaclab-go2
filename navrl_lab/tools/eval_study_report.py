"""Analyse eval_study.py's result: where does the spread of the evaluation success rate come from?

python -m navrl_lab.tools.eval_study_report results/eval_study.npz results/runs/seed0_dyn80_navrl_eval/eval.csv docs/figures/eval_outcomes.png
"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


def autocorr_neff(x):
    """Effective number of independent drones for the mean of a 0/1 series along the line of drones
    (n / (1 + 2 * sum of positive-lag autocorrelations, summed until it first drops below 0))."""
    x = x.astype(float)
    n = len(x)
    v = x.var()
    if v == 0:
        return float("nan"), []
    xc = x - x.mean()
    rho = []
    for k in range(1, n // 2):
        r = float((xc[:-k] * xc[k:]).mean() / v)
        if r <= 0:
            break
        rho.append(r)
    return n / (1 + 2 * sum(rho)), rho


def main(npz, eval_csv, out_png):
    d = np.load(npz)
    ckpt, state, rep, outc = d["ckpt"], d["state"], d["repeat"], d["outcome"]
    reach = (outc == 1).astype(float)
    ck = sorted(set(ckpt.tolist()))
    st = sorted(set(state.tolist()))
    base = rep == 0
    R = np.zeros((len(ck), len(st)))
    for i, c in enumerate(ck):
        for j, s in enumerate(st):
            R[i, j] = reach[base & (ckpt == c) & (state == s)][0].mean()
    n = outc.shape[1]
    print("reach rate [%], rows = checkpoint, cols = obstacle start state")
    for i, c in enumerate(ck):
        print(f"  {c:6d}: " + " ".join(f"{100 * v:5.1f}" for v in R[i]) + f"   mean {100 * R[i].mean():5.1f}")
    print("  state mean: " + " ".join(f"{100 * v:5.1f}" for v in R.mean(0)))
    # two-way decomposition without replication: total = checkpoint + state + interaction/residual
    g = R.mean()
    ss_c = len(st) * ((R.mean(1) - g) ** 2).sum()
    ss_s = len(ck) * ((R.mean(0) - g) ** 2).sum()
    ss_t = ((R - g) ** 2).sum()
    ss_r = ss_t - ss_c - ss_s
    print(f"overall mean {100 * g:.1f}%, sd of all {R.size} runs {100 * R.std(ddof=1):.1f} pts, range {100 * R.min():.1f}-{100 * R.max():.1f}")
    print(f"share of the sum of squares: checkpoint {ss_c / ss_t:.2f}, obstacle state {ss_s / ss_t:.2f}, interaction {ss_r / ss_t:.2f}")
    print(f"sd of checkpoint means (over states) {100 * R.mean(1).std(ddof=1):.1f} pts; sd of state means (over checkpoints) {100 * R.mean(0).std(ddof=1):.1f} pts")
    print(f"binomial sd if the {n} drones were independent: {100 * np.sqrt(g * (1 - g) / n):.1f} pts")

    # repeats of an identical run
    last = ck[-1]
    sel = (ckpt == last) & (state == st[0])
    reps = outc[sel]
    print(f"identical runs (ckpt {last}, state {st[0]}): reach " + ", ".join(f"{100 * (r == 1).mean():.1f}" for r in reps)
          + f"; drones whose outcome differs from the first run: " + ", ".join(str(int((r != reps[0]).sum())) for r in reps[1:]))

    # correlation between neighbouring drones (spacing 32 m / n)
    neffs, rho1 = [], []
    for r in reach[base]:
        ne, rho = autocorr_neff(r)
        if rho:
            neffs.append(ne)
            rho1.append(rho[0])
    spacing = 32.0 / n
    print(f"neighbour spacing {100 * spacing:.1f} cm; lag-1 autocorrelation of 'reached' along the line: median {np.median(rho1):.2f}")
    print(f"effective number of independent drones per evaluation: median {np.median(neffs):.0f} (range {min(neffs):.0f}-{max(neffs):.0f}) of {n}")
    gneff = np.median(neffs)
    print(f"-> sd expected from that many independent trials: {100 * np.sqrt(g * (1 - g) / gneff):.1f} pts")
    # run lengths of identical outcomes along the line
    lens = []
    for o in outc[base]:
        change = np.flatnonzero(np.diff(o) != 0)
        b = np.concatenate([[-1], change, [n - 1]])
        lens += list(np.diff(b))
    lens = np.array(lens)
    print(f"runs of neighbouring drones with the same outcome: median length {np.median(lens):.0f} drones ({100 * np.median(lens) * spacing:.0f} cm), "
          f"mean {lens.mean():.0f}, drone-weighted mean {(lens ** 2).sum() / lens.sum():.0f}")

    # logged evaluation during training for the same checkpoints
    with open(eval_csv) as f:
        logged = {int(r["iter"]): float(r["reach_goal"]) for r in csv.DictReader(f)}
    print("logged during training vs re-evaluated (min-max over obstacle states):")
    for i, c in enumerate(ck):
        lv = logged.get(c)
        print(f"  {c}: logged {'-' if lv is None else f'{100 * lv:.1f}'}  re-eval {100 * R[i].min():.1f}-{100 * R[i].max():.1f}")

    # figure: per-drone outcome along the start line, last checkpoint, each obstacle state + repeats
    rows_img, labels = [], []
    for s in st:
        rows_img.append(outc[base & (ckpt == last) & (state == s)][0])
        labels.append(f"obstacle state {s + 1}")
    for k, r in enumerate(reps[1:], 1):
        rows_img.append(r)
        labels.append(f"state 1, repeat {k}")
    img = np.stack(rows_img)
    cmap = ListedColormap(["#ffffff", "#7cc5a0", "#7a2320"])
    fig, ax = plt.subplots(figsize=(12, 0.45 * len(rows_img) + 1.4), dpi=130)
    fig.patch.set_facecolor("#fcfcfb")
    ax.imshow(img, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0, vmax=2, extent=(-16, 16, len(rows_img), 0))
    ax.set_yticks(np.arange(len(rows_img)) + 0.5, labels, fontsize=9)
    ax.set_xlabel("start position x [m] (1024 drones, 3.1 cm apart)", fontsize=9, color="#52514e")
    ax.set_title(f"Outcome of each drone, checkpoint {last} (light: reached the goal, dark: collision, white: neither)", loc="left", fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors="#52514e", labelsize=8)
    fig.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    print("figure", out_png)


if __name__ == "__main__":
    main(*sys.argv[1:4])
