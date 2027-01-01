"""Reduce a training log (log.jsonl, about 20 MB) to two small CSV files.

``train.csv`` has the rows with episode statistics: one about every 60 iterations, each the mean over at least 1024
finished episodes. ``eval.csv`` has the evaluations. All fractions are kept as fractions (0-1). ``num_dyn`` is the number
of dynamic obstacles as given to the training; the environment rounds it down to a multiple of 8.

python -m navrl_lab.tools.compact_log logs/NAME/log.jsonl results/runs/NAME [NUM_DYN, for logs that do not record it]
"""

import csv
import json
import os
import sys

STATS = ("reach_goal", "collision", "truncated", "episode_len", "return")
LOSSES = ("actor_loss", "critic_loss", "entropy", "explained_var")


def main(log, out_dir, num_dyn=""):
    train, evals = [], []
    with open(log) as f:
        for r in map(json.loads, f):
            head = {"iter": r["iter"], "env_frames": r["env_frames"], "num_dyn": r.get("num_dyn", num_dyn)}
            if "train/stats.reach_goal" in r:
                train.append({**head, **{k: r["train/stats." + k] for k in STATS}, **{k: r[k] for k in LOSSES}})
            if "eval/stats.reach_goal" in r:
                runs = r.get("eval/runs.reach_goal", [])
                evals.append({**head, **{k: r["eval/stats." + k] for k in STATS}, "reach_goal_runs": " ".join(f"{x:.4f}" for x in runs)})
            last = r
    os.makedirs(out_dir, exist_ok=True)
    for name, rows in (("train.csv", train), ("eval.csv", evals)):
        with open(os.path.join(out_dir, name), "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"{out_dir}: {len(train)} training rows, {len(evals)} evaluations, last iteration {last['iter']}, "
          f"{last['wall_s'] / 3600:.2f} h, GPU memory at most {last['mem/device_used_gib']:.2f} GiB at the end")


if __name__ == "__main__":
    main(*sys.argv[1:4])
