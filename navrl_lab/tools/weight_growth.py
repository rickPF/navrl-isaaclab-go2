"""Estimate how long a policy was trained from the size of its weights.

With Adam at a fixed learning rate the weights keep growing during training, and the layers in front of a LayerNorm
are free to do so. Runs with the same networks and optimiser therefore trace a common curve of weight size against
iterations. This script fits that curve on the saved checkpoints of our runs and reads off where another checkpoint
(NavRL's released one) lies. CPU only.

python -m navrl_lab.tools.weight_growth --checkpoint navrl_checkpoint.pt --runs logs/seed0_dyn80 logs/seed1_dyn80 --out logs/growth.json
(--runs needs all checkpoints of a run; results/runs/ has only the last one)
"""

import argparse
import glob
import json
import os
import re

import numpy as np

from navrl_lab.checkpoint import load_state_dict

# weights followed (all but the last MLP one) by a LayerNorm, so their size does not change the network's function
LAYERS = {
    "lidar conv 1": "feature_extractor.cnn.0.weight",
    "lidar conv 2": "feature_extractor.cnn.2.weight",
    "lidar conv 3": "feature_extractor.cnn.4.weight",
    "lidar linear": "feature_extractor.cnn.7.weight",
    "obstacle MLP 1": "feature_extractor.dyn.1.0.weight",
    "obstacle MLP 2": "feature_extractor.dyn.1.3.weight",
    "shared MLP 1": "feature_extractor.mlp.0.weight",
    "shared MLP 2": "feature_extractor.mlp.3.weight",
}


def sizes(path):
    d = load_state_dict(path)
    return [d[k].float().pow(2).mean().sqrt().item() for k in LAYERS.values()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--fit_from", type=int, default=10000, help="first iteration used in the power-law fit")
    p.add_argument("--out", default="")
    a = p.parse_args()
    ref = sizes(a.checkpoint)
    curves = {}
    for r in a.runs:
        its = sorted(int(re.findall(r"_(\d+)\.pt", f)[0]) for f in glob.glob(os.path.join(r, "checkpoint_*.pt")))
        its = [i for i in its if i > 0]
        curves[os.path.basename(r.rstrip("/"))] = (its, [sizes(os.path.join(r, f"checkpoint_{i}.pt")) for i in its])
    out = {"iterations": {k: v[0] for k, v in curves.items()}, "layers": {}}
    print(f"{'layer':15s} {'released':>9s} {'ours, last':>11s} {'ratio':>6s} {'exponent':>9s} {'implied iterations (each run)'}")
    for j, name in enumerate(LAYERS):
        implied, expo, last = [], [], []
        for its, s in curves.values():
            x = np.array(its, float)
            y = np.array([v[j] for v in s])
            m = x >= a.fit_from
            b, c = np.polyfit(np.log(x[m]), np.log(y[m]), 1)
            expo.append(b)
            last.append(y[-1])
            implied.append(float(np.exp((np.log(ref[j]) - c) / b)))
        out["layers"][name] = {"released": ref[j], "ours": {k: [v[j] for v in s[1]] for k, s in curves.items()},
                               "exponent": expo, "implied_iterations": implied}
        print(f"{name:15s} {ref[j]:9.3f} {np.mean(last):11.3f} {ref[j] / np.mean(last):6.2f} {np.mean(expo):9.2f}  "
              + " ".join(f"{v:.3g}" for v in implied))
    allv = np.array([v["implied_iterations"] for v in out["layers"].values()])
    print(f"median over layers and runs: {np.median(allv):.3g} iterations, "
          f"middle half {np.percentile(allv, 25):.3g} to {np.percentile(allv, 75):.3g}")
    if a.out:
        json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
