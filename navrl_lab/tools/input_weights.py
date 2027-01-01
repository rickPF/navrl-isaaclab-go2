"""Which inputs did a policy see during training? Size of the first-layer weights of the obstacle network, per input.

With Adam, the weights of an input that varies during training grow far beyond their initial size (0.9 here), while
the weights of an input that is always zero do not change. So the table shows what a checkpoint of unknown origin was
trained on. In NavRL's released policy, the vertical velocity of the obstacles is such an unused input.

python -m navrl_lab.tools.input_weights [--out results/input_weights.csv] navrl_released=PATH/TO/navrl_checkpoint.pt results/runs/*/checkpoint.pt
"""

import argparse
import csv
import os

from navrl_lab.checkpoint import load_state_dict

INPUTS = ("dir x", "dir y", "dir z", "dist xy", "dist z", "vel x", "vel y", "vel z", "width", "height")  # of one obstacle


def input_weights(state_dict):
    w = state_dict["feature_extractor.dyn.1.0.weight"]  # (128, 5 obstacles x 10 inputs)
    return w.pow(2).sum(0).reshape(5, 10).mean(0).sqrt().tolist()  # norm of each input's weights, rms over the obstacles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", help="PATH or NAME=PATH")
    parser.add_argument("--out", type=str, default="", help="also write the table to this CSV file")
    args = parser.parse_args()
    rows = []
    for c in args.checkpoints:
        name, path = c.split("=", 1) if "=" in c else (os.path.basename(os.path.dirname(c)) or c, c)
        rows.append((name, input_weights(load_state_dict(path))))
    print(f"{'':28s}" + "".join(f"{n:>9s}" for n in INPUTS))
    for name, sizes in rows:
        print(f"{name[-28:]:28s}" + "".join(f"{x:9.1f}" for x in sizes))
    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(("policy", *INPUTS))
            w.writerows((name, *(f"{x:.3f}" for x in sizes)) for name, sizes in rows)


if __name__ == "__main__":
    main()
