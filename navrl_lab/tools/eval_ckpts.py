"""Evaluate saved checkpoints with the fixed-condition evaluator (navrl_lab/evaluation.py).

Each obstacle seed gives an independent evaluator (its own obstacle start states). Comparing the results of
two seeds on the same checkpoints shows how much an evaluation still moves by chance. Writes one JSON line
per (checkpoint, obstacle seed) with the reach rate of every run.

python -m navrl_lab.tools.eval_ckpts --log_dir logs/NAME --obstacle_seeds 1234,5678 --runs 8 --out logs/eval_ckpts.jsonl
"""

import argparse
import json
import os

from isaaclab.app import launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--log_dir", type=str, required=True)
parser.add_argument("--checkpoints", type=str, default="32000,32500,33000,33500,34000,34500,35000,35500,36000,36500,36621")
parser.add_argument("--obstacle_seeds", type=str, default="1234,5678")
parser.add_argument("--runs", type=int, default=8)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--map_seed", type=int, default=None, help="seed of the map (pillars, obstacle origins); default: --seed")
parser.add_argument("--out", type=str, default="logs/eval_ckpts.jsonl")
parser.add_argument("--device", type=str, default="cuda:0")
args, _ = parser.parse_known_args()

import time  # noqa: E402

import torch  # noqa: E402


def main():
    from navrl_lab.env import NavRLEnv, NavRLEnvCfg
    from navrl_lab.evaluation import Evaluator
    from navrl_lab.checkpoint import load_state_dict
    from navrl_lab.ppo import PPO

    cfg = NavRLEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.map_seed = args.map_seed
    cfg.sim.device = args.device
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with launch_simulation(cfg, {"device": args.device, "headless": True}), open(args.out, "a") as f:
        env = NavRLEnv(cfg)
        dev = env.device
        evaluators = {s: Evaluator(env, runs=args.runs, seed=args.seed, obstacle_seed=s)
                      for s in (int(x) for x in args.obstacle_seeds.split(","))}
        t0 = time.time()
        for c in (int(x) for x in args.checkpoints.split(",")):
            p = PPO(dev)
            p.load_state_dict(load_state_dict(os.path.join(args.log_dir, f"checkpoint_{c}.pt"), dev))
            p.eval()
            for s, ev in evaluators.items():
                info = ev(p)
                row = {"ckpt": c, "obstacle_seed": s, "reach": info["eval/runs.reach_goal"],
                       "collision": info["eval/stats.collision"], "time_s": time.time() - t0}
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"ckpt {c} seed {s}: mean reach {info['eval/stats.reach_goal']:.3f} runs "
                      + " ".join(f"{r:.2f}" for r in row["reach"]) + f" ({row['time_s']:.0f}s)", flush=True)
        env.close()


if __name__ == "__main__":
    main()
