"""How high does the success rate in a training log get by chance?

Table I of the NavRL paper gives the highest success rate during training. The training writes a row as soon as 1024
episodes have finished since the last row. After every evaluation all drones start again at the same moment. Most of
them then reach the time limit together, and a row that begins shortly before this moment contains few collisions.

This tool measures for a fixed policy how many episodes end in each iteration after such a restart, and how many of
them at the goal. From these counts it computes the rows that a training would have written, for a last row that ended
at a random moment before the restart, and reports the highest row over --evaluations restarts. The rows far from a
restart are left out; they vary much less. One JSON line per obstacle count is appended to --out.

python -m navrl_lab.tools.log_rows --checkpoint navrl_checkpoint.pt --name navrl_released --num_dyn_obstacles 60 --vertical_range 0 --out logs/log_rows.jsonl
python -m navrl_lab.tools.log_rows --report results/log_rows.jsonl    # only compute the rows from saved counts (CPU)
"""

import argparse
import json
import os

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, help="a checkpoint of this port or of NavRL")
parser.add_argument("--name", type=str, default="", help="name of the policy in the output (default: the checkpoint's path)")
parser.add_argument("--num_dyn_obstacles", type=str, default="60", help="comma-separated; rounded down to a multiple of 8, as in NavRL")
parser.add_argument("--vertical_range", type=float, default=4.5, help="NavRL's env_dyn.local_range[2]; 0: boxes stay on the ground")
parser.add_argument("--restarts", type=int, default=4, help="measured restarts")
parser.add_argument("--iterations", type=int, default=140, help="measured after each restart; an episode takes up to 69")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--frames_per_env", type=int, default=32, help="steps per iteration, as in the training")
parser.add_argument("--seed", type=int, default=0, help="for a policy's own map: the seed it was trained with")
parser.add_argument("--map_seed", type=int, default=None, help="seed of the map (pillars, obstacle origins); default: --seed")
parser.add_argument("--evaluations", type=str, default="1,10,36", help="report the highest row over this many restarts (NavRL's default training: 36)")
parser.add_argument("--out", type=str, default="logs/log_rows.jsonl")
parser.add_argument("--report", type=str, default="", help="read this file instead of measuring")
parser.add_argument("--device", type=str, default="cuda:0")
args, _ = parser.parse_known_args()


def measure(env, policy):
    """Per restart and iteration: finished episodes, episodes that ended at the goal. And the success rate of the first episodes."""
    import torch

    finished = torch.zeros(args.restarts, args.iterations, device=env.device, dtype=torch.long)
    reached = torch.zeros_like(finished)
    first_success = torch.zeros((), device=env.device, dtype=torch.long)
    with torch.no_grad():
        for r in range(args.restarts):
            obs = env.reset()[0]["policy"]
            first = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
            for i in range(args.iterations):
                for _ in range(args.frames_per_env):
                    obs_d, _, term, trunc, _ = env.step(policy.act(obs)[0])
                    done = term | trunc
                    goal = done & (env.done_stats["reach_goal"].squeeze(-1) > 0.5)
                    finished[r, i] += done.sum()
                    reached[r, i] += goal.sum()
                    first_success += (goal & first).sum()
                    first &= ~done
                    obs = obs_d["policy"]
    return finished.tolist(), reached.tolist(), first_success.item() / (args.restarts * env.num_envs)


def highest_rows(finished, reached, success, evaluations, trials=2000, n=1024):
    """The highest row after ``evaluations`` restarts, for ``trials`` made-up trainings."""
    rng = np.random.default_rng(0)
    finished, reached = np.array(finished), np.array(reached)
    pick = rng.integers(0, len(finished), (trials, evaluations))
    count = rng.integers(0, n, (trials, evaluations))  # episodes since the last row before the restart
    goal = rng.binomial(count, success)
    best = np.zeros((trials, evaluations))
    for i in range(finished.shape[1]):
        count, goal = count + finished[pick, i], goal + reached[pick, i]
        row = count >= n
        best[row] = np.maximum(best[row], goal[row] / count[row])
        count[row] = goal[row] = 0
    return best.max(1)


def report(rows):
    """One line per policy and setting, over all maps in rows."""
    groups = {}
    for r in rows:
        groups.setdefault((r["policy"], r["num_dyn_obstacles"], r["vertical_range"]), []).append(r)
    for (policy, n, vertical_range), rs in groups.items():
        finished, reached = sum((r["finished"] for r in rs), []), sum((r["reached"] for r in rs), [])
        success = float(np.mean([r["success"] for r in rs]))
        line = f"{policy}, {n} dynamic obstacles, vertical range {vertical_range:g}, {len(rs)} map(s), {len(finished)} restarts: success {100 * success:.1f}%; highest row"
        for e in map(int, args.evaluations.split(",")):
            lo, mid, hi = np.percentile(100 * highest_rows(finished, reached, success, e), (5, 50, 95))
            line += f" | {e} evaluations: {mid:.1f}% ({lo:.1f} to {hi:.1f})"
        print(line, flush=True)


def main():
    if args.report:
        with open(args.report) as f:
            return report([json.loads(x) for x in f])
    from isaaclab.app import launch_simulation

    from navrl_lab.env import NavRLEnv, NavRLEnvCfg

    counts = [int(x) for x in args.num_dyn_obstacles.split(",")]
    cfg = NavRLEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed, cfg.map_seed = args.seed, args.map_seed
    cfg.num_dyn_obstacles = counts[0]
    cfg.dyn_local_range = (*cfg.dyn_local_range[:2], args.vertical_range)
    cfg.sim.device = args.device
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with launch_simulation(cfg, {"device": args.device, "headless": True}):
        from navrl_lab.checkpoint import load_state_dict
        from navrl_lab.ppo import PPO

        env = NavRLEnv(cfg)
        policy = PPO(env.device)
        policy.load_state_dict(load_state_dict(args.checkpoint, env.device))
        policy.eval()
        for n in counts:
            env.set_num_dynamic_obstacles(n)
            finished, reached, success = measure(env, policy)
            row = {"policy": args.name or args.checkpoint, "map_seed": args.seed if args.map_seed is None else args.map_seed, "seed": args.seed,
                   "num_dyn_obstacles": n, "vertical_range": args.vertical_range, "success": success, "finished": finished, "reached": reached}
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            report([row])
        env.close()


if __name__ == "__main__":
    main()
