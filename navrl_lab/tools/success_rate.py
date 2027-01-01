"""Measure a policy's success rate the way training logs it (train/stats.reach_goal), for chosen numbers of dynamic
obstacles. This is the kind of number in Table I of the NavRL paper ("highest navigation success rates during
training"), unlike the evaluation in train.py (every drone crosses the whole map, mean actions).

Start and goal are each on a random side of the map, actions are sampled unless --deterministic, and a drone starts
again as soon as its episode ends. Episodes that end in the first --burn_in steps are not counted: all drones start
together, so the first episodes are not a steady-state sample. Each episode's start-goal distance is kept, because
success depends strongly on it. One JSON line per obstacle count is appended to --out.

python -m navrl_lab.tools.success_rate --checkpoint results/runs/seed0_dyn80/checkpoint.pt --num_dyn_obstacles 0,60,80,100,120 --out logs/success.jsonl
"""

import argparse
import json
import os

from isaaclab.app import launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True, help="a checkpoint of this port or of NavRL")
parser.add_argument("--name", type=str, default="", help="name of the policy in the output (default: the checkpoint's path)")
parser.add_argument("--num_dyn_obstacles", type=str, default="80", help="comma-separated; rounded down to a multiple of 8, as in NavRL")
parser.add_argument("--obstacle_speed", type=str, default="1", help="comma-separated factors on NavRL's obstacle speeds of 0.5-1.5 m/s")
parser.add_argument("--vertical_range", type=float, default=4.5, help="NavRL's env_dyn.local_range[2]; 0: boxes stay on the ground")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--burn_in", type=int, default=2200)
parser.add_argument("--steps", type=int, default=8800, help="steps after the burn-in")
parser.add_argument("--deterministic", action="store_true", help="mean actions")
parser.add_argument("--seed", type=int, default=0, help="for a policy's own map: the seed it was trained with")
parser.add_argument("--map_seed", type=int, default=None, help="seed of the map (pillars, obstacle origins); default: --seed")
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--device", type=str, default="cuda:0")
args, _ = parser.parse_known_args()

import torch  # noqa: E402

DISTANCES = (0, 24, 48, 60, 100)  # [m], bands of the start-goal distance


@torch.no_grad()
def measure(env, policy):
    obs = env.reset()[0]["policy"]
    rec = {k: [] for k in ("reach_goal", "collision", "truncated", "episode_len", "dist")}
    for step in range(args.burn_in + args.steps):
        dist = env.target_dir[:, 0].norm(dim=-1).clone()  # start-goal distance of the current episode
        obs_d, _, term, trunc, _ = env.step(policy.act(obs, deterministic=args.deterministic)[0])
        done = term | trunc
        if step >= args.burn_in and done.any():
            for k in ("reach_goal", "collision", "truncated", "episode_len"):
                rec[k].append(env.done_stats[k].squeeze(-1)[done])
            rec["dist"].append(dist[done])
        obs = obs_d["policy"]
    r = {k: torch.cat(v) for k, v in rec.items()}
    reach, coll = r["reach_goal"] > 0.5, r["collision"] > 0.5
    bands = {}
    for lo, hi in zip(DISTANCES[:-1], DISTANCES[1:]):
        m = (r["dist"] >= lo) & (r["dist"] < hi)
        bands[f"{lo}-{hi}"] = {"episodes": int(m.sum()), "success": reach[m].float().mean().item() if m.any() else None}
    return {
        "episodes": len(reach),
        "success": reach.float().mean().item(),
        "collision": coll.float().mean().item(),
        "timeout": ((r["truncated"] > 0.5) & ~reach & ~coll).float().mean().item(),  # flew 2200 steps, not at the goal
        "episode_len": r["episode_len"].mean().item(),
        "by_distance": bands,
    }


def main():
    from navrl_lab.checkpoint import load_state_dict
    from navrl_lab.env import NavRLEnv, NavRLEnvCfg
    from navrl_lab.ppo import PPO

    counts = [int(x) for x in args.num_dyn_obstacles.split(",")]
    cfg = NavRLEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed, cfg.map_seed = args.seed, args.map_seed
    cfg.num_dyn_obstacles = counts[0]
    cfg.dyn_local_range = (*cfg.dyn_local_range[:2], args.vertical_range)
    cfg.sim.device = args.device
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with launch_simulation(cfg, {"device": args.device, "headless": True}):
        env = NavRLEnv(cfg)
        policy = PPO(env.device)
        policy.load_state_dict(load_state_dict(args.checkpoint, env.device))
        policy.eval()
        speed = env.cfg.dyn_vel_range
        for n, factor in ((n, float(x)) for n in counts for x in args.obstacle_speed.split(",")):
            env.cfg.dyn_vel_range = tuple(factor * v for v in speed)
            env.set_num_dynamic_obstacles(n)
            row = {"policy": args.name or args.checkpoint, "map_seed": args.seed if args.map_seed is None else args.map_seed,
                   "seed": args.seed, "num_dyn_obstacles": n, "obstacle_speed": factor, "vertical_range": args.vertical_range, "deterministic": args.deterministic, **measure(env, policy)}
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{row['policy']}, map {row['map_seed']}, {n} dynamic obstacles, speed x{factor:g}, vertical range {args.vertical_range:g}: {row['episodes']} episodes, success {100 * row['success']:.1f}%, "
                  f"collision {100 * row['collision']:.1f}%, time-out {100 * row['timeout']:.1f}%", flush=True)
        env.close()


if __name__ == "__main__":
    main()
