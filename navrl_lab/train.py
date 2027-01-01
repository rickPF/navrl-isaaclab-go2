"""Train NavRL (ported) on Isaac Lab 3.0.

Mirrors NavRL's training/scripts/train.py: SyncDataCollector with frames_per_batch = num_envs * 32,
PPO update per batch, training episode stats once num_envs episodes have finished, evaluation every
``--eval_interval`` iterations (also at iteration 0 unless --skip_eval_at_start), checkpoints every
``--save_interval``. The evaluation keeps only the stats of each env's first episode (see the memory
patch for the original NavRL), so it does not store the trajectory. By default it averages
``--eval_runs`` runs with fixed dynamic-obstacle start states and rotated layouts (navrl_lab/evaluation.py);
``--eval_navrl`` evaluates as NavRL does (one run, obstacles wherever training left them).

``--curriculum`` follows the paper's description (NavRL's scripts do not contain it): start with 60 dynamic
obstacles and add 20 whenever the success rate of the finished training episodes exceeds 80%.

Example:
  python -m navrl_lab.train --num_envs 1024 --max_iterations 3000
"""

import argparse
import json
import os
import time

from isaaclab.app import launch_simulation

parser = argparse.ArgumentParser(description="NavRL on Isaac Lab 3.0")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--num_obstacles", type=int, default=350)
parser.add_argument("--num_dyn_obstacles", type=int, default=80)
parser.add_argument("--obstacle_speed", type=float, default=1.0, help="factor on NavRL's obstacle speeds of 0.5-1.5 m/s")
parser.add_argument("--vertical_range", type=float, default=4.5, help="NavRL's env_dyn.local_range[2]; 0: boxes stay on the ground")
parser.add_argument("--curriculum", type=str, default="", help="numbers of dynamic obstacles to go through, e.g. 60,80,100,120 "
                    "(overrides --num_dyn_obstacles); move on when the success rate exceeds --curriculum_success")
parser.add_argument("--curriculum_success", type=float, default=0.8)
parser.add_argument("--max_iterations", type=int, default=1000)
parser.add_argument("--frames_per_env", type=int, default=32, help="training_frame_num")
parser.add_argument("--eval_interval", type=int, default=1000)
parser.add_argument("--skip_eval_at_start", action="store_true")
parser.add_argument("--eval_runs", type=int, default=4, help="runs per evaluation (fixed obstacle state, layout i % 4)")
parser.add_argument("--eval_obstacle_seed", type=int, default=1234)
parser.add_argument("--eval_navrl", action="store_true", help="NavRL's evaluation: one run, obstacles not reset")
parser.add_argument("--save_interval", type=int, default=1000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--map_seed", type=int, default=None, help="seed of the map (pillars, obstacle origins); default: --seed")
parser.add_argument("--log_dir", type=str, default="logs/navrl")
parser.add_argument("--resume", action="store_true", help="go on from LOG_DIR/state.pt (written with every checkpoint) if it exists")
parser.add_argument("--max_steps", type=int, default=2200, help="max_episode_length")
parser.add_argument("--device", type=str, default="cuda:0")
# add_launcher_args() is not used: with the Isaac Sim pip package installed it bootstraps Kit just to
# list Kit options, and this task runs kitless (Newton physics, no renderer).
args, _ = parser.parse_known_args()
LAUNCH_ARGS = {"device": args.device, "headless": True}

import torch  # noqa: E402


def gpu_memory_info(device):
    gib = 1024**3
    free, total = torch.cuda.mem_get_info(device)
    info = {
        "mem/device_used_gib": (total - free) / gib,
        "mem/torch_allocated_gib": torch.cuda.memory_allocated(device) / gib,
        "mem/torch_reserved_gib": torch.cuda.memory_reserved(device) / gib,
        "mem/torch_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / gib,
    }
    torch.cuda.reset_peak_memory_stats(device)
    return info


@torch.no_grad()
def evaluate_navrl(env, policy, seed):
    """NavRL evaluate(): eval layout, deterministic (mean) actions, stats of the first episode of each env."""
    env.training = False
    torch.manual_seed(seed)
    obs = env.reset()[0]["policy"]
    first, recorded = None, None
    for _ in range(env.cfg.max_steps):
        action, *_ = policy.act(obs, deterministic=True)
        obs_d, _, term, trunc, _ = env.step(action)
        done = term | trunc
        stats = env.done_stats
        if first is None:
            first = {k: v.clone() for k, v in stats.items()}
            recorded = done.clone()
        else:
            new = done & ~recorded
            if new.any():
                for k in first:
                    first[k][new] = stats[k][new]
                recorded |= new
        obs = obs_d["policy"]
        if bool(recorded.all()):
            break
    env.training = True
    env.reset()
    return {"eval/stats." + k: v.float().mean().item() for k, v in first.items()}


def save(log_dir, policy, it, **progress):
    """A checkpoint of the policy, and state.pt with everything needed to go on training after an interruption."""
    torch.save(policy.state_dict(), os.path.join(log_dir, f"checkpoint_{it}.pt"))
    state = {"policy": policy.state_dict(), "optim": [o.state_dict() for o in policy.optimizers], "next_iter": it + 1,
             "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(policy.device), **progress}
    path = os.path.join(log_dir, "state.pt")
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_progress(log_dir):
    """Read state.pt and drop the log lines written after it."""
    state = torch.load(os.path.join(log_dir, "state.pt"), map_location="cpu", weights_only=True)
    path = os.path.join(log_dir, "log.jsonl")
    with open(path) as f:
        lines = [x for x in f if x.endswith("\n") and json.loads(x)["iter"] < state["next_iter"]]
    with open(path + ".tmp", "w") as f:
        f.writelines(lines)
    os.replace(path + ".tmp", path)
    return state


def main():
    from navrl_lab.env import NavRLEnv, NavRLEnvCfg
    from navrl_lab.evaluation import Evaluator
    from navrl_lab.ppo import PPO

    cfg = NavRLEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.map_seed = args.map_seed
    cfg.max_steps = args.max_steps
    stages = [int(x) for x in args.curriculum.split(",")] if args.curriculum else [args.num_dyn_obstacles]
    resumed = load_progress(args.log_dir) if args.resume and os.path.exists(os.path.join(args.log_dir, "state.pt")) else None
    if resumed:
        stages = resumed["stages"]
    cfg.num_dyn_obstacles = stages.pop(0)
    cfg.dyn_local_range = (*cfg.dyn_local_range[:2], args.vertical_range)
    cfg.dyn_vel_range = tuple(args.obstacle_speed * v for v in cfg.dyn_vel_range)
    cfg.scene.terrain.terrain_generator.sub_terrains["obstacles"].num_obstacles = args.num_obstacles
    if args.device:
        cfg.sim.device = args.device

    os.makedirs(args.log_dir, exist_ok=True)
    log_f = open(os.path.join(args.log_dir, "log.jsonl"), "a")

    with launch_simulation(cfg, LAUNCH_ARGS):
        env = NavRLEnv(cfg)
        dev = env.device
        policy = PPO(dev)
        n, T = env.num_envs, args.frames_per_env
        print(f"[NavRL] envs={n} frames/batch={n * T} device={dev}", flush=True)
        print("[NavRL] after env+policy:", gpu_memory_info(dev), flush=True)

        def make_evaluate():
            if args.eval_navrl:
                return lambda p: evaluate_navrl(env, p, args.seed)
            return Evaluator(env, runs=args.eval_runs, seed=args.seed, obstacle_seed=args.eval_obstacle_seed)

        evaluate = make_evaluate()

        obs = env.reset()[0]["policy"]
        buf = {
            "obs": torch.zeros(n, T, obs.shape[1], device=dev),
            "a_n": torch.zeros(n, T, 3, device=dev),
            "logp": torch.zeros(n, T, device=dev),
            "value": torch.zeros(n, T, 1, device=dev),
            "reward": torch.zeros(n, T, 1, device=dev),
            "terminated": torch.zeros(n, T, 1, dtype=torch.bool, device=dev),
            "next_value": torch.zeros(n, T, 1, device=dev),
        }
        ep_stats = {k: [] for k in env.stats}
        ep_count = 0
        first_iter, frames, wall = 0, 0, 0.0
        if resumed:
            policy.load_state_dict(resumed["policy"])
            for o, s in zip(policy.optimizers, resumed["optim"]):
                o.load_state_dict(s)
            torch.set_rng_state(resumed["rng"])
            torch.cuda.set_rng_state(resumed["cuda_rng"], dev)
            first_iter, frames, wall = resumed["next_iter"], resumed["frames"], resumed["wall_s"]
            print(f"[NavRL] resumed at iter {first_iter} with {env.cfg.num_dyn_obstacles} dynamic obstacles", flush=True)
        t_start = time.time() - wall
        for it in range(first_iter, args.max_iterations):
            t0 = time.time()
            for t in range(T):
                action, a_n, logp, value = policy.act(obs)
                obs_d, _, term, trunc, _ = env.step(action)
                buf["obs"][:, t] = obs
                buf["a_n"][:, t] = a_n
                buf["logp"][:, t] = logp
                buf["value"][:, t] = value
                buf["reward"][:, t] = env.reward
                buf["terminated"][:, t] = env.terminated
                buf["next_value"][:, t] = policy.value(env.next_obs)
                done = term | trunc
                if done.any():
                    for k, v in env.done_stats.items():
                        ep_stats[k].append(v[done])
                    ep_count += int(done.sum())
                obs = obs_d["policy"]
            frames += n * T
            t_collect = time.time() - t0
            info = {"iter": it, "env_frames": frames, "num_dyn": env.cfg.num_dyn_obstacles, "rollout_fps": n * T / t_collect}
            t1 = time.time()
            info.update(policy.train_step(buf))
            info["train_time_s"] = time.time() - t1
            if ep_count >= n:
                for k, v in ep_stats.items():
                    info["train/stats." + k] = torch.cat(v).float().mean().item()
                ep_stats = {k: [] for k in env.stats}
                ep_count = 0
            if it % args.eval_interval == 0 and (it > 0 or not args.skip_eval_at_start):
                te = time.time()
                info.update(evaluate(policy))
                info["eval_time_s"] = time.time() - te
                torch.cuda.empty_cache()
                obs = env.reset()[0]["policy"]
            success = info.get("train/stats.reach_goal")  # only logged once enough episodes have finished
            next_stage = bool(stages) and success is not None and success > args.curriculum_success
            if next_stage:
                # keep the drones flying: a reset would line up the ends of their episodes (see docs/results.md)
                env.set_num_dynamic_obstacles(stages.pop(0))
                print(f"[NavRL] iter {it}: success {success:.3f}, now {env.cfg.num_dyn_obstacles} dynamic obstacles", flush=True)
                evaluate = make_evaluate()
                obs = env._get_observations()["policy"]
            info.update(gpu_memory_info(dev))
            info["wall_s"] = time.time() - t_start
            log_f.write(json.dumps(info) + "\n")
            log_f.flush()
            if it % 10 == 0 or "eval/stats.reach_goal" in info:
                keys = ["iter", "rollout_fps", "train/stats.return", "train/stats.reach_goal", "train/stats.collision",
                        "eval/stats.reach_goal", "mem/device_used_gib", "mem/torch_peak_allocated_gib"]
                print(" ".join(f"{k}={info[k]:.3g}" if isinstance(info[k], float) else f"{k}={info[k]}" for k in keys if k in info), flush=True)
            if it % args.save_interval == 0 or it == args.max_iterations - 1 or next_stage:
                save(args.log_dir, policy, it, frames=frames, wall_s=info["wall_s"], stages=[env.cfg.num_dyn_obstacles, *stages])
        log_f.close()
        env.close()


if __name__ == "__main__":
    main()
