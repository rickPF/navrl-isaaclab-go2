"""Compare the returns a policy collects here with what its checkpoint says about the returns during its training.

A checkpoint contains two such things: the critic, which predicts the return from an observation, and the mean and
standard deviation of the returns at the end of training (kept by the value normalizer). If NavRL's released checkpoint
agrees with the returns that its policy collects here, the two environments are alike in what the return depends on:
the drone's response, the obstacles around it and the reward. The policies trained here are the reference.

For each number of dynamic obstacles: run the policy as in training (stochastic actions, training layout), let the
episodes spread out for --burn_in steps, then compare V(s_t) with the discounted return G_t from the same step on.
G_t is summed as in the PPO update: it stops at a collision and continues with V at a time-out. The last --tail steps
only serve as future rewards of the earlier ones (0.99^500 = 0.7%).

With --vary, one setting of the environment at a time is changed instead. The critic should predict best at the
settings it was trained with, so this tells which settings a checkpoint of unknown origin expects.

scripts/measure_critic.sh runs the checks of docs/results.md. Example:
python -m navrl_lab.tools.critic_check --checkpoint navrl_checkpoint.pt --num_dyn_obstacles 80 --vary vertical_range=0,4.5 --out logs/critic.jsonl
"""

import argparse
import json
import os

from isaaclab.app import launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--name", type=str, default="", help="name of the policy in the output (default: the checkpoint's path)")
parser.add_argument("--num_dyn_obstacles", type=str, default="0,60,80,100,120")
parser.add_argument("--vary", action="append", default=[], metavar="NAME=V1,V2,...", help="action_limit [m/s], velocity_gain (factor on "
                    "the controller's velocity gain), obstacle_speed, obstacle_width, obstacle_range (factors), vertical_range [m] (NavRL: 4.5; 0: boxes stay on the ground), reward_to_centre, relative_velocity, lidar_goal_frame (0/1)")
parser.add_argument("--vertical_range", type=float, default=4.5, help="NavRL's env_dyn.local_range[2] in all measurements; 0: boxes stay on the ground")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--burn_in", type=int, default=2200)
parser.add_argument("--steps", type=int, default=1500)
parser.add_argument("--tail", type=int, default=500)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--map_seed", type=int, default=None, help="seed of the map (pillars, obstacle origins); default: --seed")
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--device", type=str, default="cuda:0")
args, _ = parser.parse_known_args()

import torch  # noqa: E402

GAMMA = 0.99


def set_variation(env, policy, name=None, x=None):
    """Put every setting back to NavRL's value, then change one."""
    if not hasattr(env, "_defaults"):
        env._defaults = (env.vel_gain.clone(), env.cfg.dyn_vel_range, env.cfg.dyn_local_range, type(env)._ray_dirs_w)
    gain, speed, local_range, ray_dirs = env._defaults
    policy.action_limit = 2.0
    env.vel_gain, env.cfg.dyn_vel_range, env.cfg.dyn_local_range = gain.clone(), speed, local_range
    env.relative_velocity = env.reward_to_centre = False
    env._ray_dirs_w = lambda quat: ray_dirs(env, quat)
    if name == "action_limit":
        policy.action_limit = x
    elif name == "velocity_gain":
        env.vel_gain = gain * x
    elif name == "obstacle_speed":
        env.cfg.dyn_vel_range = tuple(v * x for v in speed)
    elif name == "obstacle_range":
        env.cfg.dyn_local_range = tuple(v * x for v in local_range)
    elif name == "obstacle_width":  # the width class in the observation stays the same
        env.dyn_obs_size[:, :2] *= x
        env.dyn_obs_width_res *= x
    elif name == "vertical_range":
        env.cfg.dyn_local_range = (*local_range[:2], x)
    elif name in ("relative_velocity", "reward_to_centre"):
        setattr(env, name, bool(x))
    elif name == "lidar_goal_frame" and x:  # scan aligned with the goal direction (as in NavRL's ROS nodes), not the drone's yaw

        def goal_frame(quat):
            half = torch.atan2(env.target_dir[:, 0, 1], env.target_dir[:, 0, 0]) / 2
            z = torch.zeros_like(half)
            return ray_dirs(env, torch.stack([z, z, torch.sin(half), torch.cos(half)], -1))

        env._ray_dirs_w = goal_frame
    elif name not in (None, "lidar_goal_frame"):
        raise ValueError(name)


def seen(env, obs):
    """The observation as the policy gets it (changed only for relative_velocity)."""
    if not env.relative_velocity:
        return obs
    obs = obs.clone()
    dyn = obs[:, -50:].reshape(-1, 5, 10)  # per obstacle: direction 3, distance 2, velocity 3, size 2
    dyn[..., 5:8] -= obs[:, None, 5:8] * (dyn[..., 3:4] > 0)  # minus the drone's velocity, obstacles in range only
    obs[:, -50:] = dyn.reshape(-1, 50)
    return obs


def reward(env):
    """The reward of the last step. With reward_to_centre, the safety term for dynamic obstacles uses the distance to
    the obstacle's centre, as in the paper (Eq. 10), instead of the distance to its surface, as in NavRL's code."""
    if not env.reward_to_centre:
        return env.reward.squeeze(-1)
    dyn = env.next_obs[:, -50:].reshape(-1, 5, 10)
    d = dyn[..., 3:5].norm(dim=-1)
    half_width = (dyn[..., 8] + 1) * env.dyn_obs_width_res / 2
    log = lambda x: torch.log(x.clamp(min=1e-6, max=env.cfg.lidar_range))  # noqa: E731
    change = (log(d) - log(d - half_width)) * (dyn[..., 3] > 0)  # obstacles in range only
    return env.reward.squeeze(-1) + change.mean(-1)


@torch.no_grad()
def measure(env, policy):
    obs = env.reset()[0]["policy"]
    for _ in range(args.burn_in):
        obs = env.step(policy.act(seen(env, obs))[0])[0]["policy"]
    n, T = env.num_envs, args.steps
    V, R, NV = (torch.zeros(T, n, device=env.device) for _ in range(3))
    term, trunc = (torch.zeros(T, n, dtype=torch.bool, device=env.device) for _ in range(2))
    denorm = policy.value_norm.denormalize
    for t in range(T):
        action, _, _, value = policy.act(seen(env, obs))
        obs = env.step(action)[0]["policy"]
        V[t] = denorm(value).squeeze(-1)
        R[t], term[t], trunc[t] = reward(env), env.terminated.squeeze(-1), env.truncated.squeeze(-1)
        NV[t] = denorm(policy.value(seen(env, env.next_obs))).squeeze(-1)
    G = torch.zeros_like(V)
    g = NV[-1]
    for t in reversed(range(T)):
        g = torch.where(trunc[t], NV[t], g)  # after a time-out the return goes on with V, as in the PPO update
        g = R[t] + GAMMA * torch.where(term[t], torch.zeros_like(g), g)
        G[t] = g
    # The returns as the PPO update computes them (GAE over 32 steps). A checkpoint's value normalizer holds their mean
    # and standard deviation from the last few hundred iterations of its training, so the two can be compared.
    w = T // 32
    batch = [x[: w * 32].T.reshape(n * w, 32, 1) for x in (R, term, V, NV)]
    ppo_return = policy.gae(*batch)[1]
    trained_mean, trained_var = policy.value_norm.running_mean_var()
    V, G = V[: T - args.tail].flatten(), G[: T - args.tail].flatten()
    return {
        "ppo_return_mean": ppo_return.mean().item(),
        "ppo_return_std": ppo_return.std().item(),
        "checkpoint_return_mean": trained_mean.item(),
        "checkpoint_return_std": trained_var.sqrt().item(),
        "mean_return": G.mean().item(),
        "std_return": G.std().item(),
        "mean_value": V.mean().item(),
        "bias": (V - G).mean().item(),
        "explained_var": (1 - (G - V).var() / G.var()).item(),
        "corr": torch.corrcoef(torch.stack([V, G]))[0, 1].item(),
        "collisions_per_1000_steps": 1000 * term.float().mean().item(),
    }


def main():
    from navrl_lab.checkpoint import load_state_dict
    from navrl_lab.env import NavRLEnv, NavRLEnvCfg
    from navrl_lab.ppo import PPO

    counts = [int(x) for x in args.num_dyn_obstacles.split(",")]
    cfg = NavRLEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.map_seed = args.map_seed
    cfg.num_dyn_obstacles = counts[0]
    cfg.dyn_local_range = (*cfg.dyn_local_range[:2], args.vertical_range)
    cfg.sim.device = args.device
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with launch_simulation(cfg, {"device": args.device, "headless": True}), open(args.out, "a") as f:
        env = NavRLEnv(cfg)
        policy = PPO(env.device)
        policy.load_state_dict(load_state_dict(args.checkpoint, env.device))
        policy.eval()
        variations = [(k, float(x)) for v in args.vary for k, xs in [v.split("=")] for x in xs.split(",")] or [(None, None)]
        for n, (name, x) in ((n, v) for n in counts for v in variations):
            env.set_num_dynamic_obstacles(n)
            set_variation(env, policy, name, x)
            row = {"policy": args.name or args.checkpoint, "seed": args.seed, "map_seed": args.seed if args.map_seed is None else args.map_seed, "num_dyn_obstacles": n,
                   "vertical_range": args.vertical_range, "varied": name, "value": x, **measure(env, policy)}
            f.write(json.dumps(row) + "\n")
            f.flush()
            what = f"dyn={n}" + (f" {name}={x:g}" if name else "")
            print(f"{what}: collisions/1000 steps {row['collisions_per_1000_steps']:.2f}, mean return {row['mean_return']:.1f} (std {row['std_return']:.1f}), mean value {row['mean_value']:.1f}, "
                  f"bias {row['bias']:+.1f}, explained variance {row['explained_var']:.3f}, corr {row['corr']:.3f}; PPO returns here {row['ppo_return_mean']:.1f} (std {row['ppo_return_std']:.1f}), "
                  f"at the end of training {row['checkpoint_return_mean']:.1f} (std {row['checkpoint_return_std']:.1f})", flush=True)
        env.close()


if __name__ == "__main__":
    main()
