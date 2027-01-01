"""Why does the evaluation success rate swing so much between consecutive evaluations?

Re-runs NavRL's evaluation (eval layout, mean actions, first episode of each drone) on a grid of
  checkpoints x dynamic-obstacle start states,
plus repeats of identical runs, and stores the per-drone outcome of every run. The dynamic obstacles are
not reset by the evaluation (in NavRL nor here), so during training each evaluation starts from wherever
training left them; here the start states are fixed snapshots so their effect can be separated from the
effect of the policy.

python -m navrl_lab.tools.eval_study --log_dir logs/NAME --out logs/eval_study/result.npz
"""

import argparse
import os

from isaaclab.app import launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--log_dir", type=str, required=True)
parser.add_argument("--checkpoints", type=str, default="32000,32500,33000,33500,34000,34500,35000,35500,36000,36500,36621")
parser.add_argument("--states", type=int, default=5, help="number of dynamic-obstacle start states")
parser.add_argument("--state_gap", type=int, default=1000, help="obstacle steps between the start states")
parser.add_argument("--repeats", type=int, default=3, help="extra identical runs (last checkpoint, state 0)")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--map_seed", type=int, default=None, help="seed of the map (pillars, obstacle origins); default: --seed")
parser.add_argument("--out", type=str, default="logs/eval_study/result.npz")
parser.add_argument("--device", type=str, default="cuda:0")
args, _ = parser.parse_known_args()

import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

DYN = ["dyn_obs_pos", "dyn_obs_goal", "dyn_obs_vel"]


def snapshot(env):
    return {k: getattr(env, k).clone() for k in DYN}, env.dyn_obs_step_count


def restore(env, snap):
    t, c = snap
    for k, v in t.items():
        getattr(env, k).copy_(v)
    env.dyn_obs_step_count = c


@torch.no_grad()
def evaluate(env, policy, snap):
    """Same as train.evaluate, from a given obstacle state. Returns per-drone outcome (0 other, 1 reached, 2 collision)
    and the step at which the first episode ended."""
    env.training = False
    restore(env, snap)
    torch.manual_seed(args.seed)
    obs = env.reset()[0]["policy"]
    n = env.num_envs
    outcome = torch.full((n,), -1, dtype=torch.long, device=env.device)
    end = torch.full((n,), env.cfg.max_steps, dtype=torch.long, device=env.device)
    for step in range(env.cfg.max_steps):
        action, *_ = policy.act(obs, deterministic=True)
        obs_d, _, term, trunc, _ = env.step(action)
        new = (term | trunc) & (outcome < 0)
        if new.any():
            s = env.done_stats
            o = torch.zeros(n, dtype=torch.long, device=env.device)
            o[s["reach_goal"].squeeze(-1) > 0.5] = 1
            o[s["collision"].squeeze(-1) > 0.5] = 2
            outcome[new] = o[new]
            end[new] = step
        obs = obs_d["policy"]
        if bool((outcome >= 0).all()):
            break
    return outcome.cpu().numpy(), end.cpu().numpy()


def main():
    from navrl_lab.env import NavRLEnv, NavRLEnvCfg
    from navrl_lab.checkpoint import load_state_dict
    from navrl_lab.ppo import PPO

    cfg = NavRLEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.map_seed = args.map_seed
    cfg.sim.device = args.device
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with launch_simulation(cfg, {"device": args.device, "headless": True}):
        env = NavRLEnv(cfg)
        dev = env.device
        # obstacle start states: the initial one, then every `state_gap` obstacle steps (as if training had moved them)
        torch.manual_seed(1234)
        states = []
        for _ in range(args.states):
            states.append(snapshot(env))
            for _ in range(args.state_gap):
                env._move_dynamic_obstacles()
        ckpts = [int(c) for c in args.checkpoints.split(",")]
        policies = {}
        for c in ckpts:
            p = PPO(dev)
            p.load_state_dict(load_state_dict(os.path.join(args.log_dir, f"checkpoint_{c}.pt"), dev))
            p.eval()
            policies[c] = p

        runs = []  # (checkpoint, state, repeat, outcome[n], end[n])
        t0 = time.time()
        for c in ckpts:
            for s in range(args.states):
                o, e = evaluate(env, policies[c], states[s])
                runs.append((c, s, 0, o, e))
                print(f"ckpt {c} state {s}: reach {np.mean(o == 1):.3f} coll {np.mean(o == 2):.3f} ({time.time() - t0:.0f}s)", flush=True)
        for r in range(1, args.repeats + 1):
            o, e = evaluate(env, policies[ckpts[-1]], states[0])
            runs.append((ckpts[-1], 0, r, o, e))
            print(f"repeat {r}: ckpt {ckpts[-1]} state 0: reach {np.mean(o == 1):.3f}", flush=True)
        np.savez_compressed(args.out, ckpt=np.array([r[0] for r in runs], np.int32), state=np.array([r[1] for r in runs], np.int8),
                            repeat=np.array([r[2] for r in runs], np.int8), outcome=np.stack([r[3] for r in runs]).astype(np.int8),
                            end=np.stack([r[4] for r in runs]).astype(np.int16))
        print("saved", args.out, flush=True)
        env.close()


if __name__ == "__main__":
    main()
