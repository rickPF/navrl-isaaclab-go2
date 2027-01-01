"""Evaluation with fixed conditions, so that evaluations of different checkpoints can be compared.

NavRL's evaluate() runs once on its eval layout (a line of starts at y=24, goals at y=-24) from wherever
training left the dynamic obstacles. Two things make that a noisy measure (docs/results.md, "Noise of the evaluation"):
  - the obstacle start state differs at every evaluation, and the outcome of the same policy changes a lot
    with it;
  - neighbouring drones on the start line are only a few cm apart and mostly share their outcome, so one
    run is worth only a few dozen independent trials.
This evaluator therefore
  - draws ``runs`` dynamic-obstacle start states once (from their own RNG seed) and restores them before
    each run, so every evaluation sees the same obstacles;
  - rotates the layout by 90 deg for each run (run i uses layout i % 4), so the runs cross different parts
    of the map;
  - averages the stats of the first episode of each drone over the runs;
  - puts the training obstacle state and the RNG state back afterwards, so evaluating does not change the
    course of training.
"""

import torch

DYN = ("dyn_obs_pos", "dyn_obs_goal", "dyn_obs_vel")


def _snapshot(env):
    return {k: getattr(env, k).clone() for k in DYN}, env.dyn_obs_step_count


def _restore(env, snap):
    t, c = snap
    for k, v in t.items():
        getattr(env, k).copy_(v)
    env.dyn_obs_step_count = c


class Evaluator:
    def __init__(self, env, runs=4, seed=0, obstacle_seed=1234, state_gap=1000):
        """runs: number of runs averaged per evaluation (each with its own obstacle state and layout i % 4).
        seed: RNG seed set before each run. obstacle_seed, state_gap: the obstacle start states are taken
        every state_gap obstacle steps from the obstacles' initial state, with the RNG seeded by obstacle_seed."""
        self.env, self.runs, self.seed = env, runs, seed
        self.states = []
        train_state = _snapshot(env)
        # start from the obstacles' initial state (as built by the env), so the states depend only on the map
        # and obstacle_seed, not on how far training has moved the obstacles when the evaluator is made
        env.dyn_obs_pos.copy_(env.dyn_obs_origin)
        env.dyn_obs_goal.zero_()
        env.dyn_obs_vel.zero_()
        env.dyn_obs_step_count = 0
        with torch.random.fork_rng(devices=[env.device]):
            torch.manual_seed(obstacle_seed)
            for _ in range(runs):
                for _ in range(state_gap):
                    env._move_dynamic_obstacles()
                self.states.append(_snapshot(env))
        _restore(env, train_state)

    @torch.no_grad()
    def run(self, policy, i):
        """One run: obstacle state i, layout i % 4, mean actions. Returns the first-episode stats of each drone."""
        env = self.env
        env.training = False
        env.eval_layout = i % 4
        _restore(env, self.states[i])
        torch.manual_seed(self.seed)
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
        return first

    def __call__(self, policy):
        """Mean over the runs of the first-episode stats (``eval/stats.<k>``) plus the reach rate of each run
        (``eval/runs.reach_goal``). The env is left in training mode, to be reset by the caller."""
        env = self.env
        train_state = _snapshot(env)
        with torch.random.fork_rng(devices=[env.device]):
            per_run = [self.run(policy, i) for i in range(self.runs)]
        _restore(env, train_state)
        env.training = True
        env.eval_layout = 0
        info = {"eval/stats." + k: sum(r[k].float().mean().item() for r in per_run) / self.runs for k in per_run[0]}
        info["eval/runs.reach_goal"] = [r["reach_goal"].float().mean().item() for r in per_run]
        return info
