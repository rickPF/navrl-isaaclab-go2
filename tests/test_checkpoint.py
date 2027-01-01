"""Check navrl_lab's policy and checkpoint conversion against NavRL's own code (no Isaac Sim / Isaac Lab needed).

NavRL's policy (quick-demos/ppo.py, torchrl 0.4) and navrl_lab.ppo.PPO are given the same weights and the same random
observations. Beta parameters, state value and world-frame action must agree.

  python tests/test_checkpoint.py PATH/TO/NavRL [port_checkpoint.pt]

Environment: Python 3.10, torch 2.3 (CPU is enough), tensordict 0.4.0, torchrl 0.4.0, einops, numpy < 2.
"""

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
DEMOS = os.path.join(sys.argv[1], "quick-demos")
sys.path.insert(1, DEMOS)

from tensordict import TensorDict  # noqa: E402
from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec  # noqa: E402
from torchrl.envs.utils import ExplorationType, set_exploration_type  # noqa: E402

import navrl_lab.checkpoint as C  # noqa: E402
import navrl_lab.ppo as port  # noqa: E402
import ppo as navrl  # noqa: E402  (quick-demos/ppo.py)


def navrl_policy(state_dict):
    un = UnboundedContinuousTensorSpec
    obs_spec = CompositeSpec({"agents": CompositeSpec({"observation": CompositeSpec({
        "state": un((8,)), "lidar": un((1, 36, 4)), "direction": un((1, 3)), "dynamic_obstacle": un((1, 5, 10)),
    })}).expand(1)}, shape=[1])
    act_spec = CompositeSpec({"agents": CompositeSpec({"action": un((3,))})}).expand(1, 3)
    p = navrl.PPO(obs_spec, act_spec, "cpu")
    p.load_state_dict(state_dict)
    return p


def random_obs(n, seed=0):
    """Observations with the magnitudes seen in the environment."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)  # noqa: E731
    state = torch.cat([2 * r(n, 3) - 1, 60 * r(n, 1), 4 * r(n, 1) - 2, 4 * r(n, 3) - 2], 1)
    lidar = (4 * r(n, 1, 36, 4) - 1).clamp(min=0)
    ang = 2 * torch.pi * r(n, 1, 1)
    direction = 40 * torch.cat([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)
    dyn = torch.cat([2 * r(n, 1, 5, 3) - 1, 4 * r(n, 1, 5, 1), 4 * r(n, 1, 5, 1) - 2, 3 * r(n, 1, 5, 3) - 1.5,
                     torch.floor(4 * r(n, 1, 5, 1)), torch.floor(2 * r(n, 1, 5, 1))], -1)
    dyn = dyn * (r(n, 1, 5, 1) > 0.5)  # obstacles out of range are all zeros
    return state, lidar, direction, dyn


@torch.no_grad()
def run_navrl(p, obs):
    state, lidar, direction, dyn = obs
    td = TensorDict({"agents": {"observation": {"state": state, "lidar": lidar, "direction": direction,
                                                "dynamic_obstacle": dyn}}}, [len(state)])
    with set_exploration_type(ExplorationType.MEAN):
        td = p(td)
    return td["alpha"], td["beta"], td["state_value"], td["agents", "action"].reshape(-1, 3)


@torch.no_grad()
def run_port(state_dict, obs):
    p = port.PPO("cpu")
    p.load_state_dict(state_dict)
    state, lidar, direction, dyn = obs
    n = len(state)
    flat = torch.cat([state, lidar.reshape(n, -1), direction.reshape(n, -1), dyn.reshape(n, -1)], 1)
    alpha, beta = p.actor(p.feature_extractor(flat))
    action, _, _, value = p.act(flat, deterministic=True)
    return alpha, beta, value, action


def compare(a, b):
    return [((x - y).abs().max() / x.abs().max()).item() for x, y in zip(a, b)]


def main():
    obs = random_obs(4096)
    names = ("alpha", "beta", "value", "action")

    # 1. NavRL's released checkpoint: NavRL's code vs this port
    d = torch.load(os.path.join(DEMOS, "ckpts", "navrl_checkpoint.pt"), map_location="cpu", weights_only=True)
    ref = run_navrl(navrl_policy(d), obs)
    err = compare(ref, run_port(C.from_navrl(d), obs))
    print("released checkpoint, max relative difference:", dict(zip(names, (f"{e:.1e}" for e in err))))
    assert max(err) < 1e-4

    # 2. the conversion is lossless in both directions
    back = C.to_navrl(C.from_navrl(d))
    assert back.keys() == d.keys() and all(torch.equal(back[k], d[k]) for k in d)
    print("from_navrl -> to_navrl gives back the released checkpoint exactly")

    # 3. control: without the column permutation the policies must differ, or this test would not notice a wrong order
    wrong = C.from_navrl(d)
    lidar, state, dyn = wrong[C.MLP_IN].split([128, 8, 64], 1)
    wrong[C.MLP_IN] = torch.cat([lidar, dyn, state], 1)
    err = compare(ref, run_port(wrong, obs))
    print("control, columns not permuted:", dict(zip(names, (f"{e:.1e}" for e in err))))
    assert max(err) > 1e-1

    # 4. a checkpoint trained with this port runs in NavRL's code
    for path in sys.argv[2:]:
        s = torch.load(path, map_location="cpu", weights_only=True)
        err = compare(run_navrl(navrl_policy(C.to_navrl(s)), obs), run_port(s, obs))
        print(f"{path} exported to NavRL:", dict(zip(names, (f"{e:.1e}" for e in err))))
        assert max(err) < 1e-4
    print("all checks passed")


if __name__ == "__main__":
    main()
