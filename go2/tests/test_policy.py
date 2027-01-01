"""The C++ policy and observation against the PyTorch code of this repository, which was compared with NavRL's."""

from pathlib import Path

import numpy as np
import pytest

import navrl_go2_core as core

torch = pytest.importorskip("torch")
from navrl_lab.checkpoint import load_state_dict  # noqa: E402
from navrl_lab.frames import to_goal_frame, to_world_frame  # noqa: E402
from navrl_lab.ppo import PPO  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = sorted(ROOT.glob("results/runs/*/checkpoint.pt")) + sorted(ROOT.glob("*.released.pt"))


def random_obs(rng, n):
    o = np.zeros((n, 205), np.float32)
    o[:, :3] = rng.normal(size=(n, 3))
    o[:, :3] /= np.linalg.norm(o[:, :3], axis=1, keepdims=True)
    o[:, 3] = rng.uniform(0, 40, n)
    o[:, 4] = rng.uniform(-1, 1, n)
    o[:, 5:8] = rng.uniform(-2, 2, (n, 3))
    o[:, 8:152] = rng.uniform(0, 4, (n, 144)) * (rng.random((n, 144)) < 0.5)
    o[:, 152:154] = rng.normal(size=(n, 2))
    o[:, 155:] = rng.normal(size=(n, 50)) * (rng.random((n, 1)) < 0.7)
    return o


@pytest.mark.parametrize("ckpt", CHECKPOINTS, ids=lambda p: p.parent.name if p.name == "checkpoint.pt" else p.name)
def test_same_action_as_pytorch(ckpt, tmp_path):
    from tools.export_policy import export

    export(ckpt, tmp_path / "p.bin")
    policy = core.Policy(str(tmp_path / "p.bin"))
    ppo = PPO("cpu")
    ppo.load_state_dict(load_state_dict(ckpt))
    obs = random_obs(np.random.default_rng(0), 200)
    _, want, _, _ = ppo.act(torch.from_numpy(obs), deterministic=True)
    got = np.array([policy.forward(o) for o in obs])
    assert np.abs(got - want.numpy()).max() < 2e-5


def test_observation_matches_training_environment():
    """make_observation against the formulas of navrl_lab/env.py (_compute) for a robot that moves in the plane."""
    rng = np.random.default_rng(1)
    for _ in range(100):
        robot, goal = rng.uniform(-10, 10, (2, 2))
        start = rng.uniform(-10, 10, 2)
        vel = rng.uniform(-1, 1, 2)
        height = 0.32
        ranges = rng.uniform(0.1, 5.0, 36)
        obstacles = []
        for _ in range(8):
            tall = rng.random() < 0.5
            obstacles.append([*(robot + rng.uniform(-4, 4, 2)), *rng.uniform(-1, 1, 2), rng.choice([0.25, 0.5, 0.75, 1.0]),
                              5.0 if tall else 1.0])
        state, scan, dyn = core.make_observation(robot, vel, height, goal, goal - start, ranges, obstacles)

        t = lambda *a: torch.tensor([[list(a)]], dtype=torch.float32)  # noqa: E731
        d = t(*(goal - start), 0.0)
        rpos = t(*(goal - robot), 0.0)
        want = torch.cat([to_goal_frame(rpos / rpos.norm(), d)[0, 0], rpos.norm().view(1), torch.zeros(1),
                          to_goal_frame(t(*vel, 0.0), d)[0, 0]])
        assert np.allclose(state, want.numpy(), atol=1e-5)
        beams = np.deg2rad([-10, 0, 10, 20])
        assert np.allclose(np.reshape(scan, (36, 4)), 4 - np.minimum(4, ranges[:, None] / np.cos(beams)), atol=1e-5)

        obs = np.array(obstacles)
        rel = np.c_[obs[:, :2] - robot, np.where(obs[:, 5] > 1, 0.0, obs[:, 5] / 2 - height)]
        near = np.argsort(np.linalg.norm(rel[:, :2], axis=1))[:5]
        for i, k in enumerate(near):
            if np.linalg.norm(rel[k, :2]) > 4:
                assert not np.any(dyn[i * 10 : i * 10 + 10])
                continue
            r = to_goal_frame(t(*rel[k]), d)[0, 0]
            v = to_goal_frame(t(*obs[k, 2:4], 0.0), d)[0, 0]
            row = torch.cat([r / r.norm(), r[:2].norm().view(1), r[2:3], v,
                             torch.tensor([obs[k, 4] / 0.25 - 1, 0.0 if obs[k, 5] > 1 else 1.0])])
            assert np.allclose(dyn[i * 10 : i * 10 + 10], row.numpy(), atol=1e-5)


def test_goal_frame_is_the_yaw_rotation():
    """The navigator turns the action into the world with a rotation by the goal's direction, NavRL with to_world_frame."""
    rng = np.random.default_rng(2)
    a = torch.tensor(rng.uniform(-1, 1, (50, 1, 3)), dtype=torch.float32)
    d = torch.tensor(np.c_[rng.normal(size=(50, 2)), np.zeros(50)][:, None], dtype=torch.float32)
    w = to_world_frame(a, d)[:, 0].numpy()
    yaw = np.arctan2(d[:, 0, 1], d[:, 0, 0]).numpy()
    x, y = a[:, 0, 0].numpy(), a[:, 0, 1].numpy()
    assert np.allclose(w[:, 0], np.cos(yaw) * x - np.sin(yaw) * y, atol=1e-5)
    assert np.allclose(w[:, 1], np.sin(yaw) * x + np.cos(yaw) * y, atol=1e-5)
