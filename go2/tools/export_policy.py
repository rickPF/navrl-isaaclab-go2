"""NavRL checkpoint -> weights file for the C++ policy (core/policy.cpp). Run it from the root of the repository.

python go2/tools/export_policy.py results/runs/seed0_dyn80/checkpoint.pt go2/models/navrl_policy.bin go2/tests/policy_reference.npz

Reads checkpoints of this repository and of NavRL (for example quick-demos/ckpts/navrl_checkpoint.pt). Only this
conversion needs PyTorch; the robot does not. The third file is optional: observations and the actions that PyTorch
computes for them, so that tests/test_policy_reference.py can check the C++ policy where there is no PyTorch.
"""

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from navrl_lab.checkpoint import load_state_dict  # noqa: E402


def export(src, dst):
    n = 0
    with open(dst, "wb") as f:
        f.write(b"NAVRL01\n")
        for name, v in load_state_dict(src).items():
            if not name.startswith(("feature_extractor.", "actor.")):
                continue  # the critic and the value normalisation are only used in training
            a = v.numpy().astype(np.float32)
            f.write(struct.pack("<i", len(name)) + name.encode())
            f.write(struct.pack("<i", a.ndim) + struct.pack(f"<{a.ndim}i", *a.shape) + a.tobytes())
            n += a.size
    return n


def reference(src, dst, n=40):
    import torch

    from navrl_lab.ppo import PPO

    rng = np.random.default_rng(0)
    obs = np.zeros((n, 205), np.float32)
    obs[:, :2] = rng.normal(size=(n, 2))
    obs[:, :3] /= np.linalg.norm(obs[:, :3], axis=1, keepdims=True)
    obs[:, 3], obs[:, 5:7] = rng.uniform(0, 40, n), rng.uniform(-1, 1, (n, 2))
    obs[:, 8:152] = rng.uniform(0, 4, (n, 144)) * (rng.random((n, 144)) < 0.4)
    obs[:, 152:154] = rng.normal(size=(n, 2))
    obs[:, 155:] = rng.normal(size=(n, 50)) * np.repeat(rng.random((n, 5)) < 0.6, 10, axis=1)
    ppo = PPO("cpu")
    ppo.load_state_dict(load_state_dict(src))
    _, action, _, _ = ppo.act(torch.from_numpy(obs), deterministic=True)
    np.savez_compressed(dst, obs=obs, action=action.numpy())


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    print(f"wrote {sys.argv[2]}: {export(*sys.argv[1:3])} parameters")
    if len(sys.argv) == 4:
        reference(sys.argv[1], sys.argv[3])
