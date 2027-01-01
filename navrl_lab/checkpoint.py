"""Load and convert policy checkpoints between NavRL's format and this port's.

The networks are the same, so a checkpoint can be used on either side:

- NavRL -> port: measure the policy released in the NavRL repository
  (``quick-demos/ckpts/navrl_checkpoint.pt``) in this environment.
- port -> NavRL: run a policy trained here with NavRL's demos and ROS nodes.

Two things differ. The parameter names, because NavRL wraps its modules in tensordict's; and the order of the
features that enter the shared MLP. NavRL lists them as (lidar, state, dynamic obstacles), but torchrl's
``CatTensors`` sorts its keys by name unless told otherwise, so the network was trained on (lidar, dynamic
obstacles, state). This port concatenates (lidar, state, dynamic obstacles). The columns of the MLP's first weight
are therefore permuted in the conversion.

python -m navrl_lab.checkpoint to_navrl  logs/run/checkpoint_36620.pt navrl_checkpoint.pt
python -m navrl_lab.checkpoint from_navrl navrl_checkpoint.pt checkpoint_port.pt
"""

from __future__ import annotations

import sys

import torch

# (NavRL prefix, port prefix)
PREFIXES = [
    ("feature_extractor.module.0.module.", "feature_extractor.cnn."),
    ("feature_extractor.module.1.module.", "feature_extractor.dyn."),
    ("feature_extractor.module.3.module.", "feature_extractor.mlp."),
    ("actor.module.0.module.", "actor."),
    ("critic.module.", "critic."),
    ("value_norm.", "value_norm."),
]
MLP_IN = "feature_extractor.mlp.0.weight"  # port name of the weight whose columns are the concatenated features
N_LIDAR, N_STATE, N_DYN = 128, 8, 64
GAE = {"gae.gamma": 0.99, "gae.lmbda": 0.95}  # buffers that only NavRL's module has


def is_navrl(state_dict) -> bool:
    return any(k.startswith("feature_extractor.module.") for k in state_dict)


def from_navrl(state_dict):
    """NavRL state dict -> state dict of navrl_lab.ppo.PPO."""
    out = {}
    for k, v in state_dict.items():
        if k in GAE:
            if abs(float(v) - GAE[k]) > 1e-6:
                raise ValueError(f"{k} = {float(v)}, this port uses {GAE[k]}")
            continue
        new = next((p + k[len(n) :] for n, p in PREFIXES if k.startswith(n)), None)
        if new is None:
            raise KeyError(f"unexpected key in a NavRL checkpoint: {k}")
        out[new] = v.clone()
    lidar, dyn, state = out[MLP_IN].split([N_LIDAR, N_DYN, N_STATE], dim=1)
    out[MLP_IN] = torch.cat([lidar, state, dyn], dim=1)
    return out


def to_navrl(state_dict):
    """State dict of navrl_lab.ppo.PPO -> NavRL state dict."""
    out = {}
    for k, v in state_dict.items():
        if k == MLP_IN:
            lidar, state, dyn = v.split([N_LIDAR, N_STATE, N_DYN], dim=1)
            v = torch.cat([lidar, dyn, state], dim=1)
        new = next((n + k[len(p) :] for n, p in PREFIXES if k.startswith(p)), None)
        if new is None:
            raise KeyError(f"unexpected key in a checkpoint of this port: {k}")
        out[new] = v.clone()
    for k, v in GAE.items():
        out[k] = torch.tensor(v)
    return out


def load_state_dict(path, device="cpu"):
    """Read a checkpoint of either format as a state dict of navrl_lab.ppo.PPO."""
    d = torch.load(path, map_location=device, weights_only=True)
    return from_navrl(d) if is_navrl(d) else d


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("to_navrl", "from_navrl"):
        sys.exit(__doc__)
    mode, src, dst = sys.argv[1:]
    d = torch.load(src, map_location="cpu", weights_only=True)
    if is_navrl(d) != (mode == "from_navrl"):
        sys.exit(f"{src} is {'already' if mode == 'to_navrl' else 'not'} in NavRL's format")
    torch.save(from_navrl(d) if mode == "from_navrl" else to_navrl(d), dst)
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
