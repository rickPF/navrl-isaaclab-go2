"""Isaac Lab checkpoint of the Go2 gait (rsl_rl) -> models/go2_gait.npz.

python tools/export_gait.py logs/rsl_rl/unitree_go2_flat/<run>/model_1199.pt models/go2_gait.npz
"""

import sys

import numpy as np
import torch

# Joint order of the Isaac Lab task, as indices into sim.robot.JOINTS (FL, FR, RL, RR x hip, thigh, calf).
ORDERS = {"leg": np.arange(12), "type": np.arange(12).reshape(4, 3).T.reshape(-1)}

if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    order = sys.argv[3] if len(sys.argv) > 3 else "type"
    d = torch.load(src, map_location="cpu", weights_only=False)
    sd = d.get("actor_state_dict") or d["model_state_dict"]
    keys = [k for k in sd if k.endswith(".weight")]
    out = {"order": ORDERS[order]}
    for i, k in enumerate(keys):
        out[f"w{i}"] = sd[k].numpy().astype(np.float32)
        out[f"b{i}"] = sd[k.replace(".weight", ".bias")].numpy().astype(np.float32)
    print({k: v.shape for k, v in out.items()})
    np.savez_compressed(dst, **out)
