"""The C++ policy against actions that PyTorch computed on another computer (tools/export_policy.py)."""

from pathlib import Path

import numpy as np

import navrl_go2_core as core

HERE = Path(__file__).resolve().parent


def test_same_action_as_pytorch_on_a_pc():
    policy = core.Policy(str(HERE.parent / "models" / "navrl_policy.bin"))
    d = np.load(HERE / "policy_reference.npz")
    got = np.array([policy.forward(o) for o in d["obs"]])
    assert np.abs(got - d["action"]).max() < 2e-5
