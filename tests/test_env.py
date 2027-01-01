"""Step 2 of the comparison with NavRL's own code: feed the states written by tests/dump_port.py to NavRL's source.

NavRL's environment, OmniDrones' controller and rotor model, and Orbit's lidar pattern and terrain generator are
loaded from the NavRL repository and run without Isaac Sim (Isaac modules are replaced by empty stubs; everything
that computes is the original source). The results must agree with this port's.

  python tests/test_env.py PATH/TO/NavRL port_states.pt

Environment: as for tests/test_checkpoint.py, plus scipy and pyyaml.
"""

import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import torch
import yaml
from tensordict import TensorDict

ROOT = os.path.join(sys.argv[1], "isaac-training")
OMNI = os.path.join(ROOT, "third_party/OmniDrones/omni_drones")
ORBIT = os.path.join(ROOT, "third_party/orbit/source/extensions/omni.isaac.orbit/omni/isaac/orbit")


class Stub(types.ModuleType):
    """Module whose every attribute is an empty class."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


class StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in ("omni", "omni_drones", "wandb"):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        return Stub(spec.name)

    def exec_module(self, module):
        pass


def load(name, path):
    """Load a source file of the NavRL repository under its original module name."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


sys.meta_path.append(StubFinder())
sys.path.insert(0, os.path.join(ROOT, "training/scripts"))
load("omni_drones.utils.torch", os.path.join(OMNI, "utils/torch.py"))
lee = load("omni_drones.controllers.lee_position_controller", os.path.join(OMNI, "controllers/lee_position_controller.py"))
rotor = load("omni_drones.actuators.rotor_group", os.path.join(OMNI, "actuators/rotor_group.py"))
patterns = load("orbit_patterns", os.path.join(ORBIT, "sensors/ray_caster/patterns/patterns.py"))
orbit_math = load("orbit_math", os.path.join(ORBIT, "utils/math.py"))
hf_utils = types.ModuleType("omni.isaac.orbit.terrains.height_field.utils")
hf_utils.height_field_to_mesh = lambda f: f  # keep the raw height field
sys.modules[hf_utils.__name__] = hf_utils
hf = load("omni.isaac.orbit.terrains.height_field.hf_terrains", os.path.join(ORBIT, "terrains/height_field/hf_terrains.py"))
navrl_env = load("env", os.path.join(ROOT, "training/scripts/env.py"))
NavigationEnv = navrl_env.NavigationEnv


def wxyz(q):
    return q[:, [3, 0, 1, 2]]


def report(name, a, b, tol):
    a, b = a.float(), b.float()
    err = (a - b).abs().max().item()
    print(f"{name:42s} {a.numel():8d} values, largest difference {err:.1e} (largest value {a.abs().max().item():.3g})")
    assert a.shape == b.shape and err <= tol, name


def check_lidar_directions(d):
    c = d["cfg"]
    cfg = NS(horizontal_fov=360.0, horizontal_res=c["lidar_hres"], vertical_ray_angles=torch.linspace(*c["lidar_vfov"], c["lidar_vbeams"]))
    _, dirs = patterns.bpearl_pattern(cfg, "cpu")
    a, b = [], []
    for s in d["obs"]:
        n, r = len(s["pos"]), len(dirs)
        q = wxyz(s["quat_xyzw"]).repeat(1, r)  # as in RayCaster._update_buffers_impl
        a.append(orbit_math.quat_apply_yaw(q, dirs.repeat(n, 1, 1)).reshape(n, r, 3))
        b.append(s["ray_dirs"])
    report("lidar ray directions", torch.cat(a), torch.cat(b), 1e-5)


def navrl_step(s, c):
    """NavigationEnv._compute_state_and_obs on one batch of states."""
    n, m = len(s["pos"]), len(s["dyn_pos"])
    root = torch.cat([s["pos"], wxyz(s["quat_xyzw"]), s["vel"], s["ang_vel"]], -1).unsqueeze(1)
    dist = s["ray_dist"].unsqueeze(-1)
    hits = torch.where(torch.isfinite(dist), s["pos"].unsqueeze(1) + s["ray_dirs"] * dist, torch.tensor(float("inf")))
    e = NS(
        num_envs=n, batch_size=torch.Size([n]), lidar_range=c["lidar_range"], lidar_resolution=(int(360 / c["lidar_hres"]), c["lidar_vbeams"]),
        cfg=NS(device="cpu", env_dyn=NS(num_obstacles=m), algo=NS(feature_extractor=NS(dyn_obs_num=5)), sensor=NS(lidar_range=c["lidar_range"])),
        drone=NS(get_state=lambda env_frame: root, vel_w=root[..., 7:13], pos=root[..., :3]), info={"drone_state": torch.zeros(n, 1, 13)},
        lidar=NS(data=NS(ray_hits_w=hits, pos_w=s["pos"])), _should_render=lambda i: False,
        target_pos=s["target_pos"], target_dir=s["target_dir"], height_range=s["height_range"], prev_drone_vel_w=s["prev_vel"],
        dyn_obs_state=torch.cat([s["dyn_pos"], torch.zeros(m, 10)], -1), dyn_obs_vel=s["dyn_vel"], dyn_obs_size=s["dyn_size"],
        dyn_obs_width_res=0.25, max_obs_3d_height=1.0, progress_buf=torch.zeros(n), max_episode_length=c["max_steps"],
        stats=TensorDict({k: torch.zeros(n, 1) for k in ("return", "episode_len", "reach_goal", "collision", "truncated")}, [n]),
    )
    td = NavigationEnv._compute_state_and_obs(e)
    o = td["agents", "observation"]
    obs = [o["state"], o["lidar"].reshape(n, -1), o["direction"].reshape(n, -1), o["dynamic_obstacle"].reshape(n, -1)]
    return obs, e.reward, e.terminated, e.stats["reach_goal"], e.stats["collision"]


def check_observation_and_reward(d):
    names = ("observation: drone state", "observation: lidar", "observation: goal direction", "observation: dynamic obstacles")
    ref = [navrl_step(s, d["cfg"]) for s in d["obs"]]
    out = torch.cat([s["out_obs"] for s in d["obs"]]).split([8, 144, 3, 50], dim=1)
    for j, name in enumerate(names):
        report(name, torch.cat([r[0][j] for r in ref]), out[j], 1e-4)
    report("reward", torch.cat([r[1] for r in ref]), torch.cat([s["out_reward"] for s in d["obs"]]), 1e-3)
    for j, k in ((2, "terminated"), (3, "reach_goal"), (4, "collision")):
        a, b = torch.cat([r[j] for r in ref]).bool(), torch.cat([s["out_" + k] for s in d["obs"]]).bool().reshape(-1, 1)
        print(f"{k:42s} {len(a):8d} states, {int(a.sum())} true in NavRL, {int((a != b).sum())} disagree")
        assert int((a != b).sum()) == 0


def check_controller(d):
    with open(os.path.join(OMNI, "robots/assets/usd/hummingbird.yaml")) as f:
        params = yaml.safe_load(f)
    ctrl = lee.LeePositionController(9.81, params)
    a = [[], [], []]
    for s in d["ctrl"]:
        root = torch.cat([s["pos"], wxyz(s["quat_xyzw"]), s["vel"], s["ang_vel"]], -1).unsqueeze(1)
        cmd = ctrl(root, target_vel=s["command"].unsqueeze(1), target_yaw=None).squeeze(1)  # VelController, yaw_control=False
        rg = rotor.RotorGroup(params["rotor_configuration"], dt=0.016)
        rg.throttle = torch.nn.Parameter(s["throttle"].clone(), requires_grad=False)
        thrust, moment = rg(cmd)
        ang = torch.tensor(params["rotor_configuration"]["rotor_angles"])  # rotor positions in hummingbird.usd: 0.17 m along these angles
        x, y = 0.17 * torch.cos(ang), 0.17 * torch.sin(ang)
        a[0].append(rg.throttle.data)
        a[1].append(torch.stack([torch.zeros(len(thrust)), torch.zeros(len(thrust)), thrust.sum(-1)], -1))
        a[2].append(torch.stack([(y * thrust).sum(-1), -(x * thrust).sum(-1), moment.sum(-1)], -1))
    for name, ref, k, tol in (("rotor throttle", a[0], "out_throttle", 1e-5), ("force on the body [N]", a[1], "out_force", 1e-4),
                              ("torque on the body [N m]", a[2], "out_torque", 1e-5)):
        report(name, torch.cat(ref), torch.cat([s[k] for s in d["ctrl"]]), tol)


def check_obstacle_motion(d):
    m, c = d["motion"], d["cfg"]
    n = len(m["origin"])
    e = NS(cfg=NS(device="cpu", sim=NS(dt=0.016), env_dyn=NS(local_range=c["dyn_local_range"], vel_range=c["dyn_vel_range"])),
           map_range=c["map_range"], max_obs_2d_height=5.0, dyn_obs_step_count=0, dyn_obs_list=[], dyn_obs_origin=m["origin"],
           dyn_obs_state=torch.cat([m["origin"], torch.zeros(n, 10)], -1), dyn_obs_goal=torch.zeros(n, 3), dyn_obs_vel=torch.zeros(n, 3))
    torch.manual_seed(m["seed"])
    traj = []
    for _ in range(3000):
        NavigationEnv.move_dynamic_obstacle(e)
        traj.append(e.dyn_obs_state[:, :3].clone())
    report("dynamic obstacle positions over 48 s [m]", torch.stack(traj)[::50], m["out_pos"], 1e-3)


def check_terrain(d):
    cfg = NS(obstacle_height_mode="range", **d["terrain_cfg"])
    for seed, h in d["terrain"].items():
        np.random.seed(seed)
        ref = hf.discrete_obstacles_terrain(0.0, cfg)
        report(f"terrain height field, seed {seed}", torch.from_numpy(np.asarray(ref)), h, 0)


def main():
    d = torch.load(sys.argv[2], map_location="cpu")
    check_terrain(d)
    check_lidar_directions(d)
    check_observation_and_reward(d)
    check_controller(d)
    check_obstacle_motion(d)
    print("all checks passed")


if __name__ == "__main__":
    main()
