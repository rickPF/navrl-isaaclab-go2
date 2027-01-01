"""NavRL navigation environment ported to Isaac Lab 3.0 (Newton physics, no Kit).

Source: Zhefan-Xu/NavRL @3725bcc, ``isaac-training/training/scripts/env.py`` (+ OmniDrones'
hummingbird, rotor model, Lee position controller and VelController, and NavRL's modified Orbit).

What is the same as NavRL
  - 40 m x 40 m map of 350 pillars (NavRL's banded-height obstacle terrain), 80 dynamic obstacles
    (4 widths x {1 m cubes in 3D, 5 m tall cylinders}), all drones share one map.
  - Lidar: 36 x 4 rays (10 deg horizontal, -10..20 deg vertical), 4 m range, ray-cast against the
    terrain mesh only (dynamic obstacles are not seen by the lidar, as in NavRL). The rays follow the
    drone's yaw only; NavRL's modified Orbit also rotates the ray directions by yaw.
  - Drone: hummingbird mass and inertia, 4 rotors with the same first-order throttle model, thrust
    and moment constants; the policy's velocity command goes through the same Lee position
    controller (velocity mode, yaw held) at 62.5 Hz (dt = 0.016 s, one physics step per env step).
  - Observation, reward, termination, start/goal sampling (train and eval layouts) and episode stats.

What differs
  - The drone is one rigid body (a sphere with the hummingbird's mass and inertia); the rotor thrusts
    and moments are applied as one body-frame wrench instead of forces at four rotor prims.
  - Physics is Newton (MuJoCo Warp) instead of PhysX. Drag is zero in both (OmniDrones multiplies
    ``drag_coef`` by zero unless randomization is enabled, and NavRL does not enable it).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import warp as wp

from pxr import Gf, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.shapes.shapes import spawn_geom_from_prim_type
from isaaclab.sim.utils import clone
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse, quat_from_euler_xyz
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from .frames import to_goal_frame
from .terrain import NavRLObstaclesTerrainCfg, NavRLTerrainImporter

# ---------------------------------------------------------------------------------------------
# Hummingbird parameters (OmniDrones robots/assets/usd/hummingbird.yaml, lee_controller_hummingbird.yaml)
# ---------------------------------------------------------------------------------------------
HB_MASS = 0.716
HB_INERTIA = (0.007, 0.007, 0.012)
HB_ARM = 0.17
HB_ROTOR_ANGLES = (0.0, 1.57079632679, 3.14159265359, -1.57079632679)
HB_DIRECTIONS = (-1.0, 1.0, -1.0, 1.0)
HB_FORCE_CONST = 8.54858e-06
HB_MOMENT_CONST = 1.3677728816219314e-07
HB_MAX_ROT_VEL = 838.0
LEE_POS_GAIN = (4.0, 4.0, 4.0)
LEE_VEL_GAIN = (2.2, 2.2, 2.2)
LEE_ATT_GAIN = (0.7, 0.7, 0.035)
LEE_RATE_GAIN = (0.1, 0.1, 0.025)
ROTOR_TAU = 0.43  # first-order throttle response per step (OmniDrones RotorGroup)
GRAVITY = 9.81


# Collider radius: the lowest point of the original colliders (four rotor discs, hummingbird.usd) is 0.09 m below the
# centre. A sphere this size also stays under MuJoCo's limit of 50 height-field prisms per contact pair.
HB_RADIUS = 0.09


@clone
def spawn_hummingbird(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """A sphere (``cfg``) that carries the hummingbird's inertia instead of the sphere's own."""
    prim = spawn_geom_from_prim_type(prim_path, cfg, "Sphere", {"radius": cfg.radius}, translation, orientation)
    mass_api = UsdPhysics.MassAPI(prim)
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*HB_INERTIA))
    mass_api.CreatePrincipalAxesAttr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    return prim


@configclass
class NavRLSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        class_type=NavRLTerrainImporter,
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            seed=0,
            size=(40.0, 40.0),
            border_width=5.0,
            num_rows=1,
            num_cols=1,
            horizontal_scale=0.1,
            vertical_scale=0.1,
            slope_threshold=0.75,
            use_cache=False,
            color_scheme="height",
            sub_terrains={
                "obstacles": NavRLObstaclesTerrainCfg(
                    horizontal_scale=0.1,
                    vertical_scale=0.1,
                    border_width=0.0,
                    num_obstacles=350,
                    obstacle_width_range=(0.4, 1.1),
                    obstacle_height_range=[1.0, 1.5, 2.0, 4.0, 6.0],
                    obstacle_height_probability=[0.1, 0.15, 0.20, 0.55],
                    platform_width=0.0,
                ),
            },
        ),
        use_terrain_origins=False,
        collision_group=-1,
        debug_vis=False,
    )
    drone = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Drone",
        spawn=sim_utils.SphereCfg(
            func=spawn_hummingbird,
            radius=HB_RADIUS,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=HB_MASS),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.2, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 2.0)),
    )
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    )


@configclass
class NavRLEnvCfg(DirectRLEnvCfg):
    # one physics step per env step, as in NavRL (sim.dt 0.016, substeps 1)
    decimation = 1
    episode_length_s = 1.0e6  # truncation is handled with max_steps (NavRL: max_episode_length)
    max_steps = 2200
    action_space = 3
    observation_space = 8 + 36 * 4 + 3 + 5 * 10
    state_space = 0

    sim: SimulationCfg = SimulationCfg(
        dt=0.016,
        render_interval=1,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(njmax=32, nconmax=16, cone="pyramidal", impratio=1, integrator="implicitfast"),
            num_substeps=1,
            debug_mode=False,
            use_cuda_graph=True,
        ),
    )
    scene: NavRLSceneCfg = NavRLSceneCfg(num_envs=1024, env_spacing=8.0, replicate_physics=True)

    seed = 0
    map_seed: int | None = None  # seed of the pillars and the dynamic obstacles' origins; None: same as ``seed``
    # lidar (NavRL cfg/drone.yaml)
    lidar_range = 4.0
    lidar_vfov = (-10.0, 20.0)
    lidar_vbeams = 4
    lidar_hres = 10.0
    # dynamic obstacles (NavRL cfg/train.yaml env_dyn)
    num_dyn_obstacles = 80
    dyn_vel_range = (0.5, 1.5)
    # Range of an obstacle's goals around its origin. With a third value of 0 the boxes (the first half of the
    # obstacles) sink to the ground and stay there, because NavRL's formula then puts every goal at z = 0. NavRL's
    # released policy seems to have been trained like that (docs/results.md).
    dyn_local_range = (5.0, 5.0, 4.5)
    dyn_obs_num = 5  # closest obstacles in the observation (cfg.algo.feature_extractor.dyn_obs_num)
    map_range = (20.0, 20.0, 4.5)
    action_limit = 2.0  # [m/s], cfg.algo.actor.action_limit; used by the policy, kept here for reference


class NavRLEnv(DirectRLEnv):
    """NavRL navigation task. Actions are world-frame velocity commands [m/s], shape (N, 3)."""

    cfg: NavRLEnvCfg

    def __init__(self, cfg: NavRLEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._np_state = np.random.get_state()  # numpy's state once the terrain is built, see set_num_dynamic_obstacles
        self.training = True
        # evaluation layout: NavRL's line of starts at y=24 with goals at y=-24, rotated by eval_layout * 90 deg
        # about the map centre (0..3), so an evaluation can cross the map in each of the four directions
        self.eval_layout = 0
        dev = self.device
        n = self.num_envs

        self.drone = self.scene["drone"]
        self._all_ids = torch.arange(n, device=dev)

        # --- lidar (BpearlPattern of NavRL's Orbit) ---
        self.lidar_hbeams = int(360 / cfg.lidar_hres)
        h = torch.arange(-180.0, 180.0, cfg.lidar_hres, device=dev)
        v = torch.linspace(max(-89.0, cfg.lidar_vfov[0]), min(89.0, cfg.lidar_vfov[1]), cfg.lidar_vbeams, device=dev)
        pitch, yaw = torch.meshgrid(v, h, indexing="xy")  # (len(h), len(v)), h-major after reshape
        pitch, yaw = torch.deg2rad(pitch.reshape(-1)) + torch.pi / 2, torch.deg2rad(yaw.reshape(-1))
        dirs = -torch.stack([torch.sin(pitch) * torch.cos(yaw), torch.sin(pitch) * torch.sin(yaw), torch.cos(pitch)], 1)
        # same negation as Orbit's bpearl_pattern: the first vertical angle (-10 deg) points downwards
        self.ray_dirs_b = dirs  # (R, 3)
        self.num_rays = dirs.shape[0]
        mesh = self.scene.terrain.navrl_meshes["terrain"]
        self.terrain_wp_mesh = convert_to_warp_mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), device=dev)

        # --- drone model ---
        ang = torch.tensor(HB_ROTOR_ANGLES, device=dev)
        self.rotor_xy = torch.stack([torch.cos(ang) * HB_ARM, torch.sin(ang) * HB_ARM], -1)  # (4, 2)
        self.rotor_dir = torch.tensor(HB_DIRECTIONS, device=dev)
        self.kf = HB_MAX_ROT_VEL**2 * HB_FORCE_CONST  # max thrust per rotor [N]
        self.km = HB_MAX_ROT_VEL**2 * HB_MOMENT_CONST
        inertia = torch.diag(torch.tensor([*HB_INERTIA, 1.0], device=dev))
        A = torch.stack(
            [
                torch.sin(ang) * HB_ARM,
                -torch.cos(ang) * HB_ARM,
                -self.rotor_dir * HB_MOMENT_CONST / HB_FORCE_CONST,
                torch.ones_like(ang),
            ]
        )
        self.mixer = A.T @ torch.linalg.inv(A @ A.T) @ inertia  # (4, 4)
        inv_i = torch.linalg.inv(inertia[:3, :3])
        self.att_gain = torch.tensor(LEE_ATT_GAIN, device=dev) @ inv_i
        self.rate_gain = torch.tensor(LEE_RATE_GAIN, device=dev) @ inv_i
        self.pos_gain = torch.tensor(LEE_POS_GAIN, device=dev)
        self.vel_gain = torch.tensor(LEE_VEL_GAIN, device=dev)
        self.g_vec = torch.tensor([0.0, 0.0, GRAVITY], device=dev)
        self.throttle = torch.zeros(n, 4, device=dev)
        self.target_vel = torch.zeros(n, 3, device=dev)
        self._forces = torch.zeros(n, 1, 3, device=dev)
        self._torques = torch.zeros(n, 1, 3, device=dev)

        # --- task buffers ---
        self.target_pos = torch.zeros(n, 1, 3, device=dev)
        self.target_dir = torch.zeros(n, 1, 3, device=dev)
        self.height_range = torch.zeros(n, 1, 2, device=dev)
        self.prev_drone_vel_w = torch.zeros(n, 1, 3, device=dev)
        self.stats = {k: torch.zeros(n, 1, device=dev) for k in ("return", "episode_len", "reach_goal", "collision", "truncated")}
        self.reward = torch.zeros(n, 1, device=dev)
        self.terminated = torch.zeros(n, 1, dtype=torch.bool, device=dev)
        self.truncated = torch.zeros(n, 1, dtype=torch.bool, device=dev)
        self.next_obs = None  # post-step observation before the auto-reset (NavRL's "next")

        self._init_dynamic_obstacles()

    def seed(self, seed: int = -1) -> int:
        """Seed every generator (DirectRLEnv calls this before it builds the scene), then numpy's with the map seed.

        numpy's global generator is used only for the map, that is, NavRL's terrain and the origins of the dynamic
        obstacles. Everything random during training comes from torch.
        """
        seed = DirectRLEnv.seed(seed)
        if self.cfg.map_seed is not None:
            np.random.seed(self.cfg.map_seed)
        return seed

    # ------------------------------------------------------------------------------------------
    # dynamic obstacles (tensors only; NavRL moves kinematic prims without collision)
    # ------------------------------------------------------------------------------------------
    def set_num_dynamic_obstacles(self, n: int):
        """Replace the dynamic obstacles by ``n`` new ones, placed as if the environment had been created with ``n``."""
        np.random.set_state(self._np_state)
        self.cfg.num_dyn_obstacles = n
        self._init_dynamic_obstacles()

    def _init_dynamic_obstacles(self):
        cfg, dev = self.cfg, self.device
        n_w, n_h = 4, 2
        max_obs_width = 1.0
        self.max_obs_3d_height = 1.0
        self.max_obs_2d_height = 5.0
        self.dyn_obs_width_res = max_obs_width / float(n_w)
        n_cat = n_w * n_h
        per_cat = int(cfg.num_dyn_obstacles / n_cat)
        self.num_dyn = per_cat * n_cat
        self.dyn_obs_pos = torch.zeros(self.num_dyn, 3, device=dev)
        self.dyn_obs_goal = torch.zeros(self.num_dyn, 3, device=dev)
        self.dyn_obs_origin = torch.zeros(self.num_dyn, 3, device=dev)
        self.dyn_obs_vel = torch.zeros(self.num_dyn, 3, device=dev)
        self.dyn_obs_size = torch.zeros(self.num_dyn, 3, device=dev)
        self.dyn_obs_step_count = 0
        if self.num_dyn == 0:
            return
        mr = cfg.map_range
        obs_dist = 2 * np.sqrt(mr[0] * mr[1] / self.num_dyn)
        prev = []
        # NavRL relaxes the minimum spacing by 0.8 after every 0.1 s of failed tries (wall clock), so the
        # obstacle origins differed from process to process. Here it relaxes after every TRIES tries, about
        # what 0.1 s allows on the RTX 4090 machine (~5600), so the origins depend only on the seed.
        TRIES = 5000
        for cat in range(n_cat):
            for k in range(per_cat):
                cur = obs_dist
                tries = 0
                while True:
                    ox = np.random.uniform(-mr[0], mr[0])
                    oy = np.random.uniform(-mr[1], mr[1])
                    oz = np.random.uniform(0.0, mr[2]) if cat < n_cat // 2 else self.max_obs_2d_height / 2.0
                    p = np.array([ox, oy])
                    ok = all(np.linalg.norm(p - q) > cur for q in prev)
                    tries += 1
                    if tries >= TRIES:
                        cur *= 0.8
                        tries = 0
                    if ok:
                        prev.append(p)
                        break
                i = k + cat * per_cat
                self.dyn_obs_origin[i] = torch.tensor([ox, oy, oz], device=dev)
                self.dyn_obs_pos[i] = self.dyn_obs_origin[i]
            if cat < n_cat // 2:
                w = float(cat + 1) * max_obs_width / n_w
                size = (w, w, self.max_obs_3d_height)
            else:
                w = float(cat - n_cat // 2 + 1) * max_obs_width / n_w
                size = (w, w, self.max_obs_2d_height)
            self.dyn_obs_size[cat * per_cat : (cat + 1) * per_cat] = torch.tensor(size, device=dev)

    def _move_dynamic_obstacles(self):
        if self.num_dyn == 0:
            return
        cfg, dev = self.cfg, self.device
        if self.dyn_obs_step_count != 0:
            goal_dist = (self.dyn_obs_pos - self.dyn_obs_goal).norm(dim=1)
        else:
            goal_dist = torch.zeros(self.num_dyn, device=dev)
        new_goal = goal_dist < 0.5
        k = int(new_goal.sum())
        lr = cfg.dyn_local_range
        sx = -lr[0] + 2.0 * lr[0] * torch.rand(k, 1, device=dev)
        sy = -lr[1] + 2.0 * lr[1] * torch.rand(k, 1, device=dev)
        sz = -lr[1] + 2.0 * lr[2] * torch.rand(k, 1, device=dev)  # NavRL uses local_range[1] here (kept)
        self.dyn_obs_goal[new_goal] = self.dyn_obs_origin[new_goal] + torch.cat([sx, sy, sz], 1)
        mr = cfg.map_range
        self.dyn_obs_goal[:, 0].clamp_(-mr[0], mr[0])
        self.dyn_obs_goal[:, 1].clamp_(-mr[1], mr[1])
        self.dyn_obs_goal[:, 2].clamp_(0.0, mr[2])
        self.dyn_obs_goal[self.num_dyn // 2 :, 2] = self.max_obs_2d_height / 2.0
        if self.dyn_obs_step_count % int(2.0 / self.cfg.sim.dt) == 0:
            vnorm = cfg.dyn_vel_range[0] + (cfg.dyn_vel_range[1] - cfg.dyn_vel_range[0]) * torch.rand(self.num_dyn, 1, device=dev)
            d = self.dyn_obs_goal - self.dyn_obs_pos
            self.dyn_obs_vel = vnorm * d / d.norm(dim=1, keepdim=True)
        self.dyn_obs_pos += self.dyn_obs_vel * self.cfg.sim.dt
        self.dyn_obs_step_count += 1

    # ------------------------------------------------------------------------------------------
    # drone state helpers
    # ------------------------------------------------------------------------------------------
    @staticmethod
    def _t(x):
        return x.torch if hasattr(x, "torch") else wp.to_torch(x)

    def _drone_state(self):
        d = self.drone.data
        return self._t(d.root_pos_w), self._t(d.root_quat_w), self._t(d.root_lin_vel_w), self._t(d.root_ang_vel_w)

    # ------------------------------------------------------------------------------------------
    # actions: velocity command -> Lee position controller -> rotor model -> body wrench
    # ------------------------------------------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.target_vel = actions.reshape(self.num_envs, 3)

    def _apply_action(self) -> None:
        pos, quat, vel, ang_vel_w = self._drone_state()
        R = matrix_from_quat(quat)  # body -> world
        ang_vel = quat_apply_inverse(quat, ang_vel_w)
        target_yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0]).unsqueeze(-1)  # yaw held (VelController yaw_control=False)

        # Lee position controller in velocity mode (target_pos = current pos, target_acc = 0)
        acc = (vel - self.target_vel) * self.vel_gain - self.g_vec
        b1_des = torch.cat([torch.cos(target_yaw), torch.sin(target_yaw), torch.zeros_like(target_yaw)], -1)
        b3_des = -torch.nn.functional.normalize(acc, dim=-1)
        b2_des = torch.nn.functional.normalize(torch.cross(b3_des, b1_des, dim=-1), dim=-1)
        R_des = torch.stack([torch.cross(b2_des, b3_des, dim=-1), b2_des, b3_des], dim=-1)
        e = 0.5 * (R_des.transpose(-2, -1) @ R - R.transpose(-2, -1) @ R_des)
        ang_error = torch.stack([e[:, 2, 1], e[:, 0, 2], e[:, 1, 0]], -1)
        ang_acc = -ang_error * self.att_gain - ang_vel * self.rate_gain
        thrust = -HB_MASS * (acc * R[:, :, 2]).sum(-1, keepdim=True)
        cmd = (self.mixer @ torch.cat([ang_acc, thrust], -1).T).T  # per-rotor thrust [N]
        cmd = cmd / self.kf * 2 - 1

        # rotor model (OmniDrones RotorGroup): first-order throttle, thrust ~ throttle^2
        target_throttle = torch.sqrt(torch.clamp((cmd + 1) / 2, 0, 1))
        self.throttle += ROTOR_TAU * (target_throttle - self.throttle)
        t = torch.clamp(self.throttle.square(), 0.0, 1.0)
        thrusts = t * self.kf  # (N, 4)
        moments = t * self.km * -self.rotor_dir

        self._forces[:, 0, 2] = thrusts.sum(-1)
        self._torques[:, 0, 0] = (thrusts * self.rotor_xy[:, 1]).sum(-1)
        self._torques[:, 0, 1] = -(thrusts * self.rotor_xy[:, 0]).sum(-1)
        self._torques[:, 0, 2] = moments.sum(-1)
        self.drone.permanent_wrench_composer.set_forces_and_torques_index(
            forces=self._forces, torques=self._torques, is_global=False
        )

    # ------------------------------------------------------------------------------------------
    # observation / reward / done (NavRL _compute_state_and_obs)
    # ------------------------------------------------------------------------------------------
    def _ray_dirs_w(self, quat):
        """World directions (N, R, 3) of the lidar rays, turned by the drone's yaw only (NavRL's modified Orbit,
        attach_yaw_only=True)."""
        yaw = torch.atan2(2 * (quat[:, 3] * quat[:, 2] + quat[:, 0] * quat[:, 1]), 1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2))
        c, s = torch.cos(yaw).unsqueeze(1), torch.sin(yaw).unsqueeze(1)
        d = self.ray_dirs_b.unsqueeze(0)
        return torch.stack([c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1], d[..., 2].expand(len(quat), -1)], -1)

    def _lidar_scan(self, pos, quat):
        n = self.num_envs
        dirs = self._ray_dirs_w(quat)
        starts = pos.unsqueeze(1).expand(n, self.num_rays, 3)
        _, dist, _, _ = raycast_mesh(starts.reshape(-1, 3), dirs.reshape(-1, 3), self.terrain_wp_mesh, return_distance=True)
        dist = dist.reshape(n, self.num_rays).clamp_max(self.cfg.lidar_range)
        return self.cfg.lidar_range - dist.reshape(n, 1, self.lidar_hbeams, self.cfg.lidar_vbeams)

    def _compute(self):
        """Observation of the current state, plus reward / termination flags (as one NavRL step)."""
        cfg, n = self.cfg, self.num_envs
        pos, quat, vel, _ = self._drone_state()
        pos3, vel3 = pos.unsqueeze(1), vel.unsqueeze(1)
        lidar_scan = self._lidar_scan(pos, quat)

        rpos = self.target_pos - pos3
        distance = rpos.norm(dim=-1, keepdim=True)
        distance_2d = rpos[..., :2].norm(dim=-1, keepdim=True)
        distance_z = rpos[..., 2:3]
        target_dir_2d = self.target_dir.clone()
        target_dir_2d[..., 2] = 0
        rpos_g = to_goal_frame(rpos / distance.clamp(1e-6), target_dir_2d)
        vel_g = to_goal_frame(vel3, target_dir_2d)
        drone_state = torch.cat([rpos_g, distance_2d, distance_z, vel_g], -1).squeeze(1)

        k = cfg.dyn_obs_num
        if self.num_dyn > 0:
            rp = self.dyn_obs_pos.unsqueeze(0) - pos3  # (N, M, 3)
            rp[:, self.num_dyn // 2 :, 2] = 0.0
            d2 = rp[..., :2].norm(dim=2)
            _, idx = torch.topk(d2, k, dim=1, largest=False)
            out = d2.gather(1, idx) > cfg.lidar_range
            c_rpos = torch.gather(rp, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
            c_rpos_g = to_goal_frame(c_rpos, target_dir_2d)
            c_rpos_g[out] = 0.0
            c_dist = c_rpos.norm(dim=-1, keepdim=True)
            c_dist_2d = c_rpos_g[..., :2].norm(dim=-1, keepdim=True)
            c_dist_z = c_rpos_g[..., 2:3]
            c_rpos_gn = c_rpos_g / c_dist.clamp(1e-6)
            c_vel = self.dyn_obs_vel[idx]
            c_vel[out] = 0.0
            c_vel_g = to_goal_frame(c_vel, target_dir_2d)
            c_size = self.dyn_obs_size[idx]
            c_width = c_size[..., 0:1]
            c_width_cat = c_width / self.dyn_obs_width_res - 1.0
            c_width_cat[out] = 0.0
            c_height = c_size[..., 2:3]
            c_height_cat = torch.where(c_height > self.max_obs_3d_height, torch.tensor(0.0, device=self.device), c_height)
            c_height_cat[out] = 0.0
            dyn_obs = torch.cat([c_rpos_gn, c_dist_2d, c_dist_z, c_vel_g, c_width_cat, c_height_cat], -1).unsqueeze(1)

            col_2d = c_rpos[..., :2].norm(dim=-1, keepdim=True)
            col_2d[out] = float("inf")
            col_z = c_rpos[..., 2:3].abs()
            col_z[out] = float("inf")
            dynamic_collision = ((col_2d <= c_width / 2.0 + 0.3) & (col_z <= c_height / 2.0 + 0.3)).any(dim=1)
            dist_reward = c_rpos.norm(dim=-1) - c_size[..., 0] / 2.0
            dist_reward[out] = cfg.lidar_range
            reward_safety_dynamic = torch.log(dist_reward.clamp(min=1e-6, max=cfg.lidar_range)).mean(dim=-1, keepdim=True)
        else:
            dyn_obs = torch.zeros(n, 1, k, 10, device=self.device)
            dynamic_collision = torch.zeros(n, 1, dtype=torch.bool, device=self.device)
            reward_safety_dynamic = torch.zeros(n, 1, device=self.device)

        obs = torch.cat([drone_state, lidar_scan.reshape(n, -1), target_dir_2d.reshape(n, 3), dyn_obs.reshape(n, -1)], -1)

        reward_safety_static = torch.log((cfg.lidar_range - lidar_scan).clamp(min=1e-6, max=cfg.lidar_range)).mean(dim=(2, 3))
        vel_direction = rpos / distance.clamp_min(1e-6)
        reward_vel = (vel3 * vel_direction).sum(-1)
        penalty_smooth = (vel3 - self.prev_drone_vel_w).norm(dim=-1)
        z = pos[:, 2:3]
        hi = self.height_range[..., 1] + 0.2
        lo = self.height_range[..., 0] - 0.2
        penalty_height = torch.where(z > hi, (z - hi) ** 2, torch.zeros_like(z))
        penalty_height = torch.where(z < lo, (lo - z) ** 2, penalty_height)
        static_collision = lidar_scan.amax(dim=(2, 3)) > (cfg.lidar_range - 0.3)
        collision = static_collision | dynamic_collision

        reward = reward_vel + 1.0 + reward_safety_static - penalty_smooth * 0.1 - penalty_height * 8.0
        if self.num_dyn > 0:
            reward = reward + reward_safety_dynamic
        reach_goal = distance.squeeze(-1) < 0.5
        terminated = (z < 0.2) | (z > 4.0) | collision
        return obs, reward, terminated, reach_goal, collision, vel3

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # NavRL: _post_sim_step moves the dynamic obstacles, then state/obs/reward are computed
        self._move_dynamic_obstacles()
        obs, reward, terminated, reach_goal, collision, vel3 = self._compute()
        self.truncated = (self.episode_length_buf >= self.cfg.max_steps).unsqueeze(-1)
        self.next_obs, self.reward, self.terminated = obs, reward, terminated
        self.prev_drone_vel_w = vel3.clone()
        self.stats["return"] += reward
        self.stats["episode_len"][:] = self.episode_length_buf.unsqueeze(1).float()
        self.stats["reach_goal"] = reach_goal.float()
        self.stats["collision"] = collision.float()
        self.stats["truncated"] = self.truncated.float()
        self.done_stats = {k: v.clone() for k, v in self.stats.items()}  # stats of the step, before reset
        return terminated.squeeze(-1), self.truncated.squeeze(-1)

    def _get_rewards(self) -> torch.Tensor:
        return self.reward.squeeze(-1)

    def _get_observations(self) -> dict:
        obs, *_ = self._compute()
        return {"policy": obs}

    # ------------------------------------------------------------------------------------------
    # reset (NavRL reset_target / _reset_idx)
    # ------------------------------------------------------------------------------------------
    def _sample_side_positions(self, k):
        dev = self.device
        masks = torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 1.0]], device=dev)
        shifts = torch.tensor([[0.0, 24.0, 0.0], [0.0, -24.0, 0.0], [24.0, 0.0, 0.0], [-24.0, 0.0, 0.0]], device=dev)
        sel = torch.randint(0, 4, (k,), device=dev)
        p = 48.0 * torch.rand(k, 1, 3, device=dev) - 24.0
        p[:, 0, 2] = 0.5 + torch.rand(k, device=dev) * 2.0
        return p * masks[sel].unsqueeze(1) + shifts[sel].unsqueeze(1)

    @staticmethod
    def _rotate_xy(p, k):
        """Rotate the x, y of positions p (..., 3) in place by k * 90 deg about the origin."""
        x, y = p[..., 0].clone(), p[..., 1].clone()
        c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k % 4]
        p[..., 0] = c * x - s * y
        p[..., 1] = s * x + c * y

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self._all_ids
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        super()._reset_idx(env_ids)
        k = len(env_ids)
        if self.training:
            self.target_pos[env_ids] = self._sample_side_positions(k)
            pos = self._sample_side_positions(k)
        else:
            self.target_pos[:, 0, 0] = torch.linspace(-0.5, 0.5, self.num_envs, device=self.device) * 32.0
            self.target_pos[:, 0, 1] = -24.0
            self.target_pos[:, 0, 2] = 2.0
            pos = torch.zeros(k, 1, 3, device=self.device)
            pos[:, 0, 0] = (env_ids.float() / self.num_envs - 0.5) * 32.0
            pos[:, 0, 1] = 24.0
            pos[:, 0, 2] = 2.0
            if self.eval_layout % 4:
                self._rotate_xy(self.target_pos, self.eval_layout)
                self._rotate_xy(pos, self.eval_layout)
        self.target_dir[env_ids] = self.target_pos[env_ids] - pos
        diff = self.target_pos[env_ids] - pos
        facing_yaw = torch.atan2(diff[..., 1], diff[..., 0]).squeeze(1)
        zeros = torch.zeros_like(facing_yaw)
        quat = quat_from_euler_xyz(zeros, zeros, facing_yaw)  # (x, y, z, w)
        self.drone.write_root_pose_to_sim_index(root_pose=torch.cat([pos[:, 0], quat], -1), env_ids=env_ids)
        self.drone.write_root_velocity_to_sim_index(root_velocity=torch.zeros(k, 6, device=self.device), env_ids=env_ids)
        # hover throttle (OmniDrones MultirotorBase._reset_idx)
        self.throttle[env_ids] = math.sqrt(HB_MASS * GRAVITY / (4 * self.kf))
        self.prev_drone_vel_w[env_ids] = 0.0
        self.height_range[env_ids, 0, 0] = torch.minimum(pos[:, 0, 2], self.target_pos[env_ids, 0, 2])
        self.height_range[env_ids, 0, 1] = torch.maximum(pos[:, 0, 2], self.target_pos[env_ids, 0, 2])
        for v in self.stats.values():
            v[env_ids] = 0.0
