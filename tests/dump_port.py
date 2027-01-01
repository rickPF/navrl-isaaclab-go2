"""Step 1 of the comparison with NavRL's own code: write states and what this port computes from them.

  python tests/dump_port.py port_states.pt        (needs Isaac Lab and a GPU, under a minute)

Then run tests/test_env.py on the file in the environment described there.
"""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import launch_simulation


def main():
    import numpy as np
    import torch

    from isaaclab.utils.math import quat_from_euler_xyz

    from navrl_lab.env import NavRLEnv, NavRLEnvCfg
    from navrl_lab.terrain import navrl_obstacles_terrain

    cfg = NavRLEnvCfg()
    cfg.scene.num_envs = 1024
    out = {"obs": [], "ctrl": []}
    with launch_simulation(cfg, {"device": "cuda:0", "headless": True}):
        env = NavRLEnv(cfg)
        dev, n = env.device, env.num_envs
        env.reset()
        for _ in range(300):
            env._move_dynamic_obstacles()
        cpu = lambda x: x.detach().clone().cpu()  # noqa: E731
        r = lambda *s: torch.rand(*s, device=dev)  # noqa: E731
        ids = torch.arange(n, device=dev)

        # observation, reward, termination: random states all over the map, half of them next to a dynamic obstacle
        for _ in range(16):
            pos = torch.stack([44 * r(n) - 22, 44 * r(n) - 22, 4.6 * r(n)], -1)
            near = torch.randint(0, env.num_dyn, (n // 2,), device=dev)
            pos[: n // 2] = env.dyn_obs_pos[near] + 2.4 * r(n // 2, 3) - 1.2
            quat = quat_from_euler_xyz(1.2 * r(n) - 0.6, 1.2 * r(n) - 0.6, 6.28 * r(n))
            vel = torch.cat([5 * r(n, 3) - 2.5, 4 * r(n, 3) - 2], -1)
            env.reset()  # new goals
            env.drone.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], -1), env_ids=ids)
            env.drone.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
            env.prev_drone_vel_w = vel[:, None, :3] + 0.4 * r(n, 1, 3) - 0.2
            k = n // 8  # some drones at their goal
            env.target_pos[-k:, 0] = pos[-k:] + 0.8 * r(k, 3) - 0.4
            env._move_dynamic_obstacles()
            p, q, v, w = env._drone_state()
            dirs = env._ray_dirs_w(q)
            from isaaclab.utils.warp import raycast_mesh

            starts = p.unsqueeze(1).expand(n, env.num_rays, 3)
            _, dist, _, _ = raycast_mesh(starts.reshape(-1, 3), dirs.reshape(-1, 3), env.terrain_wp_mesh, return_distance=True)
            obs, reward, terminated, reach_goal, collision, _ = env._compute()
            out["obs"].append({k_: cpu(v_) for k_, v_ in dict(
                pos=p, quat_xyzw=q, vel=v, ang_vel=w, ray_dirs=dirs, ray_dist=dist.reshape(n, env.num_rays),
                target_pos=env.target_pos, target_dir=env.target_dir, height_range=env.height_range,
                prev_vel=env.prev_drone_vel_w, dyn_pos=env.dyn_obs_pos, dyn_vel=env.dyn_obs_vel, dyn_size=env.dyn_obs_size,
                out_obs=obs, out_reward=reward, out_terminated=terminated, out_reach_goal=reach_goal, out_collision=collision,
            ).items()})

            # controller and rotor model: random velocity command and throttle in the same states
            env.throttle = r(n, 4)
            thr = cpu(env.throttle)
            cmd = 6 * r(n, 3) - 3
            env._pre_physics_step(cmd)
            env._apply_action()
            out["ctrl"].append(dict(pos=cpu(p), quat_xyzw=cpu(q), vel=cpu(v), ang_vel=cpu(w), command=cpu(cmd), throttle=thr,
                                    out_throttle=cpu(env.throttle), out_force=cpu(env._forces[:, 0]), out_torque=cpu(env._torques[:, 0])))

        # motion of the dynamic obstacles: the port's method on CPU tensors with a known torch seed
        ns = SimpleNamespace(cfg=env.cfg, device="cpu", num_dyn=env.num_dyn, dyn_obs_step_count=0, max_obs_2d_height=env.max_obs_2d_height,
                             dyn_obs_origin=cpu(env.dyn_obs_origin), dyn_obs_pos=cpu(env.dyn_obs_origin),
                             dyn_obs_goal=torch.zeros(env.num_dyn, 3), dyn_obs_vel=torch.zeros(env.num_dyn, 3))
        torch.manual_seed(7)
        traj = []
        for _ in range(3000):
            NavRLEnv._move_dynamic_obstacles(ns)
            traj.append(ns.dyn_obs_pos.clone())
        out["motion"] = {"origin": ns.dyn_obs_origin, "seed": 7, "out_pos": torch.stack(traj)[::50]}
        out["cfg"] = {k_: getattr(env.cfg, k_) for k_ in ("dyn_vel_range", "dyn_local_range", "map_range", "lidar_range", "lidar_vfov",
                                                          "lidar_vbeams", "lidar_hres", "max_steps")}

        # terrain: raw height field of the port for a few numpy seeds
        tcfg = env.cfg.scene.terrain.terrain_generator.sub_terrains["obstacles"]
        tcfg.size = env.cfg.scene.terrain.terrain_generator.size
        out["terrain"] = {}
        for s in (0, 1, 2):
            np.random.seed(s)
            out["terrain"][s] = torch.from_numpy(navrl_obstacles_terrain.__wrapped__(0.0, tcfg)[0])
        out["terrain_cfg"] = {k_: getattr(tcfg, k_) for k_ in ("size", "horizontal_scale", "vertical_scale", "num_obstacles", "platform_width",
                                                               "obstacle_width_range", "obstacle_height_range", "obstacle_height_probability")}
        torch.save(out, sys.argv[1])
        print("wrote", sys.argv[1], flush=True)
        env.close()


if __name__ == "__main__":
    main()
