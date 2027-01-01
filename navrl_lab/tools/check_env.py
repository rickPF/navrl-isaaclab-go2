"""Sanity checks of the ported environment: body mass/inertia, hover, velocity tracking, terrain, lidar, pillar tops.

python -m navrl_lab.tools.check_env
"""

import torch

from isaaclab.app import launch_simulation


def main():
    from navrl_lab.env import NavRLEnv, NavRLEnvCfg

    cfg = NavRLEnvCfg()
    cfg.scene.num_envs = 4
    with launch_simulation(cfg, {"device": "cuda:0", "headless": True}):
        env = NavRLEnv(cfg)
        t = env._t
        d = env.drone.data
        print("mass", t(d.body_mass).flatten()[:1].tolist(), "inertia", t(d.body_inertia).reshape(env.num_envs, -1)[0].tolist())
        m = env.scene.terrain.navrl_meshes["terrain"]
        print("terrain bounds", m.bounds.tolist(), "faces", len(m.faces))
        # pillar heights on a 0.1 m grid inside the map
        import numpy as np

        v = np.asarray(m.vertices)
        inside = (np.abs(v[:, 0]) < 20) & (np.abs(v[:, 1]) < 20)
        print("height quantiles inside map", np.quantile(v[inside, 2], [0.5, 0.9, 0.99, 1.0]).round(2).tolist())

        env.reset()

        def run(cmd, steps, label):
            zs, vs = [], []
            for _ in range(steps):
                a = torch.tensor(cmd, device=env.device).expand(env.num_envs, 3)
                env.step(a)
                pos, quat, vel, angv = env._drone_state()
                zs.append(pos[0, 2].item())
                vs.append(vel[0].tolist())
            print(f"{label}: z {zs[0]:.3f}->{zs[-1]:.3f}, vel after 0.5s {[round(x, 3) for x in vs[30]]}, end {[round(x, 3) for x in vs[-1]]}")

        # put env 0 in the open border area facing +x, then test the controller
        env.training = True
        env.reset()
        ids = torch.tensor([0], device=env.device)
        pose = torch.tensor([[0.0, 23.5, 2.0, 0, 0, 0, 1]], device=env.device)
        env.drone.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        env.drone.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=env.device), env_ids=ids)
        env.episode_length_buf[:] = 0
        env.cfg.max_steps = 10**6
        env.target_pos[0] = torch.tensor([[100.0, 100.0, 2.0]], device=env.device)  # far away: no reach_goal
        env.height_range[0, 0] = torch.tensor([0.0, 10.0], device=env.device)
        run([0.0, 0.0, 0.0], 120, "hover")
        run([1.0, 0.0, 0.0], 120, "vx=1")
        run([0.0, 0.0, 0.5], 60, "vz=0.5")
        run([0.0, 0.0, 0.0], 120, "hover again")

        # lidar: env 0 at (0, 23.5, z): border is flat ground; check scan pattern
        pos, quat, *_ = env._drone_state()
        scan = env._lidar_scan(pos, quat)[0, 0]  # (36, 4) = range - dist
        dist = env.cfg.lidar_range - scan
        print("drone z", round(pos[0, 2].item(), 2), "lidar dist per vertical beam (min over azimuth):", dist.min(0).values.round(decimals=2).tolist())
        print("ray dir 0 (h0,v0)", env.ray_dirs_b[0].round(decimals=3).tolist(), "ray dir 1 (h0,v1)", env.ray_dirs_b[1].round(decimals=3).tolist(),
              "ray dir 4 (h1,v0)", env.ray_dirs_b[4].round(decimals=3).tolist())

        # pillar tops: the lidar looks at most 10 deg down, so it does not see a top right below the drone, and only
        # physical contact keeps the drone out. Land on a wide pillar, stay, take off.
        from isaaclab.utils.warp import raycast_mesh

        g = torch.arange(-19.0, 19.0, 0.1, device=env.device)
        x, y = torch.meshgrid(g, g, indexing="ij")
        o = torch.stack([x, y, torch.full_like(x, 10.0)], -1).reshape(-1, 3)
        hits, *_ = raycast_mesh(o, torch.tensor([[0.0, 0.0, -1.0]], device=env.device).expand_as(o), env.terrain_wp_mesh)
        h = hits[:, 2].reshape(1, 1, *x.shape)
        w = 7  # cells: the top must be flat over 0.7 m x 0.7 m (pillars are 0.4 m or 0.8 m wide)
        flat = torch.nn.functional.max_pool2d(h, w, 1, w // 2) + torch.nn.functional.max_pool2d(-h, w, 1, w // 2) < 1e-3
        ok = (flat & (h > 1.0) & (h < 2.0))[0, 0]
        i, j = torch.nonzero(ok)[0].tolist()
        top = h[0, 0, i, j].item()
        env.reset()
        pose = torch.tensor([[x[i, j].item(), y[i, j].item(), top + 0.4, 0, 0, 0, 1]], device=env.device)
        env.drone.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        env.drone.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=env.device), env_ids=ids)
        env.target_pos[0] = torch.tensor([[100.0, 100.0, 2.0]], device=env.device)
        env.height_range[0, 0] = torch.tensor([0.0, 10.0], device=env.device)
        env.dyn_obs_pos[:, :2] = 1000.0  # no dynamic obstacle nearby
        for vz, steps, label in ((-0.5, 120, "pushed down for 1.9 s"), (0.0, 60, "hover command for 1 s"), (0.5, 60, "up for 1 s")):
            ended = False
            for _ in range(steps):
                env.step(torch.tensor([0.0, 0.0, vz], device=env.device).expand(env.num_envs, 3))
                ended |= bool(env.terminated[0])
            print(f"pillar top at z={top:.2f}, {label}: centre {env._drone_state()[0][0, 2].item() - top:+.3f} m above the top, counted as collision: {ended}")
        env.close()


if __name__ == "__main__":
    main()
