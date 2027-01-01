"""Record a video of a trained policy on NavRL's evaluation layout, with Newton's OpenGL viewer (headless).

Two passes over the same start state:
  1. without rendering, to find out how each drone's first episode ends (and pick a drone that reaches its goal);
  2. with rendering, writing two videos: an overview of the whole map and a camera that follows the chosen drone.
The dynamic obstacles exist only as tensors in the environment (as in NavRL they are not physics bodies),
so they are drawn here as boxes (1 m tall) and cylinders (5 m tall). The drone's four rotors are drawn as discs;
its body in the simulation is one small sphere. A drone is hidden once its first episode ends; its trail stays, ending in a green dot (goal reached), red dot (collision) or grey dot (other).

python -m navrl_lab.tools.record --checkpoint results/runs/seed0_dyn80/checkpoint.pt --out_dir videos
"""

import argparse
import os

from isaaclab.app import launch_simulation

parser = argparse.ArgumentParser(description="Record NavRL (ported) evaluation videos")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--map_seed", type=int, default=None, help="seed of the map (pillars, obstacle origins); default: --seed")
parser.add_argument("--max_steps", type=int, default=2200)
parser.add_argument("--every", type=int, default=2, help="render every N env steps (62.5 Hz / 2 = 31.25 fps, real time)")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--follow", type=int, default=-1, help="drone to follow; -1 = a drone near the middle that reaches its goal")
parser.add_argument("--max_seconds", type=float, default=0.0, help="stop the video after this many simulated seconds (0 = full)")
parser.add_argument("--out_dir", type=str, default="videos")
parser.add_argument("--label", type=str, default="")
parser.add_argument("--quality", type=int, default=6, help="imageio's video quality, 0-10")
parser.add_argument("--device", type=str, default="cuda:0")
args, _ = parser.parse_known_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402

C_ACTIVE = (0.96, 0.50, 0.05)
C_REACH = (0.13, 0.65, 0.30)
C_COLL = (0.85, 0.15, 0.15)
C_OTHER = (0.5, 0.5, 0.5)
C_GOAL = (0.13, 0.65, 0.30)
C_DYN = (0.62, 0.36, 0.80)


def first_episode_outcome(stats):
    """0 = other (out of height range or truncated away from the goal), 1 = goal reached, 2 = collision."""
    reach = stats["reach_goal"].squeeze(-1) > 0.5
    coll = stats["collision"].squeeze(-1) > 0.5
    out = torch.zeros_like(reach, dtype=torch.long)
    out[reach] = 1
    out[coll] = 2
    return out


def snapshot_dyn(env):
    keys = ["dyn_obs_pos", "dyn_obs_goal", "dyn_obs_vel"]
    return {k: getattr(env, k).clone() for k in keys}, env.dyn_obs_step_count


def restore_dyn(env, snap):
    tensors, count = snap
    for k, v in tensors.items():
        getattr(env, k).copy_(v)
    env.dyn_obs_step_count = count


def run(env, policy, snap, on_step=None):
    """One evaluation pass from the same start state. Returns per-drone outcome and end step of the first episode."""
    env.training = False
    restore_dyn(env, snap)
    torch.manual_seed(args.seed)
    obs = env.reset()[0]["policy"]
    n = env.num_envs
    outcome = torch.full((n,), -1, dtype=torch.long, device=env.device)
    end_step = torch.full((n,), args.max_steps, dtype=torch.long, device=env.device)
    steps = args.max_steps if args.max_seconds <= 0 else min(args.max_steps, int(args.max_seconds / env.cfg.sim.dt))
    for step in range(steps):
        pos_before = env._drone_state()[0].clone()
        action, *_ = policy.act(obs, deterministic=True)
        obs_d, _, term, trunc, _ = env.step(action)
        done = (term | trunc) & (outcome < 0)
        if done.any():
            o = first_episode_outcome(env.done_stats)
            outcome[done] = o[done]
            end_step[done] = step
        if on_step is not None:
            # after an auto-reset the drone is back at the start; use the position before the step for ended drones
            pos = env._drone_state()[0].clone()
            pos[done] = pos_before[done]
            on_step(step, pos, outcome, done)
        obs = obs_d["policy"]
        if bool((outcome >= 0).all()):
            break
    return outcome, end_step


def main():
    from PIL import Image, ImageDraw, ImageFont

    import imageio.v2 as imageio
    import pyglet

    pyglet.options["headless"] = True  # EGL, no X display on the GPU machine
    import newton
    import newton.viewer
    import warp as wp
    from isaaclab.utils.math import quat_apply
    from isaaclab_newton.physics import NewtonManager

    from navrl_lab.env import NavRLEnv, NavRLEnvCfg
    from navrl_lab.checkpoint import load_state_dict
    from navrl_lab.ppo import PPO

    cfg = NavRLEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.map_seed = args.map_seed
    cfg.max_steps = args.max_steps
    cfg.sim.device = args.device
    os.makedirs(args.out_dir, exist_ok=True)

    with launch_simulation(cfg, {"device": args.device, "headless": True}):
        env = NavRLEnv(cfg)
        dev = env.device
        policy = PPO(dev)
        policy.load_state_dict(load_state_dict(args.checkpoint, dev))
        policy.eval()
        snap = snapshot_dyn(env)
        n = env.num_envs

        # pass 1: outcomes only
        outcome1, end1 = run(env, policy, snap)
        names = {-1: "still flying", 0: "other", 1: "reached", 2: "collision"}
        counts1 = {names[k]: int((outcome1 == k).sum()) for k in names}
        print("[record] pass 1 outcomes:", counts1, flush=True)
        follow = args.follow
        if follow < 0:
            reached = torch.nonzero(outcome1 == 1).flatten().tolist()
            follow = min(reached, key=lambda i: abs(i - n // 2)) if reached else n // 2
        print(f"[record] following drone {follow} (pass-1 outcome {names[int(outcome1[follow])]})", flush=True)

        # viewer
        viewer = newton.viewer.ViewerGL(width=args.width, height=args.height, headless=True)
        viewer.set_model(NewtonManager.get_model())
        # the viewer spreads worlds on a grid by default; all drones share one map, so draw them where they are
        viewer.set_world_offsets((0.0, 0.0, 0.0))
        font = ImageFont.load_default(22)
        fps = 62.5 / args.every
        writers = {
            "overview": imageio.get_writer(os.path.join(args.out_dir, "overview.mp4"), fps=fps, codec="libx264",
                                           quality=args.quality, pixelformat="yuv420p", macro_block_size=8),
            "follow": imageio.get_writer(os.path.join(args.out_dir, f"follow_{follow}.mp4"), fps=fps, codec="libx264",
                                         quality=args.quality, pixelformat="yuv420p", macro_block_size=8),
        }
        goals = env.target_pos[:, 0].clone()
        trail = [[] for _ in range(n)]  # list of positions per drone (every `every` steps)
        visible = set(range(n))
        follow_cam = None

        def wp_vec3(a):
            return wp.array(np.asarray(a, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=dev)

        def xforms(p, q=None):
            p = np.asarray(p, dtype=np.float32).reshape(-1, 3)
            q = np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (len(p), 1)) if q is None else np.asarray(q, dtype=np.float32)
            return wp.array(np.concatenate([p, q], 1), dtype=wp.transform, device=dev)

        def overlay(frame, title, t, outcome, near_goal):
            img = Image.fromarray(frame)
            d = ImageDraw.Draw(img)
            done = outcome >= 0
            # NavRL decides "goal reached" only when the episode ends (2200 steps), so while flying show who is near the goal
            text = (f"{title}   t = {t:4.1f} s   flying {int((~done).sum())} ({near_goal} within 0.5 m of the goal)"
                    f"   reached {int((outcome == 1).sum())}   collided {int((outcome == 2).sum())}   other {int((outcome == 0).sum())}")
            if args.label:
                text = args.label + "   " + text
            d.rectangle([0, 0, img.width, 36], fill=(255, 255, 255))
            d.text((12, 5), text, font=font, fill=(20, 20, 20))
            return np.asarray(img)

        def on_step(step, pos, outcome, done):
            nonlocal follow_cam
            pos_np = pos.cpu().numpy()
            quat = env._drone_state()[1]
            out_np = outcome.cpu().numpy()
            for i in range(n):
                if i in visible and (step % args.every == 0 or bool(done[i])):
                    trail[i].append(pos_np[i].copy())
            ended = [i for i in list(visible) if out_np[i] >= 0]
            if ended:
                visible.difference_update(ended)
                viewer.set_visible_worlds(sorted(visible) if visible else [])
            last = bool((out_np >= 0).all())
            if step % args.every != 0 and not last:
                return
            t = (step + 1) * env.cfg.sim.dt
            # follow camera: behind (the drones fly towards -y) and 6 m above the followed drone, above most pillars
            if out_np[follow] < 0:
                follow_cam = pos_np[follow] + np.array([0.0, 3.5, 6.0])
            for view in ("overview", "follow"):
                viewer.begin_frame(t)
                viewer.log_state(NewtonManager.get_state_0())
                # dynamic obstacles, one batch per size
                dp, ds = env.dyn_obs_pos.cpu().numpy(), env.dyn_obs_size.cpu().numpy()
                for k, size in enumerate(np.unique(ds, axis=0)):
                    sel = np.all(ds == size, axis=1)
                    if size[2] > 2.0:
                        viewer.log_shapes(f"/dyn/cyl{k}", newton.GeoType.CYLINDER, (size[0] / 2, size[2] / 2), xforms(dp[sel]),
                                          colors=wp_vec3([C_DYN]))
                    else:
                        viewer.log_shapes(f"/dyn/box{k}", newton.GeoType.BOX, tuple(size / 2), xforms(dp[sel]), colors=wp_vec3([C_DYN]))
                # goals, drones, trails, end points
                viewer.log_points("/goals", wp_vec3(goals.cpu().numpy()), 0.15, wp_vec3([C_GOAL] * n))
                act = sorted(visible)
                if act:
                    arms = torch.cat([env.rotor_xy, torch.full((4, 1), 0.02, device=dev)], 1).repeat(len(act), 1)
                    q = quat[act].repeat_interleave(4, 0)
                    rotors = pos[act].repeat_interleave(4, 0) + quat_apply(q, arms)
                    viewer.log_shapes("/rotors", newton.GeoType.CYLINDER, (0.1, 0.01), xforms(rotors.cpu().numpy(), q.cpu().numpy()),
                                      colors=wp_vec3([C_ACTIVE]))
                else:
                    viewer.log_shapes("/rotors", newton.GeoType.CYLINDER, (0.1, 0.01), xforms([[0.0, 0.0, -100.0]]), colors=wp_vec3([C_ACTIVE]))
                if act and view == "overview":  # in the follow view the drones themselves are large enough
                    viewer.log_points("/drones", wp_vec3(pos_np[act]), 0.25, wp_vec3([C_ACTIVE] * len(act)))
                else:
                    viewer.log_points("/drones", wp_vec3([[0.0, 0.0, -100.0]]), 0.25, wp_vec3([C_ACTIVE]), hidden=True)
                starts, ends, cols, pts, pcols = [], [], [], [], []
                for i in range(n):
                    tr = trail[i] + ([pos_np[i]] if i in visible else [])
                    c = C_ACTIVE if out_np[i] < 0 else (C_REACH, C_COLL)[out_np[i] - 1] if out_np[i] > 0 else C_OTHER
                    for a, b in zip(tr[:-1], tr[1:]):
                        starts.append(a), ends.append(b), cols.append(c)
                    if out_np[i] >= 0 and tr:
                        pts.append(tr[-1]), pcols.append(c)
                if starts:
                    viewer.log_lines("/trails", wp_vec3(starts), wp_vec3(ends), wp_vec3(cols))
                if pts:
                    viewer.log_points("/ends", wp_vec3(pts), 0.3, wp_vec3(pcols))
                if view == "overview":
                    viewer.set_camera(wp.vec3(0.0, 36.0, 44.0), -49.0, -90.0)
                else:
                    viewer.set_camera(wp.vec3(*follow_cam.tolist()), -60.0, -90.0)
                viewer.end_frame()
                frame = viewer.get_frame().numpy()
                title = "overview" if view == "overview" else f"drone {follow}"
                near = int(((pos[:, :] - goals).norm(dim=-1) < 0.5)[outcome < 0].sum())
                img = overlay(frame, title, t, outcome.cpu(), near)
                for _ in range(int(2 * fps) if last else 1):  # hold the last frame for 2 s
                    writers[view].append_data(img)

        outcome2, end2 = run(env, policy, snap, on_step)
        for w in writers.values():
            w.close()
        counts2 = {names[k]: int((outcome2 == k).sum()) for k in names}
        same = bool((outcome1 == outcome2).all())
        print("[record] pass 2 outcomes:", counts2, "same as pass 1:", same, flush=True)
        print("[record] follow drone outcome in video:", names[int(outcome2[follow])], "end step", int(end2[follow]), flush=True)
        viewer.close()
        env.close()


if __name__ == "__main__":
    main()
