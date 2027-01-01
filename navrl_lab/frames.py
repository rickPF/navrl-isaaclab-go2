"""Goal-frame transforms (NavRL's utils.vec_to_new_frame and utils.vec_to_world). No Isaac Lab import."""

import torch


def to_goal_frame(vec, goal_dir):
    """Express ``vec`` (N, K, 3) in the frame whose x axis is ``goal_dir`` (N, 1, 3)."""
    gx = goal_dir / goal_dir.norm(dim=-1, keepdim=True)
    z = torch.tensor([0.0, 0.0, 1.0], device=vec.device).expand_as(gx)
    gy = torch.cross(z, gx, dim=-1)
    gy = gy / gy.norm(dim=-1, keepdim=True)
    gz = torch.cross(gx, gy, dim=-1)
    gz = gz / gz.norm(dim=-1, keepdim=True)
    return torch.cat([(vec * gx).sum(-1, keepdim=True), (vec * gy).sum(-1, keepdim=True), (vec * gz).sum(-1, keepdim=True)], -1)


def to_world_frame(vec, goal_dir):
    """Express ``vec`` (N, 1, 3), given in the frame whose x axis is ``goal_dir`` (N, 1, 3), in the world frame."""
    world_x = torch.tensor([1.0, 0.0, 0.0], device=vec.device).expand_as(goal_dir)
    return to_goal_frame(vec, to_goal_frame(world_x, goal_dir))
