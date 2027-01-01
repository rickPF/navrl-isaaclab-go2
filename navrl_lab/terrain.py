"""NavRL's static-obstacle terrain, ported to Isaac Lab 3.0.

NavRL ships a modified Orbit whose ``discrete_obstacles_terrain`` has an extra
``obstacle_height_mode="range"``: the height of each pillar is drawn from one of several
height bands chosen with given probabilities, and pillars are kept at least 2-10 px apart
(``good_distance``). Isaac Lab 3.0 only has the original modes, so the NavRL version is
reproduced here as a separate sub-terrain.
"""

from __future__ import annotations

from dataclasses import MISSING

import numpy as np

from isaaclab.terrains import TerrainImporter
from isaaclab.terrains.height_field.hf_terrains import _terrain_origin
from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass


@height_field_to_mesh
def navrl_obstacles_terrain(difficulty: float, cfg: "NavRLObstaclesTerrainCfg"):
    """Pillars of random width and banded random height (NavRL's ``range`` mode).

    Same algorithm and the same use of the global ``np.random`` as NavRL's modified Orbit
    (``third_party/orbit/.../hf_terrains.py``), including the 0.1 m pixel and the 4-pixel
    grid for widths and positions.
    """
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    obs_width_min = int(cfg.obstacle_width_range[0] / cfg.horizontal_scale)
    obs_width_max = int(cfg.obstacle_width_range[1] / cfg.horizontal_scale)
    platform_width = int(cfg.platform_width / cfg.horizontal_scale)

    obs_width_range = np.arange(obs_width_min, obs_width_max, 4)
    obs_length_range = np.arange(obs_width_min, obs_width_max, 4)
    obs_x_range = np.arange(0, width_pixels, 4)
    obs_y_range = np.arange(0, length_pixels, 4)
    obstacles_history = []

    hf_raw = np.zeros((width_pixels, length_pixels))
    probability_length = len(cfg.obstacle_height_probability)

    def good_distance(x, y, width, length, obstacles_hist, bad_range=(2, 10)):
        lower_bound_pixels, upper_bound_pixels = bad_range
        for xp, yp, _, _ in obstacles_hist:
            dx = abs(xp - x) - width
            dy = abs(yp - y) - length
            if dx < 0 and dy < 0:
                continue
            distance = np.sqrt(dx**2 + dy**2)
            if lower_bound_pixels <= distance <= upper_bound_pixels:
                return False
        return True

    for _ in range(cfg.num_obstacles):
        random_roll = np.random.choice(probability_length, 1, p=cfg.obstacle_height_probability)
        for n in range(probability_length):
            if random_roll == n:
                height = np.random.uniform(
                    cfg.obstacle_height_range[n] / cfg.vertical_scale,
                    cfg.obstacle_height_range[n + 1] / cfg.vertical_scale,
                )
                break

        attempts = 0
        while attempts < 100000:
            width = int(np.random.choice(obs_width_range))
            length = int(np.random.choice(obs_length_range))
            x_start = int(np.random.choice(obs_x_range))
            y_start = int(np.random.choice(obs_y_range))
            if x_start + width > width_pixels:
                x_start = width_pixels - width
            if y_start + length > length_pixels:
                y_start = length_pixels - length
            if good_distance(x_start, y_start, width, length, obstacles_history):
                break
            elif obstacles_history == []:
                break
            attempts += 1
        obstacles_history.append((x_start, y_start, width, length))
        hf_raw[x_start : x_start + width, y_start : y_start + length] = height

    x1 = (width_pixels - platform_width) // 2
    x2 = (width_pixels + platform_width) // 2
    y1 = (length_pixels - platform_width) // 2
    y2 = (length_pixels + platform_width) // 2
    hf_raw[x1:x2, y1:y2] = 0
    height_field = np.rint(hf_raw).astype(np.int16)
    return height_field, _terrain_origin(height_field, cfg, 0)


@configclass
class NavRLObstaclesTerrainCfg(HfTerrainBaseCfg):
    """Configuration of :func:`navrl_obstacles_terrain` (NavRL's ``HfDiscreteObstaclesTerrainCfg``)."""

    function = navrl_obstacles_terrain

    obstacle_width_range: tuple[float, float] = MISSING
    obstacle_height_range: list = MISSING
    """Band edges [m]; band n is ``[range[n], range[n+1]]``."""
    obstacle_height_probability: list = MISSING
    """Probability of each band (one less entry than ``obstacle_height_range``)."""
    num_obstacles: int = MISSING
    platform_width: float = 0.0


class NavRLTerrainImporter(TerrainImporter):
    """Terrain importer that keeps the imported trimesh, so the lidar can ray-cast against it."""

    def import_mesh(self, name, mesh):
        if not hasattr(self, "navrl_meshes"):
            self.navrl_meshes = {}
        self.navrl_meshes[name] = mesh
        super().import_mesh(name, mesh)
