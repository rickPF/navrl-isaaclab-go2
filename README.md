# NavRL on Isaac Lab 3.0 and on a Unitree Go2

[NavRL](https://github.com/Zhefan-Xu/NavRL) teaches a drone with a lidar to fly to a goal between pillars and moving obstacles. Its training code needs Isaac Sim 2023.1, which could no longer be obtained in November 2026. This repository contains two things:

- the training ported to Isaac Lab 3.0 with the Newton physics engine, and what we learned by running it
- [software for a Unitree Go2](#on-a-unitree-go2) that walks with NavRL's released policy, uses a Mid-360 and a D435i together, docks to its charger and is small enough for a Jetson Orin with 16 GB

![Drones flying through pillars and moving obstacles](docs/figures/follow.gif)

## Training in short

- **It needs little GPU memory.** 1024 drones train in 1.3 GB. NavRL itself had run out of memory on a laptop with 16 GB. The port has not been tried on that laptop yet. NavRL's default training length (1.2 billion steps) takes 4 hours on an RTX 4090.
- **It computes the same as NavRL.** Maps, observations, rewards, collisions and controller were compared with NavRL's source code on the same inputs and agree ([details](docs/port.md#how-it-was-checked)). Only the rigid-body physics could not be compared.
- **Policies can be exchanged with NavRL.** Its released policy runs here, and policies trained here can be converted for its demos and ROS nodes. After the conversion both networks give the same outputs; the demos themselves were not run.

## Results

![Success by number of dynamic obstacles](docs/figures/success_by_obstacles.png)

- In NavRL's public code, half of the dynamic obstacles are boxes that float at different heights and move up and down. There, the policies trained here do better than NavRL's released policy (69% against 63% with 80 obstacles).
- With the boxes on the ground, the released policy is the best (78% with 80 obstacles). The policies trained here reach 68 to 73%; the released one was probably trained about twice as long.
- Two runs that differ only in the random seed can differ by 10 points. A single run is not enough to compare two settings.

[docs/results.md](docs/results.md) has all results, how they were measured, and the open questions.

## On a Unitree Go2

**This part has not moved a real robot yet.** It was tested in simulation, together with the real FAST-LIO and all ROS 2 nodes, and with a public recording of a real Go2. No Go2, Mid-360, D435i or Jetson was available.

![The simulated Go2 leaves its dock, walks to three points between obstacles and people, docks and charges](docs/figures/go2_mission.gif)

*A mission in the simulation, five times as fast. Red: people. Orange: low boxes. Top right: the image in which the robot looks for its dock.*

- **The two sensors complement each other in one map** ([docs/go2.md](docs/go2.md)). Between pillars, low boxes and people who stop for the robot, it reached the goal without touching anything in all 100 walks; the D435i alone managed 85. A Mid-360 that is tilted down by 13 degrees sees low boxes itself. If it is mounted level, the camera is essential: 98 instead of 53 of 100 walks between low boxes.
- **It fits a Jetson Orin with 16 GB** ([docs/go2-jetson.md](docs/go2-jetson.md)). The whole software, FAST-LIO included, needs 0.4 GB of memory and does not use the GPU. We estimate that it takes one to two of the eight cores of an Orin NX. No Jetson was available to measure it.
- **It docks and charges as a step of a mission** ([docs/go2-docking.md](docs/go2-docking.md)). It finds the dock by an AprilTag, lies down within about 2 cm of the right place, checks that the battery is charging, and tries again if not. With two people in the room who stop when the robot is close in front of them, 297 of 300 simulated missions were completed. With people who do not look at the robot, it was 291 of 300. On its way, the robot avoids places that it could not leave in time if somebody came. While it waits or docks, it steps aside for them.
- **It works together with [CMU's autonomy stack for the Go2](https://github.com/jizhang-cmu/autonomy_stack_go2)** ([docs/go2-cmu.md](docs/go2-cmu.md)). Its route planner leads the robot around a dead end to another room and back: 8 of 8 simulated walks, and none of 8 without it. With its SLAM, the lidar in the head of the Go2 takes the place of the Mid-360. That is good enough in one room where nobody walks into the robot, but not in corridors, where the position slips.
- **A patch helps NavRL's own ROS 2 map to use both sensors together** ([docs/navrl-two-sensors.md](docs/navrl-two-sensors.md)).

Try it with Docker, without a robot and without a GPU:

```bash
docker build -t navrl-go2:sim -f go2/docker/Dockerfile --target sim .
docker run --rm navrl-go2:sim docker/closed_loop.sh --interface livox --person careful    # one mission, two to three minutes
```

## Getting started with the training

Install [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 3.0 with Newton. Isaac Sim is not needed. This repository was used with Isaac Lab v3.0.0, Newton 1.6.1, MuJoCo Warp 3.12.0, PyTorch 2.11 and Python 3.12 on Linux. Run everything from the root of this repository, with the Python of the Isaac Lab environment.

```bash
python -m navrl_lab.tools.check_env      # sanity checks, under a minute
PY=python scripts/train.sh my_run 36621  # NavRL's default length, 4 h on an RTX 4090
```

The training writes `logs/my_run/log.jsonl` and a checkpoint every 500 iterations. Arguments after the number of iterations go to `navrl_lab.train`:

| Argument | Meaning |
|---|---|
| `--num_dyn_obstacles 60` | number of dynamic obstacles (default 80) |
| `--seed 1`, `--map_seed 0` | seed of the training, seed of the map (default: the same) |
| `--curriculum 60,80,100,120` | increase the number of dynamic obstacles once success exceeds 80% |
| `--resume` | go on after an interruption |

Measure and watch a policy:

```bash
python -m navrl_lab.tools.success_rate --checkpoint results/runs/seed0_dyn80/checkpoint.pt --num_dyn_obstacles 60,80 --out logs/success.jsonl
python -m navrl_lab.tools.record --checkpoint results/runs/seed0_dyn80/checkpoint.pt --out_dir videos
```

Every tool also reads NavRL's checkpoints, for example `quick-demos/ckpts/navrl_checkpoint.pt` in the NavRL repository. The other direction needs a conversion:

```bash
python -m navrl_lab.checkpoint to_navrl results/runs/seed0_dyn80/checkpoint.pt navrl_checkpoint.pt
```

## What is where

| Path | Content |
|---|---|
| `navrl_lab/` | environment (`env.py`, `terrain.py`), PPO (`ppo.py`), training (`train.py`, `evaluation.py`), checkpoint conversion |
| `navrl_lab/tools/` | measuring, recording, plotting |
| `tests/` | comparison with NavRL's source code |
| `scripts/` | training and the measurement of all policies |
| `results/` | training logs reduced to CSV, last checkpoint of each run, measured success rates |
| `docs/results.md` | all results and how they were measured |
| `docs/port.md` | what is the same as in NavRL, what differs, how it was checked |
| `docs/memory-patch.md`, `patches/navrl-eval-memory.patch` | a patch that reduces the memory use of the original NavRL, not tried in Isaac Sim |
| `go2/` | software for the Go2: core in C++, ROS 2 nodes, Docker images, simulation, tests ([contents](docs/go2.md#what-is-where)) |
| `docs/go2.md`, `docs/go2-docking.md`, `docs/go2-jetson.md` | sensors and setup of the Go2, docking and missions, memory and computing time |
| `docs/go2-cmu.md`, `go2/cmu/` | how to use the SLAM and the route planner of CMU with it |
| `docs/navrl-two-sensors.md`, `patches/navrl-ros2-two-sensors.patch` | NavRL's own ROS 2 map with two sensors, and a patch for it |

## Licence

This repository is under the [MIT licence](LICENSE). The parts named below come from other projects and keep their own licences.

## Credits

The method, the environment and the network are by Zhefan Xu, Xinming Han, Haoyu Shen, Hanyu Jin and Kenji Shimada: "NavRL: Learning Safe Flight in Dynamic Environments", IEEE Robotics and Automation Letters, 2025 ([paper](https://arxiv.org/abs/2409.15634), [code](https://github.com/Zhefan-Xu/NavRL)).

Parts of this repository are ported from code under these licences (texts in `third_party_licenses/`):

- NavRL (MIT): environment, PPO, training loop, and the files changed by the patch
- OmniDrones (MIT): drone model and velocity controller in `navrl_lab/env.py`
- Orbit (BSD 3-Clause), as modified by NavRL: pillar terrain in `navrl_lab/terrain.py`, lidar pattern in `navrl_lab/env.py`

`go2/models/navrl_policy.bin` is NavRL's released policy (MIT) in another file format. The Docker images download the following, which are not contained here: the messages of the Go2 ([unitree_ros2](https://github.com/unitreerobotics/unitree_ros2), BSD 3-Clause), the drivers of the sensors ([Livox](https://github.com/Livox-SDK/livox_ros_driver2), MIT; [RealSense](https://github.com/realsenseai/realsense-ros), Apache 2.0), [FAST-LIO](https://github.com/hku-mars/FAST_LIO) (GPL 2.0), only if you want them the SLAM and the route planner of CMU ([licences](docs/go2-cmu.md#installing)) and, for the simulation, the model of the Go2 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD 3-Clause).
