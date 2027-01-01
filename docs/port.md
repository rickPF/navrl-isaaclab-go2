# The port: what is the same, what differs, how it was checked

The port follows NavRL at commit `3725bcc` (July 2025, still the latest in December 2026).

## Same as NavRL

- **Map**: 40 m x 40 m with 350 pillars and a 5 m border. Pillars are 0.4 or 0.8 m wide and 1 to 6 m high. All drones fly in the same map and do not see each other.
- **Dynamic obstacles**: 80 by default, four widths (0.25 to 1 m) of two kinds: 5 m high cylinders that move horizontally, and 1 m high boxes that also move up and down. They stay within about 5 m of their origin and move at 0.5 to 1.5 m/s. The number is rounded down to a multiple of 8, so "60" means 56 and "100" means 96. NavRL's released policy was probably trained with [boxes on the ground](results.md#what-navrls-released-policy-was-trained-on) instead.
- **Lidar**: 36 horizontal x 4 vertical rays, 4 m range. It sees the pillars only; dynamic obstacles enter the observation as a list of the five nearest.
- **Drone**: mass, inertia, rotor model and velocity controller of OmniDrones' hummingbird, at 62.5 Hz.
- **Task**: observation (205 numbers), reward, terminations, choice of start and goal, 2200 steps (35.2 s) per episode.
- **PPO**: networks, initialisation, Beta policy, value normalisation, losses and hyperparameters. One update uses 1024 drones x 32 steps.

## Different from NavRL

| | NavRL | This port |
|---|---|---|
| Physics engine | PhysX (Isaac Sim 2023.1) | Newton with MuJoCo Warp (Isaac Lab 3.0), no Isaac Sim needed |
| Drone body | base plus four spinning rotor bodies | one rigid body; the rotor forces are summed into one force and torque. The rotor bodies' inertia (7 to 9% of the total) is missing |
| Drone collider | small box and four rotor discs | sphere of 0.09 m radius. Physical contact hardly matters: an episode ends as soon as the lidar measures less than 0.3 m |
| PPO code | torchrl and tensordict | plain PyTorch |
| Actions of exactly 0 or 1 | possible; their log-probability can be NaN | sampled actions are kept inside [1e-6, 1 - 1e-6] |
| Origins of the dynamic obstacles | depend on how fast the computer is (a wall-clock limit relaxes the spacing rule) | depend on the seed only |
| Evaluation | one run, obstacles wherever training left them | four runs with fixed obstacle states, see [Noise of the evaluation](results.md#noise-of-the-evaluation). `--eval_navrl` gives NavRL's |
| Log | Weights & Biases | `log.jsonl` |

`navrl_lab.train` has some options that NavRL's code does not have:

- `--map_seed` fixes the map separately from the seed of the training. Without it, `--seed` sets both, as in NavRL.
- `--curriculum 60,80,100,120` increases the number of dynamic obstacles as the paper describes: the next number follows once the success rate in the training log exceeds 80%.
- `--resume` continues an interrupted training.
- `--obstacle_speed` multiplies the speed of the dynamic obstacles.

One detail matters when moving checkpoints between the two code bases. NavRL lists the inputs of its shared network as lidar, drone state, obstacles, but torchrl's `CatTensors` sorts them by name, so the released weights expect lidar, obstacles, drone state. `navrl_lab.checkpoint` permutes the weights accordingly.

## How it was checked

`tests/` runs NavRL's own source files, with the Isaac modules replaced by empty stubs, on the same inputs as the port and compares the results.

| Part | Inputs | Result |
|---|---|---|
| Pillar map | seeds 0, 1, 2 | identical |
| Motion of the dynamic obstacles | 48 s | identical |
| Lidar directions, observation, reward | 16,384 random states | differ by less than 1e-4 |
| End of episode, goal reached, collision | the same states, 4,104 of them collisions | no disagreement |
| Velocity controller and rotor model | the same states, random commands | differ by less than 1e-4 |
| Policy and value network with the released weights | 4,096 random observations | relative difference below 2e-6 |

Three things are not covered by this comparison:

- the motion of the rigid body between two steps, because Isaac Sim 2023.1 could not be obtained. `navrl_lab.tools.check_env` checks hovering and velocity tracking instead;
- the ray casting itself (both use a GPU mesh query; only the directions and the use of the distances are compared);
- the random choice of start and goal, which was only compared by reading the code.

The tests need two Python environments, because NavRL's code needs old versions of torchrl and tensordict:

```bash
# 1. in the Isaac Lab environment, with a GPU
python tests/test_map_seed.py
python tests/dump_port.py port_states.pt

# 2. Python 3.10 with torch 2.3 (CPU), tensordict 0.4.0, torchrl 0.4.0, einops, numpy<2, scipy, pyyaml
python tests/test_env.py        PATH/TO/NavRL port_states.pt
python tests/test_checkpoint.py PATH/TO/NavRL results/runs/seed0_dyn80/checkpoint.pt
```

## Known limits

- A drone can come to rest on top of a pillar without this counting as a collision, because the lowest lidar ray misses the surface below. NavRL has the same blind spot.
- The port has run on an RTX 4090 with 24 GB. It has not been tried on the laptop it was meant for, but it needs about 1.3 GB.
- MuJoCo Warp limits the contacts per drone (`njmax=32`, `nconmax=16`). No overflow has been seen with these values.
