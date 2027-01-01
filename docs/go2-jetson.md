# Running it on a Jetson Orin with 16 GB

The whole software of the Go2 uses 0.4 GB of memory, FAST-LIO and docking included. On an Orin NX, we expect it to take one to two of the eight cores. The GPU stays free. **The memory was measured, the load of the Orin NX is an estimate**: no Jetson was available, so it was calculated from measurements on a PC.

## Memory and load

| Program | Memory | Load of one core of an i9-13900K, measured | Load of one core of an Orin NX, estimate |
|---|---|---|---|
| Navigation (`navrl_node`) | 39 MB | 9% | 29% |
| Docking and mission (`mission_node`) | 161 MB | 10% | 35% |
| Bridge to the robot (`go2_bridge`) | 13 MB | 4% | 13% |
| FAST-LIO | 144 MB | 8% | 29% |
| Together | 0.36 GB | 31% | about 105% |

Measured in three whole missions with FAST-LIO (`docker/closed_loop.sh --interface livox`). The drivers of the two sensors and the robot's own software are not included. The estimate is rough, hence "one to two cores" above.

FAST-LIO was limited to one thread (`OMP_THREAD_LIMIT=1`), because its build files choose one thread on arm64. On a PC they choose three, and it then takes more than three times as much processor time.

## Computing time of the navigation

`navrl_bench` feeds the navigation with data at the rates of the real sensors: 200,000 lidar points per second, 15 depth images of 848 x 480 pixels per second, 25 commands per second.

| Mean, longest | i9-13900K, measured | arm64 machine of GitHub (Neoverse-N2), slower of two runs | Orin NX, estimate |
|---|---|---|---|
| lidar frame | 3.8 ms, 6.7 ms | 8.4 ms, 13.2 ms | 13 ms, 23 ms |
| depth image | 0.65 ms, 0.9 ms | 1.1 ms, 1.5 ms | 2.2 ms, 3 ms |
| command: map, planner, policy, shield | 0.6 ms, 1.5 ms | 1.2 ms, 3.7 ms | 2.2 ms, 5 ms |
| load of one core | 6% | 13% | 22% |

Both estimates assume that a core of the Orin NX is 3.4 times slower than one of the i9. In the benchmark of 7-zip with one thread, the factor is 3.0 in total and 3.9 for compression alone ([Orin NX at 1.73 GHz](https://github.com/ThomasKaiser/sbc-bench/blob/master/results/87lq.txt): 2379 and 2078 MIPS, our i9: 7214 and 8130 MIPS). There is a reserve: even with a factor of 5, the longest step would take 33 ms, less than the 40 ms between two commands.

A command takes longer when people are close to the robot. In simulated rooms with three people who walked around, the longest of 31,000 commands took less than 5 ms on the i9, so about 15 ms on the Orin NX.

For comparison, the paper gives these times for NavRL on an Orin NX: 15 ms for static obstacles, 27 ms for moving ones, 7 ms for the policy, 16 ms for the shield ([table III](https://arxiv.org/html/2409.15634v2)). That software uses the GPU and does more: it recognises people in the colour image.

## Measure it on your Jetson

```bash
docker build -t navrl-go2 -f go2/docker/Dockerfile --target robot .
docker run --rm navrl-go2 ros2 run navrl_go2 navrl_bench
```

It takes less than a minute. "longest" should stay below 40 ms, the time between two commands. `docker stats` shows the memory and load of the running container. If the computer is too slow, choose a faster power mode with `sudo nvpmodel -m 0`, or set `camera.enabled: false` to see what the camera costs.

## What makes it small

- **No PyTorch on the robot.** The policy is a file of 0.7 MB. The C++ code evaluates it in 0.07 ms on an i9. Its outputs differ from those of PyTorch by at most 0.000002.
- **No detector for people.** Moving things are found in the map: something appears where the space was free before. This needs no GPU and works all around, not only in the view of the camera. It cannot tell a person from a trolley.
- **The map is small**: 16 m x 16 m around the robot, up to 1.7 m high. Only voxels on new rays are computed.
- **FAST-LIO publishes no map.** With its own settings, it adds one frame per second to a list that is never emptied, and sends the whole list every second. In a mission of one minute this makes no difference (149 instead of 147 MB), but it goes on as long as the robot runs. [`fast_lio_mid360.yaml`](../go2/ros2/navrl_go2/config/fast_lio_mid360.yaml) switches it off.
- **Colour images are received only while the robot looks for its dock**, and the search for tags uses one thread. OpenCV would use all cores for it. That is not faster (0.5 ms per image on an i9), but cost 13 times as much processor time.

Training does not run on the Jetson. It is done on a PC ([README](../README.md#getting-started-with-the-training)), and `go2/tools/export_policy.py` converts the result.

## Tested on arm64

The [workflow](../.github/workflows/go2-arm64.yml) builds the image for the robot on an arm64 machine of GitHub, runs the unit tests there and lets the simulated robot do a whole mission with FAST-LIO, and another one with [the SLAM and the route planner of CMU](go2-cmu.md). In the last ten runs, all tests passed, and the robot completed its mission and docked at the first attempt. The mission with CMU's programs has been part of the last four. There, too, the robot docked at the first attempt, and its position was off by 13 cm at most. An earlier version had failed in one of three runs, because the robot could not [turn beside a box](go2-docking.md#how-it-docks). The workflow is started by hand (`gh workflow run go2-arm64.yml`), because it uses 20 to 30 minutes of GitHub Actions.

Its log also shows the processor time of each node. These values are higher than they would be on the robot. The two cores have to compute the simulation as well, which runs at only a quarter to a third of real time there, and the nodes use extra time while they wait for the simulated clock.
