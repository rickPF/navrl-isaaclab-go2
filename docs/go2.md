# NavRL on a Unitree Go2 with a Mid-360 and a D435i

NavRL's released policy walks a Go2 to a goal between furniture and people. The Mid-360 and the D435i feed one obstacle map. The program is written in C++, runs on the CPU, and needs 0.4 GB of memory together with FAST-LIO, so it fits a Jetson Orin with 16 GB ([details](go2-jetson.md)). The robot can also dock and charge as part of a mission ([details](go2-docking.md)).

**All tests were made in simulation. No real Go2, Mid-360, D435i or Jetson was available.** The simulation publishes the same ROS topics as the real drivers and the robot. FAST-LIO, the policy and all nodes run in it as they would on the robot. What only the real robot can show is listed [at the end](#not-checked).

## Two sensors, one map

The two sensors miss different things:

| | Mid-360 on the back, tilted down by 13 degrees | D435i in front of the head, tilted down by 10 degrees |
|---|---|---|
| Sees | all around, 7 degrees below to 52 degrees above its own plane | 87 x 58 degrees to the front |
| Misses | everything low beside and behind the robot; glass | everything outside its view, and what is closer than 0.25 m; beyond 3.5 m, its depth is too noisy to be used here |
| Lowest obstacle seen 1 m ahead | 0.09 m (mounted level: 0.32 m) | any; it sees the floor from 0.43 m on |
| Data | 200,000 points per second, 10 frames per second | 15 images per second |

What happens when two sensors write into one map without care: one of them erases what only the other can see. NavRL's own ROS 2 map has this problem ([details and a patch](navrl-two-sensors.md)). The map in [`go2/core/fusion_map.hpp`](../go2/core/fusion_map.hpp) follows these rules:

1. **Each ray starts at the sensor that measured it**, at the pose of that moment. The points of a lidar frame are corrected for the motion during the 0.1 s.
2. **No measurement is not free space.** A pixel without depth is often a surface that is too close.
3. **A voxel that one sensor has just hit is not cleared by the other one** for half a second.
4. **What no sensor looks at is remembered** for a minute. A low box that has left the view of the camera is still there when the robot turns.
5. **A ray clears a place only at the height at which it passes.** When the robot turns away from a low box, the lowest rays of the lidar pass just above it. They say nothing about the box. Without this rule, boxes of 12 to 16 cm that the robot had seen and that were still within 1.5 m were more than half missing in the map for 34% of the time. Now it is 1% (56 missions each).
6. **Things that appear in space that was free before are moving.** They are tracked over both sensors and given to the policy as moving obstacles with a velocity. The map forgets them soon after they are gone.
   - Often a post or another person hides a part of somebody. The tracker takes that into account. Otherwise, the position and the velocity would be wrong. A group of points that is wider than a person (0.7 m) is taken for two people.
   - In the open, no ray comes back from beside or behind a person, so little space there is known to be free. Points that are new in such a place belong to a moving obstacle if one has just arrived there. They do not if they are next to something that stands: then they show more of a pillar or a wall.
7. **What leaves, leaves completely.** Close to the robot, both sensors see only the middle of a person. When the middle is gone, the map also drops the feet and the head, although no ray can reach these places. Without this rule, the robot sometimes could not turn, because the feet of somebody who had stood beside it were still in the map.

The heights in the map are measured from the floor, which is found in the data. So the map stays right when the odometry drifts in height or when the robot walks up a ramp.

After the map, three steps choose the velocity, 25 times per second:

1. A planner (A*) gives a point some metres ahead.
2. NavRL's policy chooses a velocity to that point.
3. A safety shield replaces this velocity by the nearest one with which the robot
   - **can brake** before each static obstacle and before the place where a person is now, and does not get in the way of people who walk on as they do. Where it is already too close to something, for example because a person has stopped right beside it, it takes no velocity that brings it closer still.
   - **can still get away half a second later**, to a place close by that nobody will cross in the next 4 s. People walk as fast as the robot, and some do not look. Without this check, the robot walked into places between people and furniture that it could not leave any more when somebody came ([how much it helps](go2-docking.md#missions)).
   - **can still get away if somebody who has just stopped near it starts to walk towards it.** If no velocity allows this, it accepts one that passes the other checks. After 3 s, it expects people who stand to stay.

If no velocity leaves a way out, the robot moves at once to where people come least close, even if that is away from its goal.

While the robot waits at its goal, docks or leaves its dock, it stays where it is and lets people pass. If somebody would walk into it within 2 s all the same, it steps aside: it takes the shortest way to a place that nobody will cross ([how much that helps](go2-docking.md#missions)).

The robot walks slowly (0.25 m/s) to where no sensor has seen the floor yet. That happens when it leaves for a goal behind it: a low box may stand there unnoticed. In 200 [missions](go2-docking.md#missions), the robot touched a low box 8 times without this rule, and once with it.

## How well it works

The simulated robot had to walk 12 m through a field of obstacles. A walk counts as a success if the robot arrives without touching anything and without falling. All sensors were tested in the same scenes, with 100 walks each, or 300 where people do not look at the robot (D435i only: 100).

![Success with each sensor](figures/go2_sensors.png)

"People who wait" stop while the robot is close in front of them. "People who do not look" walk on as if the robot were not there; there are four or five of them on the 12 m, and they come from all sides.

- **Where people wait for the robot, it arrived in 198 of 200 walks with both sensors**: 98 of 100 between people, and all 100 in the mixed scenes. It fell once, and once somebody touched it when three people stopped around it at the same time.
- **The D435i alone is not enough among people.** It sees only the front.
- **With a tilted Mid-360, the camera changes little in these scenes.** The lidar alone and both sensors differ by less than the test can resolve.
- **With a level Mid-360, the camera is essential**, because the lidar does not see low things close in front of the robot:

| Mid-360 | Low boxes: Mid-360 only | both | Everything, people do not look: Mid-360 only | both |
|---|---|---|---|---|
| tilted by 13 degrees | 99% | 100% | 93% | 92% |
| level | 53% | 98% | 63% | 93% |

So there are two ways to see low obstacles: tilt the lidar, or add the camera. With both, the robot does not depend on the camera for this, and it can go on when the camera fails (see below). [Docking](go2-docking.md) needs the camera in any case.

Most collisions with people who do not look happen because they walk into the robot (50 of 57 with the Mid-360 or both sensors). Told exactly where they are and how fast they walk, the robot succeeds more often: in 98 instead of 94 of 100 walks between people, and in 99 instead of 92 of 100 in the mixed scenes. The difference comes mostly from people who have just started to walk or turned around: the measured velocity follows with a delay of a few tenths of a second.

### When something goes wrong

Both sensors, people who do not look at the robot:

| What happens | People | Everything mixed |
|---|---|---|
| nothing | 96% | 92% |
| the camera stops after 6 s | 95% | 92% |
| the camera is mounted 1 cm and 1 to 1.5 degrees away from where the software thinks | 92% | 94% |

Differences of less than 10 points are within the range of chance here (100 walks each).

- **Without the camera, the robot goes on at the same speed.** With a limit of 0.4 m/s (`slow_without_camera: 0.4`), it collided in 4 instead of 13 of these 200 walks. But the walks took twice as long, and in 17 of them it did not arrive within a minute. If your lidar is mounted level, set this limit in any case: then nothing sees low obstacles close to the robot.
- **Without the lidar or the odometry, the robot stops.** In 28 walks in the mixed scenes in which the lidar stopped after 6 s, it stood still from then on. In 4 of them somebody walked into it later.

## Mounting and wiring

**Mid-360**
- On the back, tilted forward by about 13 degrees, so that it looks over the head at the floor. A level mount misses everything lower than 0.32 m at 1 m, and the result with the lidar alone gets much worse (table above).
- Supply: 12 V from the expansion dock (12 V, 3 A). **Do not connect it to the battery voltage of the Go2**: that is 28 to 33.6 V, and the Mid-360 allows 9 to 27 V.
- It needs 6.5 W, up to 14 W for a short time in the cold.
- Network: Ethernet to the expansion dock. Its address is 192.168.1.1xx, where xx are the last two digits of the serial number.

**D435i**
- In front of the head, tilted down by about 10 degrees. Nothing of the robot may be in its view.
- USB 3 to the expansion dock. A USB 2 cable works, but at lower rates.

**Measure both mounts** and write them into [`go2.yaml`](../go2/ros2/navrl_go2/config/go2.yaml): position in metres from the middle of the trunk, angles in degrees. An error of 1 degree moves a point at 3 m by 5 cm. In the simulation, errors of 1 cm and 1 degree did not matter (table above). To check them: show `/navrl/map` in RViz and stand the robot in front of a wall. Both sensors must put the wall into the same cells, and the floor must be empty.

## Getting started on the robot

Build the image on the Jetson (or on another arm64 machine). It contains the nodes, FAST-LIO and the drivers of both sensors:

```bash
docker build -t navrl-go2 -f go2/docker/Dockerfile --target robot .
```

The base is ROS 2 Humble. The host may run another Ubuntu, for example the 20.04 of the expansion dock.

Set the address of your lidar (`ip`) and of the Jetson (`*_ip`) in a copy of [`mid360.json`](../go2/ros2/navrl_go2/config/mid360.json), then start everything with your files in `$PWD/my`. Replace `eth0` with the interface that has the address 192.168.123.x:

```bash
docker run -it --rm --network host --privileged -v /dev:/dev -v ~/.ros:/root/.ros -v $PWD/my:/my \
  -e CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="eth0" priority="default" multicast="default"/></Interfaces></General></Domain></CycloneDDS>' \
  navrl-go2 ros2 launch navrl_go2 go2.launch.py drivers:=true fast_lio:=true livox_config:=/my/mid360.json params:=/my/go2.yaml bridge:=false
```

`bridge:=false` means that the robot does not move. Do these checks first:

1. The robot stands on level ground when FAST-LIO starts. Its coordinates begin with the tilt of the sensor at that moment.
2. The log shows no error of the drivers. `bind failed` means that the Jetson does not have the address that `mid360.json` gives as `*_ip`. `No RealSense devices were found!` means a missing camera or no access to USB.
3. `ros2 topic hz /Odometry` shows 10 Hz, and `/diagnostics` has no warning.
4. Push the robot 2 m forward by hand or walk it with the remote control. `/navrl/odom` must show 2 m forward and no change in height.
5. Look at `/navrl/map` in RViz (frame `map`) while a person walks around the robot. The person must be in `/navrl/obstacles` with an arrow in the direction of walking.
6. Send a goal with the RViz tool "2D Goal Pose" and look at `/cmd_vel`.

Then start without `bridge:=false`, in a large room, with the remote control in your hand. Begin with `v_max: 0.4`.

### Time

All data must carry the time of one clock. Without PTP or GPS, the driver of the Mid-360 uses the clock of the Jetson at reception, and so does the driver of the D435i. So nothing has to be set up if both are connected to the same Jetson. If you use PTP for the lidar, the clock of the Jetson must follow it, too.

### Topics

| Input | Type | From |
|---|---|---|
| `/livox/lidar` | `livox_ros_driver2/CustomMsg` or `PointCloud2` | Mid-360 |
| `/livox/imu` | `Imu` | Mid-360; the gyroscope fills the gaps between the poses |
| `/Odometry` | `Odometry` | FAST-LIO, 10 Hz |
| `/camera/camera/depth/image_rect_raw`, `camera_info` | `Image` | D435i |
| `/camera/camera/color/image_raw`, `camera_info` | `Image` | D435i, only for docking |
| `/goal_pose` or `/way_point` | `PoseStamped`, `PointStamped` | you |
| `/goal_point` | `PointStamped` | you, only with [the route planner of CMU](go2-cmu.md) |
| `/stop`, `/speed` | `Int8`, `Float32` | you: 1 stops the robot; the highest speed in m/s |

| Output | Content |
|---|---|
| `/cmd_vel` | velocity, 25 Hz. `go2_bridge` passes it on to the sport service of the Go2 |
| `/navrl/state` | 0 no goal, 1 on the way, 2 arrived, 3 stopped because data are missing, 4 steps aside for somebody |
| `/navrl/map`, `/navrl/path`, `/navrl/obstacles` | for RViz |
| `/navrl/odom` | position of the body in the frame `map` |
| `/navrl/cloud` | for a route planner, 5 Hz: what the lidar saw in the last two seconds, one point per 10 cm, in the frame `map`, with the height above the floor as `intensity`; without moving obstacles and without what is higher than 0.6 m |
| `/diagnostics` | rates and ages of all inputs |

**After it has arrived, the robot may start to walk again at any moment**, to get out of somebody's way. Send 1 to `/stop` before you work on it. With `step_aside: false` in `go2.yaml`, it stands still in any case. Without a goal (state 0), it never moves by itself.

### With another odometry or the autonomy stack of CMU

- **[CMU's autonomy stack for the Go2](go2-cmu.md)** can give the position without a Mid-360 (`cmu_slam:=true`) and find the way through a building (`cmu_route:=true`). We ran its programs together with this navigation.
- **Another odometry** works if it gives poses and points in one level frame, for example as `/state_estimation` and `/registered_scan`:

  ```bash
  ros2 launch navrl_go2 go2.launch.py params:=$(ros2 pkg prefix navrl_go2)/share/navrl_go2/config/go2_registered.yaml \
    odometry:=/state_estimation points:=/registered_scan
  ```

  Do not start another local planner at the same time: it would also publish `/cmd_vel`.

## What is where

| Path in `go2/` | Content |
|---|---|
| `core/` | map, tracker, planner, policy, shield, navigator (C++, needs only Eigen) |
| `python/navrl_go2/` | markers, docking, missions |
| `ros2/navrl_go2/` | nodes, launch file, settings |
| `docker/` | image for the robot, image with the simulation |
| `cmu/` | image with [the SLAM and the route planner of CMU](go2-cmu.md), check of recordings from a real robot |
| `sim/` | simulated Go2, sensors, people; all measurements |
| `results/` | the outcome of every single walk, docking and mission (CSV); `sim/report.py` makes the tables and the figure from them |
| `tests/` | unit tests |
| `upstream_check/` | comparison with NavRL's own map |

Try it without a robot:

```bash
docker build -t navrl-go2:sim -f go2/docker/Dockerfile --target sim .
docker run --rm navrl-go2:sim docker/closed_loop.sh --interface livox --person careful    # a whole mission, with FAST-LIO
docker run --rm navrl-go2:sim python3 -m pytest -q tests
docker run --rm navrl-go2:sim python3 -m sim.batch --kinds mixed --n 20 --jobs 8 "both sensors=both"
```

## Limits

- **Low things beside and behind the robot are not seen** by either sensor. The map remembers those that were seen before, and the robot walks slowly to where nothing has been seen yet. Still, with both sensors, it touched a low box in 2 of 300 walks in the mixed scenes.
- **Things lower than 0.35 m are always taken as static.** A cat or a rolling ball is avoided where it is, not where it goes.
- **In the open, the map can keep a person who has stood behind the robot** for up to a minute after he or she has left. No ray comes back from there that could show that the place is free. In a room, the walls send the rays back.
- **It does not see holes and stairs down.** The robot must not get near them.
- **The shield does not stop people from walking into the robot.** It keeps 0.15 m to them and gives way as far as it can, but people walk faster than it can step to the side (0.6 m/s), and its estimate of their velocity is a few tenths of a second late ([how often it is hit](go2-docking.md#missions)).
- **It needs a separate odometry.** When that jumps, the map is wrong until the next frames. The robot stops 0.5 s after the last lidar frame, and 0.65 s after the last pose of the odometry (0.3 s if it does not get the gyroscope).
- **Glass and mirrors** are not detected by either sensor.

## Not checked

- The real robot. The simulated Go2 walks with a policy that we trained for this purpose, not with the controller of Unitree. The simulated one falls sometimes, for example when it changes direction or turns on the spot (20 times in the 6,306 walks, dockings and missions with a Mid-360 or a D435i). The real controller will behave differently.
- Real people. The simulated ones are upright cylinders, 0.5 m wide, and they walk through each other. In a separate test, a figure that swung its arms and legs was followed as one person, too. But its hands and feet reached out of the outline that the robot assumed: by 0.1 m on average, and by more than 0.2 m for 12% of the time while it walked. The robot keeps 0.15 m to this outline (`margin_moving`), so a hand or a foot may touch it. In rooms with two people who did not look, people with arms and legs touched the robot about as often as the cylinders did (20 and 22 times in 400 minutes each).
  - **A larger distance is worth a try with real people.** With `margin_moving: 0.3`, it was 12 and 11 times in these rooms. Missions and dockings worked as well as before. But in the walks with people from all sides, it did not help: 15 instead of 11 collisions in 280 walks. So the default is still 0.15 m.
- The real sensors: reflections, sunlight, dust, vibrations, the true scan pattern of the Mid-360. Also not tested is whether they disturb each other. Both send out infrared light, but at different wavelengths (850 nm for the D435i, 905 nm for the Mid-360), so we expect no problem.
- The interface to the sport service. The bridge sends the documented requests (Move, StopMove, StandDown, StandUp, BalanceStand), and the simulated robot obeys them.
- The computing time on a real Jetson ([estimate and how to measure it](go2-jetson.md)).
