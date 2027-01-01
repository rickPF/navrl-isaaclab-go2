# The Go2 with CMU's autonomy stack

[CMU's autonomy stack for the Go2](https://github.com/jizhang-cmu/autonomy_stack_go2) is made for the robot as it is sold: its SLAM uses the lidar in the head of the Go2 (the L1). Two parts of it work together with [the navigation of this repository](go2.md):

| Part of CMU's stack | What it does here | Start it with |
|---|---|---|
| SLAM (a version of Point-LIO) | gives the position and the lidar points, so that no Mid-360 is needed | `cmu_slam:=true` |
| route planner (FAR Planner) | finds the way through a building. The map of our navigation reaches 8 m | `cmu_route:=true` |

Our navigation takes the place of CMU's local planner and path follower. **Do not start those two at the same time**: they also send commands to the robot.

**The real programs of CMU ran in these tests, but the robot was simulated.** One test used [real data](#with-the-recording-of-a-real-go2): CMU has published a recording of a Go2 that walks around a large room.

## Which one to use

- **Where people walk around, and in corridors, use a Mid-360 and FAST-LIO.** The lidar in the head does not see the people behind the robot, and of those beside it, only the legs ([results](#with-the-slam-for-the-lidar-in-the-head)). In corridors, the position from CMU's SLAM was off by up to 8 m. With FAST-LIO, it was 0.11 m.
- **CMU's SLAM is good enough in one room where nobody walks into the robot**, and to try the navigation on a Go2 without a Mid-360. The D435i is needed in any case.
- **The route planner is worth it in buildings with dead ends that are longer than 8 m**, or for goals in other rooms. In one room it changes nothing. Use it together with a Mid-360.

## Results

Every run is listed in [`go2/results/cmu.csv`](../go2/results/cmu.csv). In the runs called `docks`, the robot docks again and again until the time is up (`timeout`).

### With the route planner, in a building

The robot walks from its dock to a second room and back. A corridor leads straight towards that room, but it is closed at the end, 11 m behind the last junction. Without the route planner, the robot walks into the dead end: the map of our navigation reaches 8 m, and when the robot sees the end, it has already forgotten the junction.

![Top view of the building: without the route planner, the robot stays in the closed corridor; with it, the robot finds the way around to the second room and comes back](figures/go2_cmu_route.png)

*The simulated Go2 with FAST-LIO, a Mid-360 and a D435i. The robot does not know the building before.*

| | Reached the second room | Back on the dock and charging | Time for the whole mission (median) |
|---|---|---|---|
| with the route planner | 8 of 8, after 58 s (median) | 8 of 8 | 126 s |
| without it | 0 of 8. After 143 s, the mission gave up this goal and went on with the next step | 7 of 8. The robot fell once | 189 s |

In one room, where our navigation sees everything itself, the route planner did no harm: all 8 missions between two people were completed, 4 with people who stop for the robot and 4 with people who do not look at it.

### With the SLAM for the lidar in the head

**It works as long as nobody walks into the robot.** The robot leaves its dock, walks to three points in a room with obstacles and two people, docks and charges. Completed missions:

| People in the room | With CMU's SLAM and all ROS nodes | Quick simulation, lidar in the head | Quick simulation, Mid-360 |
|---|---|---|---|
| nobody | 7 of 8 | 97 of 100 | 100 of 100 |
| two people who stop while the robot is close in front of them | 8 of 8 | 96 of 100 | 297 of 300 |
| two people who do not look at the robot | 4 of 8 | 48 of 100 | 291 of 300 |

*A D435i was used in all of them. The quick simulation has the same robot, sensors and people, but no ROS nodes, and it only imitates the errors of the SLAM. With all ROS nodes, the robot touched a thin pole once. The other four missions failed because a person and the robot touched. In 12 of these 24 missions, the route planner ran as well.*

In 51 of the 52 missions that failed with people who do not look, the robot and a person touched. In 38 of them, the person walked into the robot. The reason is what this lidar sees: in front, its view ends 15 degrees above the horizon, at the sides at the horizon, and behind the robot, it sees nobody at all. So the navigation knew where a walking person was in this share of the time (within 4 m):

| | In front | Beside | Behind |
|---|---|---|---|
| lidar in the head and D435i | 90% | 70% | 6% |
| Mid-360 and D435i | 97% | 98% | 100% |

**In one room, the position is good enough, also for docking.** In the 24 missions, it was off by 1 to 5 cm on average and by 16 cm at most. In 100 dockings one after the other, the robot docked at the first attempt each time, in 17 s (median), at most 2.2 cm to the side of the right place and 3.0 cm along. This only works because the robot [counts on its own steps](go2-docking.md#how-it-docks) in front of the dock.

Even in one room, the position can slip along a bare wall. This happened in 2 of the 24 runs with these dockings, by up to 0.8 m. The robot docked all the same, because it sees the tag.

**In corridors, the position is not reliable.** This is the way through the building as above, now with CMU's SLAM and its route planner. The robot walked through each of eight buildings three times with furniture in the corridors and twice without:

| Position from | Walls of the corridors | Reached the second room | Reached it and came back to its dock | Largest error of the position in a walk (median, worst) |
|---|---|---|---|---|
| FAST-LIO with the Mid-360 | bare | 8 of 8 | 8 of 8 | 0.07 m, 0.11 m |
| CMU's SLAM with the lidar in the head | with pillars and cupboards | 15 of 24 | 11 of 24 | 0.8 m, 6.0 m |
| CMU's SLAM with the lidar in the head | bare | 11 of 16 | 8 of 16 | 2.6 m, 7.8 m |

- **The position slips along the corridor and jumps.** It changed by more than 0.3 m within a second three to five times per minute, in 84% of the cases along the corridor. The lidar in the head sees only the floor and the lower part of the walls, so it can hardly tell how far the robot goes along a wall. With furniture, the jumps came mostly in the closed corridor, where the robot turns around, and at the junction in front of it. With FAST-LIO, there was none. CMU also writes that the SLAM drifts occasionally, and that the robot can get stuck then.
- **Most of the 21 failures follow from this.** In 4 walks, the robot walked back and forth in the closed corridor, gave up the goal after 143 s and went back to its dock. In 3, it took a place 1.5 to 3.3 m away for the goal. In 4, it touched a wall, a pillar or a box: the walls in the map of our navigation move together with the position. In 4, the time was up before the robot had docked.
- **In the other 6, the robot fell while it changed its direction.** This is a weakness of the simulated gait. On an empty floor, the commands of these walks made it fall again in 65 of 288 repetitions, and the commands of five completed walks with FAST-LIO in 19 of 240. With CMU's SLAM, it changes its direction more often, so it falls more often. A real Go2 walks with the controller of Unitree.

The odometry from the legs of the Go2 could help, because it measures the way along the wall. This is not built yet.

### With the recording of a real Go2

CMU has published [a recording of 130 seconds](https://drive.google.com/drive/folders/1CeAA5aeXCk8Sh3ZuJR7UME6sQZFuaorf) from the lidar in the head of a Go2 that walks around a large room (`smith_hall_2nd_floor.db3`). We played it to CMU's SLAM and to our navigation. The commands went nowhere, of course.

![Map that our navigation made from the recording of a real Go2, and the way of the robot](figures/go2_cmu_recording.png)

*Grey: the obstacles in the map of our navigation. Blue: the way of the robot, from the circle to the square.*

| Question | Result |
|---|---|
| Does the position stay right? | The robot walked 79 m and came back. The SLAM put the end 0.63 m from the start, turned by 0.6 degrees, at the same height |
| Do the data arrive in time? | The poses arrived 64 ms after their time (median), 114 ms at most |
| Does the map contain obstacles that do not exist? | Not in the way of the robot. It walked there, so this way was free. In none of 586 maps was anything in the way that it took on the next 3 m |
| What would our navigation have done? | With goals 2.5 m ahead on the way that the robot really took, it wanted to walk at 0.86 m/s (the robot: 0.72 m/s). It wanted to stand still for 1% of the time. The directions differed by 16 degrees (median), and by more than 45 degrees for 6% of the time |

We played the recording four times. The other values changed little, but the directions differed by 14 to 21 degrees (median), and by more than 45 degrees for 2 to 8% of the time.

Without the calibration of the gyroscope, the SLAM was worse: the height went from -0.6 to +0.1 m, although the floor was level.

You can check a recording of your own robot in the same way, before our navigation moves it for the first time:

```bash
ros2 bag record -o walk /utlidar/cloud /utlidar/imu      # on the robot, while you walk it around with the remote control
docker run --rm -v $PWD:/data navrl-go2:cmu python3 cmu/recording.py /data/walk/walk_0.db3 --calibration /data/imu_calib_data.yaml --picture /data/map.png
```

### Memory and load

| Program | Memory | Load of one core of an i9-13900K, measured | Load of one core of an Orin NX, estimate |
|---|---|---|---|
| SLAM of CMU (`pointlio_mapping`, `transform_everything`) | 0.25 GB | 47% | 160% |
| route planner of CMU (`far_planner`) | 0.17 GB | 20% | 70% |
| our navigation and mission | 0.18 GB | 19% | 65% |

Measured with the recording above, which has the true rates of the lidar and its gyroscope, but no camera. The estimate assumes the same factor as [here](go2-jetson.md#computing-time-of-the-navigation) (3.4). Together, that is about three of the eight cores of an Orin NX.

## Installing

```bash
docker build -t navrl-go2 -f go2/docker/Dockerfile --target robot .
docker build -t navrl-go2:cmu -f go2/cmu/Dockerfile --build-arg BASE=navrl-go2 go2/cmu
```

The Dockerfile downloads CMU's repository (version `43d5f54` of 18 February 2026) and builds six of its packages. No code of it is contained here. It has no licence for the whole repository. Most of its packages are marked as BSD in their `package.xml`, without the text of the licence. The SLAM comes with the text of the GPL 2.

## Starting it on the robot

Everything in [Getting started on the robot](go2.md#getting-started-on-the-robot) applies here, too. The differences:

1. Use the image `navrl-go2:cmu`, and mount a folder of the robot to `/root/Desktop`, for example with `-v $PWD/my:/root/Desktop`. CMU's programs keep the calibration of the lidar's gyroscope there.
2. Calibrate that gyroscope once for each robot. **The robot stands still for 15 seconds and then turns on the spot for 20 seconds.** It needs some free space, and nothing else may send commands to it at the same time:

   ```bash
   ros2 run calibrate_imu calibrate_imu
   ```

3. Start it with one of these commands:

   ```bash
   ros2 launch navrl_go2 go2.launch.py drivers:=true cmu_slam:=true params:=/my/go2.yaml bridge:=false      # the lidar in the head and a D435i
   ros2 launch navrl_go2 go2.launch.py drivers:=true fast_lio:=true cmu_route:=true livox_config:=/my/mid360.json params:=/my/go2.yaml bridge:=false      # a Mid-360 and a D435i, with the route planner
   ```

   `cmu_slam:=true` and `cmu_route:=true` can also be used together.

4. Wait for 20 seconds before you send a goal. CMU sometimes saw data that came more than a second late in the first 10 to 20 seconds. Turn the robot with the remote control: in RViz, it must turn at the same moment.

With `cmu_route:=true`, send your goals to `/goal_point` (type `PointStamped`, frame `map`), for example with CMU's tool "Goalpoint" in RViz. The points of the route go to our navigation through `mission_node`. A goal on `/way_point` or `/goal_pose` still goes straight to our navigation. The steps `goto` and `dock` of a mission use the route planner, too.

**If the robot stands still although it has a goal, the route planner has found no way.** In a mission, it starts its map anew by itself after 8 seconds. For a goal that you have sent yourself, press "Reset Visibility Graph" in CMU's RViz, or do it with this command, and send the goal again:

```bash
ros2 topic pub --once /reset_visibility_graph std_msgs/msg/Empty
```

## What had to be adapted

| What did not fit | What was changed |
|---|---|
| The route planner sends its next point five times per second. Our navigation started its plan over each time and never noticed that it did not get on. | A point within 1 m of the one before counts as the same goal. |
| The route planner goes on sending points while the robot docks. | `mission_node` passes them on only while the robot is on its way. |
| The route planner expects the robot to come within 0.25 m of a goal, but our navigation stops at 0.3 m. It also moves goals that are near an obstacle by up to 1 m. | Its tolerance is 0.4 m, and on the last metre, our navigation gets the goal of the mission itself. |
| CMU's terrain analysis takes the lowest points that it sees in a place for the floor. A Mid-360 on the back does not see the floor beside a wall. So the lower part of the wall was taken for the floor, and there were holes in the walls of the route planner's map. In 2 of 4 walks through the building, it changed its mind every second and never got to the second room. | The terrain analysis is not used. Our navigation knows where the floor is, and sends the route planner each point together with its height (`/navrl/cloud`). |
| Places without points are obstacles for the terrain analysis. This is meant for holes and stairs. But the lidar in the head does not see the floor behind the robot. So there were obstacles around the robot that did not exist, and in 3 of 4 walks through the building, the route planner found no way any more. | The same. |
| The route planner takes a wall away if rays pass where it was and no point lies near them. The lidar in the head gives only 1400 points per frame, so walls got holes. | `/navrl/cloud` contains what the lidar saw in the last two seconds. |
| The route planner crashes if the first points that it gets contain no floor. | The first point of `/navrl/cloud` is always the floor under the robot. |
| If the route planner finds no way, it sends the place of the robot once, and then nothing more. After a jump of the position, there were walls in its map where nothing is. In 4 of 16 walks through corridors with bare walls (`building_no_reset` in [the results](../go2/results/cmu.csv)), the robot stood still for 38 to 94 seconds. | After 8 seconds without a way, `mission_node` lets it make its map anew (`/reset_visibility_graph`) and sends the goal again. In the 16 walks with bare walls [above](#with-the-slam-for-the-lidar-in-the-head), this happened twice, and the robot never stood still for more than 10 seconds. |
| The stamps of the SLAM are ahead of the clock of the computer (by about 0.07 s in the simulation), but those of the camera are not. | `navrl_node` measures the difference. |
| After a way through corridors, the position that CMU's SLAM gives is wrong by up to 8 m. The robot then stood in front of its dock with the tag in view, but it only looked for the tag after it had arrived at the point where it expected the dock. This point was behind the wall. | The robot looks for the tag already on the last 8 m of its way ([details](go2-docking.md#how-it-docks)). |
| When the robot looks at its dock, the lidar in its head sees little more than the floor and the wall. The position along the wall changed by 10 cm (median of 100 dockings), and once by 63 cm, without the robot moving that way, and the robot swung from side to side. | While it docks, the robot counts on its own steps along the wall ([details](go2-docking.md#how-it-docks)). |

## Not checked

- **A real robot under the control of these programs.** Only the recording is real, and nobody reacts to the commands there.
- **CMU's SLAM on a computer with Ubuntu 22.04 and ROS 2 Humble at the robot.** [Their description](https://github.com/jizhang-cmu/autonomy_stack_go2) says that the data of the robot came more than a second late on an external computer with this combination. On the robot, they use Ubuntu 20.04 with ROS 2 Foxy. Our image contains Humble. So check the delay first, as in step 4 above.
- **The load of a real Jetson** with CMU's programs. They build on arm64, and the simulated robot completed [a mission with them there](go2-jetson.md#tested-on-arm64), on a machine of GitHub.
- **Stairs, ramps and several floors.** The route planner can handle them according to its authors. Our navigation cannot.
