# Docking and missions of the Go2

The Go2 finds its dock by an AprilTag, walks onto it, lies down and checks that the battery is charging. If not, it gets up and tries again. Docking is one step of a mission, next to going to a point, waiting and charging. ArUco markers work as well.

![The simulated Go2 leaves its dock, walks to three points between obstacles and people, docks and charges](figures/go2_mission.gif)

*A mission in the simulation, five times as fast. Red: people. Orange: low boxes. Top right: the image in which the robot looks for its dock.*

It was tested in simulation only. There, 448 of 450 dockings worked after the position had been taught. Nobody was near the dock, or a person who waited for the robot. In 95% of them, the robot lay within 2.3 cm along its body, 1.9 cm across and 2.6 degrees of the right place. **Whether that is accurate enough depends on the charger**: the tests assume contact within 4 cm, 3 cm and 6 degrees. We found no published tolerance for Unitree's charging station, and it was not available for a test.

**It steps aside for people who do not look.** At a waypoint and in front of its dock, the robot waits until people have passed. If somebody would walk into it all the same, it gets out of the way, and then it goes on with what it was doing. With a person who crossed in front of the dock again and again without looking, 195 of 200 dockings worked. When the robot was not allowed to step aside, it was 43, because this person walked into it.

![The same moment of a mission twice: without stepping aside, a person walks into the robot; with it, the robot gets out of the way and goes back](figures/go2_step_aside.gif)

*The same moment of a mission, without and with stepping aside. The people (red) do not look at the robot.*

## Setting up a dock

1. **Print the markers.** This writes a drawing in true size for the markers of a mission file:

   ```bash
   cd go2 && PYTHONPATH=python python3 -m navrl_go2.board config/mission_example.yaml out/
   ```

   Print it at 100%, measure the edge of the black square, and glue it onto a flat, matt board. One tag of 16 cm is enough. Two tags side by side are also possible (`markers` in the mission file).
2. **Place the board** upright, 0.75 m in front of the middle of the robot when it lies on the charger. It must not move relative to the charger. The middle of the tag is 0.30 m above the floor.
3. **Keep 1.2 m free** behind the robot. It walks straight back when it leaves the dock or tries again. If the charger is a raised plate, make it at least 0.6 m wide (the simulated one is 1 cm high). On a plate of 0.5 m, a foot once slipped off the edge, and the robot moved 8 cm to the side.
4. **Teach the position.** Lay the robot onto the charger by hand so that it charges, then:

   ```bash
   ros2 service call /mission/teach std_srvs/srv/Trigger
   ```

   The robot gets up, looks at the tag for three seconds and lies down again. The result is written to `~/.ros/navrl_go2_dock.yaml` and is used from then on. The robot has to be on the same spot when it lies down again, so check that it still charges.

Teaching matters more than a careful measurement of the camera mount. All constant errors (mount and intrinsics of the camera, position of the tag, how the robot moves while it lies down) are contained in the taught position and cancel out. In the simulation, the camera was mounted wrong by about 1 cm and 1 degree in each direction, different in each run:

| | Docked | At the first attempt | Time | In 95% of the dockings within (along, across, turn) |
|---|---|---|---|---|
| taught | 199 of 200 | 196 | 26 s | 2.2 cm, 1.8 cm, 2.6 degrees |
| taught, a person crosses in front of the dock and waits for the robot | 199 of 200 | 196 | 28 s | 2.3 cm, 1.9 cm, 2.6 degrees |
| taught, a person crosses there without looking at the robot | 195 of 200 | 194 | 28 s | 2.2 cm, 1.9 cm, 2.5 degrees |
| the same, but the robot may not step aside (`step_aside: false`) | 43 of 200 | 43 | 27 s | 1.9 cm, 1.7 cm, 2.6 degrees |
| taught, two tags | 50 of 50 | 50 | 26 s | 2.0 cm, 2.0 cm, 2.5 degrees |
| not taught | 99 of 100 | 31 | 51 s | 3.9 cm, 2.5 cm, 3.8 degrees |

The robot started 2 to 5 m in front of the dock and looked in any direction. The time is the median from there until it charges. The person walked back and forth between the robot and the dock, and passed about 1 m in front of the place where the robot has to lie. A person who waits stops while the robot is close in front of them. A person who does not look walks on as if the robot were not there. This is why the dockings failed:

- The person who does not look walked into the robot: 157 times if the robot may not step aside, and 4 times if it may. In two of these four runs, the person already touched it when the test began. In the other two, the person had stopped within 2 m of the robot and started to walk again only 2 to 3 s before.
- Four times, it was something else: the robot fell twice, once it was not charging after three attempts (not taught), and once it slowly drifted into the person who waited right beside it. The simulated robot does not stand quite still, because it steps on the spot.

## Missions

A mission is a YAML file, for example [`go2/config/mission_example.yaml`](../go2/config/mission_example.yaml):

```yaml
frame: dock                  # x points from the dock into the room, y to the left when looking into the room
dock:
  markers: [{id: 0, size: 0.16, y: 0.0, z: 0.30}]
battery: {low: 25, resume: 80}
steps:
  - undock
  - goto: [4.0, 1.5]
  - goto: [6.5, -2.0, 90]    # with a heading in degrees
  - wait: 3                  # seconds
  - dock
  - charge: 65               # until 65 %
```

| Step | What the robot does |
|---|---|
| `undock` | gets up, walks 1.2 m back and measures where the dock is |
| `goto: [x, y]` or `[x, y, heading]` | walks there with NavRL. If it does not arrive in 30 s plus 5 s per metre, it logs that and goes on with the next step |
| `wait: s` | stands still. If it had to step aside for somebody, it goes back and waits for the rest of the time |
| `dock` | walks to a point in front of the dock, looks for the tag, docks. On the last 8 m of the way, it already looks for the tag |
| `charge: %` | lies on the dock until the battery has this charge |

- `battery`: below `low`, the robot leaves the current `goto` or `wait`, docks, charges to `resume` and goes on where it was.
- `repeat: 5` does all steps five times.
- With `frame: odom`, the coordinates are those of the odometry, and `dock: {pose: [x, y, heading]}` says roughly where the dock is.
- With `frame: dock`, the mission begins on the dock. Each docking measures the dock again and so removes the drift of the odometry.

Start and stop:

```bash
ros2 launch navrl_go2 go2.launch.py mission:=/path/to/mission.yaml    # add autostart:=true to begin at once
ros2 service call /mission/start std_srvs/srv/Trigger                 # also: stop, dock, undock, teach
ros2 topic echo /mission/status
```

In the simulation, the robot completed all 100 missions in a room without people. In the others, two people walked back and forth across the room, and the robot had to pass between them. Whether it completed the mission depended on how they behave:

| Two people who | Missions completed | The others ended because |
|---|---|---|
| wait while the robot is close in front of them | 297 of 300 | the robot fell (2) or touched a low box (1) |
| do not look at the robot | 291 of 300 | the robot fell (5), or a person walked into it (4) |
| do not look, and the robot does not keep a way out (`shield.exit_time: 0`) | 279 of 300 | a person walked into the robot (15), the robot touched a low box (3) or fell (3) |
| do not look, and the robot may not step aside (`step_aside: false`) | 176 of 300 | a person walked into the robot (121), the robot fell (2) or walked into a person (1) |

**Two rules help with people who do not look.** On its way to a waypoint, the robot [keeps a way out](go2.md#two-sensors-one-map). While it waits, docks or leaves its dock, it steps aside. This is how often people and the robot collided, for each minute in which the robot did this:

| | Walking to a waypoint and turning there | Waiting there | Docking | Leaving the dock |
|---|---|---|---|---|
| with both rules | 0.03 (4 in 148 min) | 0 (0 in 16 min) | 0 (0 in 169 min) | 0 (0 in 54 min) |
| without a way out | 0.08 (11 in 140 min) | 0 (0 in 15 min) | 0.02 (4 in 161 min) | 0 (0 in 53 min) |
| without stepping aside | 0.37 (42 in 114 min) | 0.62 (7 in 11 min) | 0.31 (34 in 109 min) | 0.85 (39 in 46 min) |

![The same moment of a mission twice: without a way out, the robot walks on between a person and a box, and the person walks into it; with it, the robot stays away from the box and passes behind the person](figures/go2_way_out.gif)

*The same moment of a mission, without and with the way out. The people (red) do not look at the robot.*

- **What the way out costs**: the robot waits or makes a detour more often. Its ways to the waypoints took 29.3 s per mission instead of 28.3 s (mean of the 271 missions that it completed both with and without this rule).
- **What remains**: before each of the four collisions, the two people had walked through each other, which only simulated people can do. One to two seconds later, one of them walked into the robot.

In 100 of each 300 missions, the battery ran low on the way, so that the robot had to charge in between. With people who wait, it docked at the first attempt in 389 of 394 cases. It stopped 29 cm from the waypoints (median, 49 cm at most); the tolerance is set to 0.3 m.

In 28 more missions, the ROS nodes were connected to the simulated robot by topics only, as on the real one. Two people were in the room: people who do not look in 14 missions, people who wait in the other 14. The robot completed all 28 missions, and all 30 dockings worked at the first attempt. In 21 of the missions, the position came from FAST-LIO. It was off by 1 cm on average and by 6 cm at most.

## How it docks

| State | What happens | If it does not work |
|---|---|---|
| search | turns until it sees the tag, starting where the dock should be | makes room if it cannot turn; fails after a full turn |
| align | walks to a point 0.8 m in front of the final position and looks at the tag | makes room if something is in the way, or if it does not manage to line up |
| make room | walks away from the dock with NavRL to 1.6 m in front of the final position, then searches again. The next times it goes to 2.0, 2.4 and 2.8 m, then to 1.6 m again | fails after eight times, which takes about three minutes |
| approach | walks to the final position with at most 0.25 m/s | new attempt if it is too far to the side or loses the tag |
| settle | waits until the body stands still, then checks the position (2.2 cm along, 2 cm across, 3 degrees) | corrects up to five times |
| lie down, check | lies down, waits up to 8 s for the charging current | gets up, walks back, new attempt |

After three attempts it gives up and the mission stops. Making room does not count as an attempt. Choices that made the difference:

- **The position of the dock is estimated in the odometry frame.** Each image corrects a Kalman filter. The robot walks to the estimate and not to the last image, so the walk is smooth, and it can go on for the last 0.3 m without seeing the tag.
- **The tilt of the camera is estimated in each image** and not taken from the odometry and the mount. An earlier version did that. With a camera that was mounted wrong by about 1 degree, it rejected images of the tag, and teaching failed.
- **It learns how it stops and lies down.** A legged robot takes some more steps after the command to stop, and the body moves about 5 cm while it lies down. Both are measured each time and taken into account the next time.
- **It lies down only after all feet stand still.** Lying down during the last step made it slip 8 cm to the side. The gyroscope shows whether it stands: the body rocks with each step. The position from FAST-LIO cannot show it, because it comes 10 times per second and is extrapolated in between, which gives errors of 1 to 2 cm. For the same reason, the robot decides by the mean of the last half second and not by the last position. Before that, only 39 of 50 dockings worked at the first attempt.
- **It waits for people, and steps aside only if it has to.** Every velocity goes through the shield of the navigation, but here the shield may only slow the robot down or stop it. When it could always step aside, a person who stood nearby pushed it away from the dock again and again. There is one exception: somebody would walk into the robot within 2 s although it stands still. Then it takes the shortest way to a place that nobody will cross. That does not count as a failed attempt.
- **It does not step onto the edge of the dock.** The sensors of the navigation do not see a plate that is 1 cm high, so the docking tells the navigation where it is. A robot that has to get out of the way stays at least 1.15 m away from the final position. If it is nearer already, it does not come any nearer. There is one exception: in line with the dock, it may also walk straight onto it. While it lies down, it does not step aside at all. In earlier versions, the robot stumbled over the edge of the plate, once while it was still looking for the markers.
- **It also turns right beside an obstacle**, as long as its outline does not touch it. In an earlier version, the shield stopped each turn there. After making room to a place beside a low box, the robot could not turn back to the dock.
- **It looks for the tag before it has arrived** (`look_ahead: 8.0`, in metres). On a long way, the position drifts. If it is wrong by 3 m, the point in front of the dock may seem to be behind the wall, and the robot never gets there. In three of eight walks with CMU's SLAM, the robot stood in front of its dock with the tag in view until the time was up, because it only looked for the tag after its arrival. Now it corrects the place of the dock when it sees the tag from less than 4 m away and the dock is more than 0.5 m from where it should be. The quick simulation leaves this out, because the position does not drift there.
- **With a poor odometry, it counts on its own steps** along the wall with the dock (`own_steps`, on with [CMU's SLAM](go2-cmu.md)). The lidar in the head of the Go2 sees little more than the floor and the wall there. In 100 dockings with CMU's SLAM, the error of the position along the wall changed by 10 cm (median), and once by 63 cm. All 100 worked at the first attempt. In a quick simulation with errors of the usual size, none of 28 dockings worked without this rule.
- **After a step aside, it comes to rest gently**, with 1 m/s². When it stopped at once, the simulated robot fell after 24 of 2500 steps aside. With the gentle stop, it was 2 of 2500.
- **It makes room if somebody waits for it.** A polite person and the robot may wait for each other. So after 8 s without progress the robot walks away from the dock. NavRL takes over for that, because it finds a way out also when somebody stands so close that the robot can neither turn nor walk back.

## Not checked

- The real charging station and its tolerance.
- The sign of the battery current. The bridge takes a current above 0.3 A in `/lf/lowstate` as charging. Look at `ros2 topic echo /battery` once on the charger; `charging_current` in `go2.yaml` changes the threshold.
- Sunlight on the board, and reflections of a laminated print. The simulated images have noise, blur and changing brightness only.
