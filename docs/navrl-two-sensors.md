# A lidar and a depth camera in NavRL's own ROS 2 map

NavRL's ROS 2 code can be given a lidar and a depth camera at the same time (`ros2/map_manager`). Its map then misses obstacles that are there and keeps others that are gone. [`patches/navrl-ros2-two-sensors.patch`](../patches/navrl-ros2-two-sensors.patch) corrects most of it. The [software for the Go2](go2.md) in this repository does not use this code; it has its own map. The patch is for those who want to stay with NavRL's nodes.

This was found at commit `3725bcc` of [NavRL](https://github.com/Zhefan-Xu/NavRL), by reading `occupancyMap.cpp` and by running it.

## What goes wrong

| Cause in `occupancyMap.cpp` | What it does |
|---|---|
| The flags for "new depth image" and "new point cloud" are never reset | With each frame of one sensor, the last frame of the other one is entered again. If the camera stops, its last image stays in the map for ever |
| A pixel without depth counts as free space up to the largest distance | A box that is too close for the camera is erased |
| A skipped pixel does not advance the pointer to the image row | All pixels to the right of it are read from the wrong place |
| Lidar points outside the allowed distances leave gaps in the list, but the list is read without gaps | The last points of the cloud are ignored, and old ones are used |
| Points beyond the largest distance are dropped | Nothing behind an obstacle within 5 m: when the obstacle goes away, no ray clears it |
| All rays go to the middle of the robot, not to the sensor | The space between body and sensor is cleared along wrong lines |
| A ray ends where another ray has passed in the same update | Rays that graze the floor meet at their far ends. All but one stop there, and the space in front of them is never cleared |

## Before and after

Seven small scenes, each made for one of these causes. Both maps get the same data:

| Scene | NavRL | With the patch | This repository |
|---|---|---|---|
| 1. The end of a beam, 10 cm beside the front leg, has left the view of the camera (camera only) | missing | missing | correct |
| 2. The points of a box come last in the point cloud | missing | correct | correct |
| 3. A box was taken away after the camera had stopped | still there | correct | correct |
| 4. A box was taken away, the next wall is 8 m away (lidar only) | still there | correct | correct |
| 5. A low box 0.2 m in front of the camera, too close to be measured | missing | correct | correct |
| 6. A box, and a post 0.4 m from the camera at the left edge of the image (camera only) | missing | correct | correct |
| 7. A low box was taken away, with open floor behind it (lidar only) | still there | correct | correct |
| **Wrong** | **7 of 7** | **1 of 7** | **0 of 7** |

Scene 1 is still wrong with the patch. The beam is 7 cm wide, less than one voxel (10 cm), so more rays pass through its voxels than end in them. NavRL counts such a voxel as free. This is a choice of its authors, so the patch does not change it. With a beam of 12 cm, the patched map is correct.

Thirty walks of the simulated Go2 between pillars, low boxes and people were recorded and played through all maps. "Found" is the share of the static obstacles within 1.5 m of the robot that are in the map. "Wrong cells" is the number of occupied cells within 3 m that have no static obstacle within 0.2 m, as a mean over all maps:

| | Found: lidar | camera | both | Wrong cells: lidar | camera | both |
|---|---|---|---|---|---|---|
| NavRL | 93.5% | 86.9% | 88.8% | 14.8 | 4.5 | 15.1 |
| NavRL with the patch | 98.2% | 97.4% | 98.9% | 9.5 | 16.7 | 14.6 |
| This repository | 99.8% | 95.4% | 100.0% | 0.6 | 2.7 | 0.7 |

In NavRL's map, the camera makes the result of the lidar worse. With the patch, and in the map of this repository, both sensors together find more than each of them alone.

These numbers do not say how well NavRL as a whole avoids obstacles. Its detector for moving obstacles (`onboard_detector`) did not run, and the traces that people leave in the map count as wrong cells here. NavRL also was made for a drone with one of these sensors, not for a walking robot with both.

## Use

```bash
cd NavRL && git checkout 3725bcc && git apply /path/to/navrl-isaaclab-go2/patches/navrl-ros2-two-sensors.patch
```

Repeat the tests (needs only Docker, not a robot):

```bash
docker build -t navrl-upstream-check -f go2/upstream_check/Dockerfile .
docker run --rm navrl-upstream-check
```
