// The whole pipeline: odometry, lidar and camera in, velocity command out.
#pragma once

#include <array>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fusion_map.hpp"
#include "guide.hpp"
#include "policy.hpp"
#include "shield.hpp"
#include "tracker.hpp"

namespace navrl_go2 {

struct SensorConfig {
  Pose mount;                // pose of the sensor in the body frame
  double min_range = 0.1;    // [m]
  double max_range = 8.0;    // farther points only show free space [m]
  double timeout = 0.5;      // no data for this long: the sensor has failed [s]
  bool enabled = true;
};

struct NavigatorConfig {
  MapConfig map;
  FloorConfig floor;
  TrackerConfig tracker;
  ShieldConfig shield;
  GuideConfig guide;
  SensorConfig lidar, camera;
  int depth_step = 0;           // use every n-th pixel in both directions; 0: so that about 106 columns are used
  double h_slope = 0.015;       // raises h_min with the distance: errors in tilt grow with it [m per m]
  Vec3 body_min{-0.42, -0.24, -0.40}, body_max{0.36, 0.24, 0.12};  // points in this box are the robot itself [m]

  double v_max = 1.0;           // speed limit [m/s]
  double v_side = 0.6;          // sideways and backwards [m/s]; both limits also hold for the shield
  double v_unseen = 0.25;       // to where no sensor has seen the floor yet, for example beside and behind the robot [m/s]
  double yaw_rate_max = 1.0;    // [rad/s]
  double accel = 2.0;           // limit for changes of the command [m/s^2]
  double inflation = 0.10;      // obstacles are shown to the policy larger by this [m]
  double width_margin = 0.0;    // the same for the width class of moving obstacles [m]
  // Speed limit while the camera gives no data [m/s]. None by default: with a tilted lidar, the robot collided more often
  // with a limit of 0.4 m/s, because it was in the way of people for twice as long. A level lidar does not see low
  // obstacles; there, a limit makes sure that the robot does not hit them at full speed.
  double slow_without_camera = 1e9;
  double goal_tolerance = 0.3;  // [m]
  double slow_radius = 1.0;     // slow down within this distance of the goal [m]
  // The policy was trained at 2 m/s. With policy_speed = 2 it sees a slower robot in slow motion: all velocities are
  // multiplied by policy_speed / v_max. 0: they are shown as they are, as in NavRL. That worked at least as well.
  double policy_speed = 0.0;
  double response = 0.3;        // time constant of the robot's velocity [s]
  double patience = 2.5;        // no progress for this long: follow the guide without the policy for as long [s]
  double same_goal = 1.0;       // a new goal so near to the one before is the same one, moved a little: see set_goal() [m]
  bool use_guide = true;        // false: the policy gets the goal itself, as in NavRL
  bool use_policy = true;       // false: straight to the point of the guide, the shield does the rest
  bool use_shield = true;
  bool step_aside = true;       // drive(), and at the goal: get out of the way of people who would walk into the robot
  // The same as accel, after a step aside. If the simulated robot stopped at once, it fell after 1% of the steps aside.
  double accel_after = 1.0;     // [m/s^2]
};

enum class State { kIdle, kActive, kReached, kNoData, kYielding };  // kYielding: steps aside for somebody

struct Command {
  double vx = 0.0, vy = 0.0, wz = 0.0;  // body frame
  State state = State::kIdle;
  bool shielded = false;   // the shield has changed the velocity
  bool stuck = false;      // the shield found no safe velocity
  bool impatient = false;  // no progress with the policy: the robot follows the guide
  bool lidar_ok = false, camera_ok = false;
};

struct Timing {  // [ms], of the last call
  double lidar = 0.0, camera = 0.0, map = 0.0, guide = 0.0, policy = 0.0, shield = 0.0;
};

class Navigator {
 public:
  explicit Navigator(const NavigatorConfig& cfg);
  bool load_policy(const std::string& path, std::string* error) { return policy_ok_ = policy_.load(path, error); }

  void add_odometry(double t, const Pose& pose);
  // Optional: angular velocity (body frame, at 100 Hz or more), if the odometry is slower than about 40 Hz.
  void add_gyro(double t, const Vec3& w);
  bool pose(double* t, Pose* out) const {  // the newest one
    if (!poses_.empty()) *t = poses_.newest(), *out = poses_.last();
    return !poses_.empty();
  }
  // points: sensor frame, n x 3. offsets: seconds after t for each point, or null. Points of a frame are taken over
  // 0.1 s; with offsets each one is placed with the pose of its own time.
  void add_lidar(double t, const float* points, const float* offsets, int n);
  // depth: metres, row by row; 0 or NaN = no measurement
  void add_depth(double t, const float* depth, int width, int height, double fx, double fy, double cx, double cy);
  // The same for images in millimetres.
  void add_depth(double t, const uint16_t* depth, int width, int height, double fx, double fy, double cx, double cy);

  // A route planner sends the next point of its route several times per second, and each time it may lie a little farther
  // on. While the robot is on its way, such a goal does not start everything over. Returns false then.
  bool set_goal(const Vec2& goal);
  void cancel();
  void set_speed(double v) { speed_ = v; }  // speed limit below v_max [m/s]
  // Next command at time t. At the goal, the robot waits as with drive(). It does not go back if it had to step aside.
  Command step(double t);
  // Sends a velocity (body frame) through the shield, for waiting, docking and manual driving. Here, the shield only slows
  // the robot down or stops it, unless somebody would walk into it even then (kYielding). extra_margin may be negative to
  // allow the robot closer to obstacles.
  Command drive(double t, double vx, double vy, double wz, double extra_margin = 0.0, Aside aside = Aside::kYield);
  // Where it must not step to get out of somebody's way, in the odometry frame: around its dock. Radius 0: nowhere.
  void set_keep_out(const Vec2& p, double radius) { keep_out_ = {p, radius}; }

  const FusionMap& map() const { return map_; }
  const Floor& floor(int sensor) const { return floor_[sensor]; }
  std::vector<Track> moving(double t) const { return tracker_.moving(t); }
  const std::vector<Track>& tracks() const { return tracker_.tracks(); }
  const Timing& timing() const { return timing_; }
  // The last frame of a sensor in the odometry frame, and what each of its points was taken for (Label).
  const Scan& scan(int sensor) const { return scans_[sensor]; }
  const std::vector<uint8_t>& labels(int sensor) const { return labels_[sensor]; }
  // For a route planner: what the lidar saw in the last two seconds, one point per cube of 10 cm, in the frame of the
  // odometry, and the height of each point above the floor. One frame is not enough: a route planner takes a wall away if rays
  // pass where the wall was and no point lies near them. Moving obstacles and things that the robot walks under are left
  // out. The first point is the floor under the robot, which the lidar does not see. Only if keep_cloud() was called.
  using Cloud = std::vector<std::array<float, 4>>;
  void keep_cloud(bool on);
  Cloud cloud();
  const Observation& observation() const { return obs_; }
  const std::array<double, kRays>& ranges() const { return ranges_; }
  void set_true_tracks(const std::vector<Track>& tracks) { tracker_.set_truth(tracks); }  // for tests
  double goal_distance() const;
  const GuideResult& guide() const { return plan_; }
  const NavigatorConfig& config() const { return cfg_; }

 private:
  struct Frame {  // a sensor frame that waits for its pose
    Sensor sensor;
    double t;
    std::vector<Vec3f> points;     // body frame of the time of each point
    std::vector<uint8_t> hit;
    std::vector<uint8_t> slice;    // index of the 10 ms slice
    double t_last = 0.0;
  };
  template <typename T>
  void depth_frame(double t, const T* depth, float unit, int width, int height, double fx, double fy, double cx, double cy);
  void process(const Frame& f);
  void flush();
  bool ready(double t, Command* cmd);
  Vec2 velocity(double t);
  double limit_turn(double wz) const;
  Command finish(double t, const Vec2& v_world, double wz, Command cmd);

  NavigatorConfig cfg_;
  PoseBuffer poses_;
  PosePredictor predictor_;
  Floor floor_[2];
  FusionMap map_;
  Tracker tracker_;
  Policy policy_;
  Shield shield_;
  KeepOut keep_out_;
  Guide guide_;
  GuideResult plan_;
  double t_plan_ = -1e18;
  double best_length_ = 1e18, t_progress_ = -1e18, t_impatient_ = -1e18;  // shortest way to the goal so far
  bool policy_ok_ = false;
  std::deque<Frame> pending_;
  double last_data_[2] = {-1e18, -1e18};

  double speed_ = 1e9;
  bool has_goal_ = false, reached_ = false;
  Vec2 goal_ = Vec2::Zero(), goal_dir_ = Vec2::UnitX();
  double t_cmd_ = -1e18;
  Vec2 v_cmd_ = Vec2::Zero();   // last velocity sent to the robot (world)
  Vec2 v_est_ = Vec2::Zero();   // estimated velocity: model of the response, corrected by the odometry
  double wz_cmd_ = 0.0;
  bool aside_ = false;          // it steps aside, or has not come to rest after that
  Timing timing_;
  Scan scans_[2];
  std::vector<uint8_t> labels_[2];
  bool keep_cloud_ = false;
  std::unordered_map<int64_t, std::pair<double, std::array<float, 4>>> cloud_;  // cube: when it was seen, point
  Observation obs_;
  std::array<double, kRays> ranges_{};
};

}  // namespace navrl_go2
