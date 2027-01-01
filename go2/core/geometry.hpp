// Poses, the pose history, and the floor seen by one sensor.
#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <deque>
#include <utility>
#include <vector>

namespace navrl_go2 {

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;
using Vec3f = Eigen::Vector3f;

inline double wrap(double a) { return std::atan2(std::sin(a), std::cos(a)); }

struct Pose {
  Vec3 p = Vec3::Zero();
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();

  Vec3 operator*(const Vec3& x) const { return q * x + p; }
  Pose operator*(const Pose& o) const { return {q * o.p + p, (q * o.q).normalized()}; }
  double yaw() const {
    const Vec3 x = q * Vec3::UnitX();
    return std::atan2(x.y(), x.x());
  }
};

// Odometry of the last seconds. Every measurement is placed with the pose of the body at the time it was taken, not
// with the newest pose: the two sensors measure at different times, and one lidar frame lasts 0.1 s.
class PoseBuffer {
 public:
  void add(double t, const Pose& pose);
  // Interpolated pose. Outside the stored times the nearest pose is used if it is at most max_gap away.
  bool at(double t, Pose* out, double max_gap = 0.05) const;
  // Mean velocity (world) and yaw rate over the last `window` seconds.
  bool velocity(double window, Vec3* v, double* yaw_rate) const;
  bool empty() const { return buf_.empty(); }
  double newest() const { return buf_.empty() ? -1e18 : buf_.back().first; }
  const Pose& last() const { return buf_.back().second; }
  void clear() { buf_.clear(); }
  void cut(double t) { while (!buf_.empty() && buf_.back().first > t) buf_.pop_back(); }  // removes what is newer than t

 private:
  std::deque<std::pair<double, Pose>> buf_;
};

// Fills the gaps between the poses of a slow lidar odometry with a gyroscope. FAST-LIO, for example, gives one pose per
// lidar frame (10 Hz), and it arrives after the computing time. While the robot trots, its body rolls and pitches faster
// than that. The gyroscope gives the rotation since the last pose, and the last two poses give the velocity. When the
// next pose arrives, the poses of the last interval are corrected so that they end at it.
class PosePredictor {
 public:
  void add_pose(double t, const Pose& pose, PoseBuffer* out);
  void add_gyro(double t, const Vec3& w, PoseBuffer* out);  // w: body frame [rad/s]
  void clear() { gyro_.clear(); has_pose_ = false; }

 private:
  // Turns q from time t0 to t1 with the stored samples.
  Eigen::Quaterniond turn(Eigen::Quaterniond q, double t0, double t1) const;
  std::deque<std::pair<double, Vec3>> gyro_;
  bool has_pose_ = false;
  double t_ = 0.0;
  Pose pose_;
  Vec3 v_ = Vec3::Zero();
};

// The floor plane in the levelled frame of the body (origin at the body, x forward, z up), as one sensor sees it:
//   z = a x + b y + c
// Estimating it for each sensor removes that sensor's errors in height, roll and pitch, so that both sensors agree on
// what stands on the floor. It also follows slow drift of the odometry in height.
struct FloorConfig {
  double stand_height = 0.32;  // height of the body frame above the floor when walking [m]
  double range = 4.0;          // points up to this distance are used [m]
  double band = 0.15;          // a point this close to the expected floor can be floor [m]
  double tau = 1.0;            // time constant of the filter [s]
  double max_slope = 0.18;     // about 10 degrees
  double max_step = 0.06;      // a frame that finds the floor this far from the estimate is not used [m]
  int min_points = 80;
};

class Floor {
 public:
  explicit Floor(const FloorConfig& cfg = FloorConfig()) : cfg_(cfg) { reset(); }
  void reset() { n_ << 0.0, 0.0, -cfg_.stand_height; seen_ = false; last_t_ = -1e18; }
  // pts: levelled body frame. Returns false if the floor is not where it should be, because the robot lies on the floor or
  // gets up. All heights are wrong then, and the frame must not go into the map.
  bool update(double t, const std::vector<Vec3f>& pts);
  float height(const Vec3f& p) const {
    return p.z() - static_cast<float>(n_[0] * p.x() + n_[1] * p.y() + n_[2]);
  }
  const Vec3& plane() const { return n_; }
  bool seen() const { return seen_; }

 private:
  FloorConfig cfg_;
  Vec3 n_;  // a, b, c
  bool seen_ = false;
  double last_t_ = -1e18;
};

}  // namespace navrl_go2
