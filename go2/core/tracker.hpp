// Moving obstacles, tracked with the points of both sensors.
//
// Points in space that was known to be free (Label kNovel) are grouped into detections. A Kalman filter with constant
// velocity follows each of them. A track counts as moving once both its edges have moved in the same direction: when
// the robot walks around a static obstacle, more of it comes into view, but then only one edge moves. The points of
// moving obstacles stay out of the static map. Somebody who stops keeps the track for as long as a sensor sees him or her.
//
// Often only a part of a person is visible, and the middle of this part is not the middle of the person. So a detection that
// is narrower than its track corrects only what it shows. Two people who are close to each other are one group of points. As
// one track, both would seem to be where nobody is. So a group that is wider than a person becomes two detections.
//
// Where no walls are near, little space is known to be free, because no ray returns through it. Somebody who walks there
// would be seen only in part. So points in unknown space (kNew) belong to a moving obstacle if they are where it should
// be now.
#pragma once

#include <algorithm>
#include <array>
#include <vector>

#include "fusion_map.hpp"

namespace navrl_go2 {

struct TrackerConfig {
  double range = 6.0;         // [m]
  double top_max = 1.9;       // points up to this height belong to an obstacle [m]
  double max_width = 1.4;     // wider groups are no person or vehicle [m]
  // Lidar, camera: lower points do not count as motion [m]. The lower edge of a sensor's view slides over a low obstacle
  // while the robot walks, and the part that is visible seems to move.
  std::array<double, 2> min_height{0.35, 0.35};
  std::array<int, 2> min_points{4, 10};      // novel points of a detection
  std::array<double, 2> sigma{0.08, 0.08};   // position error of a detection [m]
  double jump_area = 1.2;     // more novel surface than this, and more than static surface: the odometry has jumped [m^2]
  double accel = 2.0;         // acceleration of obstacles [m/s^2]
  double gate = 0.7;          // largest jump between prediction and detection [m]
  double lost = 0.8;          // a track without detection ends after this time [s]
  double new_width = 0.5;     // a narrower track may show only a part of somebody: what else is seen there belongs to it, too [m]
  int confirm_hits = 3;
  double confirm_age = 0.25;    // [s]
  double confirm_speed = 0.25;  // [m/s]
  double confirm_travel = 0.15; // both edges of the obstacle must have moved this far [m]
};

constexpr double kWalking = 0.4;  // people who are slower stand, or nearly [m/s]
constexpr double kPerson = 0.7;   // nobody is wider: what is wider is taken for two people [m]

struct Track {
  int id = 0;
  Vec2 p = Vec2::Zero(), v = Vec2::Zero();
  Eigen::Matrix4d P = Eigen::Matrix4d::Identity();
  double width = 0.4, top = 0.5;  // [m]
  Vec2 lo[2], hi[2];              // bounding box when each sensor first saw it
  double t_first = 0.0, t = 0.0, t_seen = 0.0;
  double t_walked = 0.0;          // when it was last faster than kWalking, or was first seen
  int hits = 0;
  bool moving = false;
  bool seen_by[2] = {false, false};
};

class Tracker {
 public:
  explicit Tracker(const TrackerConfig& cfg = TrackerConfig()) : cfg_(cfg) {}
  void clear() { tracks_.clear(); }
  // Updates the tracks with one scan and relabels the points of moving obstacles as kMoving. `robot`: x, y.
  void update(const Scan& scan, const Vec2& robot, std::vector<uint8_t>* labels);
  // Moving obstacles, predicted to time t.
  std::vector<Track> moving(double t) const;
  const std::vector<Track>& tracks() const { return tracks_; }
  // For tests: replaces the tracks by known ones; the scans no longer change them. Only the points are labelled.
  void set_truth(std::vector<Track> tracks);

 private:
  struct Detection {
    Vec2 p, lo, hi;
    Vec2 side;  // across the line of sight, length 1
    double width, depth, top;  // depth: from the mean of the points to p
    double length;             // of the points, in the line of sight
    bool single() const { return std::max(width, length) < kPerson; }
    std::vector<int> rays;  // everything in its cells that is not static, down to h_min
  };
  double reach(const Track& k) const;  // what is nearer than this to the middle of a track may be a part of the same person
  void decide(const Scan& scan, const Vec2& robot, std::vector<uint8_t>* labels) const;  // about the points labelled kNew
  void detect(const Scan& scan, const Vec2& robot, const std::vector<uint8_t>& labels, std::vector<Detection>* out) const;
  bool make_detection(const Scan& scan, const std::vector<uint8_t>& labels, std::vector<int> rays, Detection* d) const;
  // Divides the points of two people. `first`: where one of them should be, if that is known.
  void cut(const Scan& scan, const std::vector<int>& rays, const Vec2* first, std::vector<int> (&two)[2]) const;
  void predict(Track* k, double t) const;

  TrackerConfig cfg_;
  std::vector<Track> tracks_;
  int next_id_ = 1;
  bool truth_ = false;
};

}  // namespace navrl_go2
