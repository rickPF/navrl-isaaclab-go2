// A path on the local map that leads the policy around static obstacles.
//
// NavRL's policy reacts to what is within 4 m. In front of a wide obstacle, or in a dead end, it stops: every direction
// it could take leads away from the goal. The guide plans a path with A* on the obstacle map and gives the policy a
// point on it, up to 4 m ahead and in a straight line of sight, in place of the goal.
#pragma once

#include <cstdint>
#include <vector>

#include "fusion_map.hpp"

namespace navrl_go2 {

struct GuideConfig {
  double radius = 0.25;    // the path keeps at least this distance from obstacles [m]
  double comfort = 0.60;   // and prefers this distance [m]
  double weight = 2.0;     // cost of being closer than `comfort`
  double look_ahead = 4.0; // [m]
  double period = 0.2;     // time between two plans [s]
};

struct GuideResult {
  bool found = false;  // false: no way to the goal in the local map; the point is on the way to the best place
  Vec2 point = Vec2::Zero();
  double length = 0.0;  // path length from the robot to the goal [m]
  std::vector<Vec2> path;
};

class Guide {
 public:
  explicit Guide(const GuideConfig& cfg = GuideConfig()) : cfg_(cfg) {}
  void clear() { previous_.clear(); }
  GuideResult plan(const FusionMap& map, const Vec2& robot, const Vec2& goal);
  const GuideConfig& config() const { return cfg_; }

 private:
  GuideConfig cfg_;
  std::vector<Vec2> previous_;
  std::vector<float> cost_, g_;
  std::vector<int32_t> parent_;
  std::vector<uint8_t> closed_;
};

}  // namespace navrl_go2
