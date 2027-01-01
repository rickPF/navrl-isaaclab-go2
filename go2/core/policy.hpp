// NavRL's policy without PyTorch.
//
// Observation (205 numbers) and network are those of NavRL's training and of navrl_lab/ppo.py. The weights come from
// tools/export_policy.py, which reads the checkpoints of NavRL and of this repository.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "geometry.hpp"

namespace navrl_go2 {

constexpr int kRays = 36, kBeams = 4, kDyn = 5, kDynDim = 10, kStateDim = 8;
constexpr double kBeamAngle[kBeams] = {-10.0 * M_PI / 180.0, 0.0, 10.0 * M_PI / 180.0, 20.0 * M_PI / 180.0};
constexpr double kScanRange = 4.0;  // [m]

struct Observation {
  std::array<float, kStateDim> state{};
  std::array<float, kRays * kBeams> scan{};  // [ray][beam], kScanRange - range
  std::array<float, kDyn * kDynDim> dyn{};
};

struct PolicyObstacle {
  Vec2 p, v;     // world
  double width;  // [m]
  double top;    // height of its top above the floor [m]
};

// goal_dir: direction (world) from the start to the goal, fixed when the goal is set. ranges: 36 horizontal ranges,
// the first in the direction of goal_dir, then counter-clockwise. height: of the robot's body above the floor.
Observation make_observation(const Vec2& robot, const Vec2& velocity, double height, const Vec2& goal,
                             const Vec2& goal_dir, const std::array<double, kRays>& ranges,
                             std::vector<PolicyObstacle> obstacles, double width_margin = 0.0);

class Policy {
 public:
  bool load(const std::string& path, std::string* error);
  // Mean of the policy's Beta distribution in [0, 1], in the goal frame (x: along goal_dir).
  std::array<double, 3> forward(const Observation& obs) const;

 private:
  using Matrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using Vector = Eigen::VectorXf;
  struct Conv {
    Matrix w;  // out x (in * 5 * 3)
    Vector b;
  };
  struct Linear {
    Matrix w;
    Vector b;
  };
  struct Norm {
    Vector w, b;
  };
  static void norm(const Norm& n, Vector* x);

  Conv conv_[3];
  Linear cnn_, dyn_[2], mlp_[2], alpha_, beta_;
  Norm cnn_n_, dyn_n_[2], mlp_n_[2];
};

}  // namespace navrl_go2
