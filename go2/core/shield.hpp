// The last check before a velocity goes to the robot.
//
// The shield replaces a velocity by the nearest one that is safe: following it for the reaction time and braking must
// not touch a static obstacle, and following it for the horizon must not touch a moving obstacle that keeps its
// velocity. People also stop suddenly, so the robot must be able to brake before the place where a moving obstacle is
// now. Where the robot is already too close to something, only velocities that are not worse than standing still are
// safe. It searches a fixed set of velocities. The robot is a row of three discs, which fits the long and narrow body of
// the Go2 better than the single circle of NavRL's shield.
//
// People are as fast as the robot, and some do not look. If one of them comes from the side or from behind, there may be no
// safe velocity any more when it matters. So on its way to a goal, the robot takes only velocities after which there is
// still a way out: a place close by that it reaches in time and that nobody will cross. It expects that somebody who has
// just started to walk becomes faster, and that somebody who has stopped near it may walk towards it. If no velocity
// leaves a way out, the robot takes the best way out at once.
//
// A robot that waits, docks or leaves its dock should stay where it is, and let people pass: there, the velocity only
// becomes smaller. If somebody would walk into the standing robot, and only then, it steps aside in the same way (Aside).
#pragma once

#include <array>
#include <vector>

#include "fusion_map.hpp"
#include "tracker.hpp"

namespace navrl_go2 {

struct ShieldConfig {
  double disc_offset = 0.22;  // the outer discs are this far in front of and behind the body's centre [m]
  double disc_radius = 0.20;  // half the width of the robot with its legs, plus tolerance [m]
  double margin = 0.05;       // distance kept to obstacles [m]
  double margin_moving = 0.15;  // the same for moving obstacles [m]
  double margin_now = 0.05;   // the same for the place where a moving obstacle is now, if it stops [m]
  double growth = 0.0;        // moving obstacles do not keep their velocity: this margin grows with time by [m/s]
  double horizon = 1.6;       // look-ahead for moving obstacles [s]
  double react = 0.25;        // delay until a new velocity is reached [s]
  double accel = 2.0;         // and the largest change of the velocity on the way there [m/s^2]
  double brake = 1.5;         // deceleration [m/s^2]
  double v_max = 1.0;         // forwards [m/s]; the navigator sets both limits
  double v_side = 0.6;        // sideways and backwards [m/s]
  double yield_horizon = 2.0; // steps aside if somebody would walk into the standing robot within this time [s]
  double yield_speed = 0.3;   // slower ones do not count: somebody who has just stopped still seems to creep [m/s]
  double yield_margin = 0.25; // distance to people on a way out [m]
  // Walking: after this time with the new velocity, there must still be a way out [s]. 0: this is not checked.
  double exit_time = 0.5;
  // Walking: people who have stopped near the robot or have just started to walk may reach this speed [m/s]. 0: they keep theirs.
  double usual_speed = 1.0;
  double usual_accel = 1.0;   // [m/s^2]
  double stand_time = 3.0;    // but who has stood for longer is expected to stay. Otherwise it would not pass them in narrow places [s]
};

// What the shield may do if the desired velocity is not safe.
enum class Aside {
  kYield = 0,  // a smaller one. If somebody would walk into the standing robot, it steps aside, but not into the KeepOut
  kAlong = 1,  // the same, but only forwards or backwards, and also into the KeepOut: it is in line with its dock
  kNever = 2,  // a smaller one, and nothing else
  kFree = 3,   // any other velocity, or the way out: it walks to a goal
};

// A round place into which the robot must not step to get out of somebody's way, although no sensor sees anything there:
// it would stumble over the edge of its dock. If it is inside already, it must not get nearer to the middle.
struct KeepOut {
  Vec2 p = Vec2::Zero();  // world
  double radius = 0.0;    // [m]; 0: there is none
};

struct ShieldResult {
  Vec2 v = Vec2::Zero();
  bool changed = false;  // v is not the desired velocity
  bool stuck = false;    // no good velocity was found; v is the way out or the least bad one
  bool crowded = false;  // even if the robot stands still, it comes too close to somebody (not to something) by turning
  bool aside = false;    // v gets the robot out of somebody's way, if it does not turn
};

class Shield {
 public:
  explicit Shield(const ShieldConfig& cfg = ShieldConfig()) : cfg_(cfg) {}
  // v_des, v_now: world. extra_margin: added to both margins.
  ShieldResult filter(const FusionMap& map, const std::vector<Track>& moving, const Pose& robot, const Vec2& v_now,
                      double yaw_rate, const Vec2& v_des, double extra_margin = 0.0, Aside aside = Aside::kFree,
                      const KeepOut& keep_out = KeepOut()) const;
  // The robot's speed limit in a direction, given relative to its heading.
  double limit(double angle) const;
  // Has a sensor looked at the 0.7 m in front of the body in the direction u (length 1)? Low obstacles are seen only by
  // the camera and by the front of a tilted lidar. When the robot leaves for a goal behind it, one may stand there unnoticed.
  bool seen_ahead(const FusionMap& map, const Vec2& p, double yaw, const Vec2& u) const;
  // Distance between the robot's outline and the nearest static obstacle [m].
  double clearance(const FusionMap& map, const Vec2& p, double yaw) const;
  const ShieldConfig& config() const { return cfg_; }

 private:
  class Prediction;
  std::array<double, 3> clearances(const FusionMap& map, const Vec2& p, const Vec2& axis) const;  // of each disc
  ShieldConfig cfg_;
};

}  // namespace navrl_go2
