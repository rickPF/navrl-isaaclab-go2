#include "shield.hpp"

#include <algorithm>
#include <cmath>

namespace navrl_go2 {

namespace {
constexpr double kDt = 0.1;            // step of all predictions [s]
constexpr int kSteps = 40;             // for a way out: 4 s
constexpr int kTurns = 12;             // directions of a way out that are tried for each velocity
constexpr int kMostTries = 2500;       // ways that are tried for one command, so that the computing time has a limit
constexpr double kBlocked = 1e9;
constexpr double kNear = 2.0;          // people who stand farther away do not matter [m]
constexpr double kStarts = 0.2;        // people who are faster go on in their direction. Below that, it is not known [m/s]
constexpr double kStartMargin = 0.1;   // distance to somebody who only might come [m]
}  // namespace

std::array<double, 3> Shield::clearances(const FusionMap& map, const Vec2& p, const Vec2& d) const {
  return {map.distance_smooth(p.x(), p.y()) - cfg_.disc_radius,
          map.distance_smooth(p.x() + d.x(), p.y() + d.y()) - cfg_.disc_radius,
          map.distance_smooth(p.x() - d.x(), p.y() - d.y()) - cfg_.disc_radius};
}

double Shield::clearance(const FusionMap& map, const Vec2& p, double yaw) const {
  const std::array<double, 3> c = clearances(map, p, cfg_.disc_offset * Vec2(std::cos(yaw), std::sin(yaw)));
  return std::min({c[0], c[1], c[2]});
}

double Shield::limit(double angle) const {
  const double c = std::cos(angle), s = std::sin(angle);
  return c <= 0.0 ? cfg_.v_side : 1.0 / std::hypot(c / cfg_.v_max, s / cfg_.v_side);
}

bool Shield::seen_ahead(const FusionMap& map, const Vec2& p, double yaw, const Vec2& u) const {
  const Vec2 axis(std::cos(yaw), std::sin(yaw)), side(-u.y(), u.x());
  int all = 0, unseen = 0;
  for (int disc = -1; disc <= 1; ++disc)
    for (int i = 1; i <= 7; ++i)
      for (int j = -1; j <= 1; ++j) {
        const Vec2 d = disc * cfg_.disc_offset * axis + (cfg_.disc_radius + 0.1 * i) * u + 0.15 * j * side;
        const double along = std::max(-0.3, std::min(0.3, d.dot(axis)));
        if ((d - along * axis).norm() < cfg_.disc_radius + 0.05) continue;  // under the robot itself
        ++all;
        unseen += !map.seen(p.x() + d.x(), p.y() + d.y());
      }
  return unseen < 0.35 * all;  // some cells are always missing: the camera does not see the floor right before the feet
}

// What happens if the robot takes a velocity in this situation?
class Shield::Prediction {
 public:
  // The room that is left if the robot takes a velocity (negative: too close) to static and to moving obstacles, the
  // smallest distance to a static one, and the time until a moving one is too close.
  struct Check {
    double fixed = 1e9, moving = 1e9, distance = 1e9, time = 0.0;
    bool safe() const { return fixed >= 0.0 && moving >= 0.0; }
  };

  Prediction(const Shield& shield, const FusionMap& map, const std::vector<Track>& moving, const Pose& robot, const Vec2& v_now,
             double yaw_rate, double extra, bool walking)
      : shield_(shield), cfg_(shield.cfg_), map_(map), moving_(moving), p0_(robot.p.head<2>()), v_now_(v_now), yaw0_(robot.yaw()),
        yaw_rate_(yaw_rate), extra_(extra), follow_(1.0 - std::exp(-kDt / cfg_.react)), d0_(axis(0.0, 0.0)) {
    // The distances that a velocity must keep. Where the robot is already too close, a velocity must not bring it closer than
    // stopping does. (Compared with the distance at this moment only, the robot would creep towards the obstacle, a few mm
    // in each cycle.) If stopping takes more than 2 cm there, it is not good enough, and the robot has to do better.
    const auto required = [](double margin, double here, double stopped) {
      return std::min(margin, std::max(here - 0.02, stopped - 0.002));
    };
    need_ = shield_.clearances(map_, p0_, d0_);
    std::array<double, 3> stopped = need_;
    for (const Track& m : moving_) need_now_.push_back(gap(m, m.p, p0_, d0_));
    nearest_ = need_now_;
    brake(Vec2::Zero(), 0.0, [&](const Vec2& p, const Vec2& d) {
      const std::array<double, 3> c = shield_.clearances(map_, p, d);
      for (int i = 0; i < 3; ++i) stopped[i] = std::min(stopped[i], c[i]);
      for (size_t k = 0; k < moving_.size(); ++k) nearest_[k] = std::min(nearest_[k], gap(moving_[k], moving_[k].p, p, d));
    });
    for (int i = 0; i < 3; ++i) need_[i] = required(cfg_.margin + extra_, need_[i], stopped[i]);
    for (size_t k = 0; k < moving_.size(); ++k) {
      need_moving_.push_back(std::min(cfg_.margin_moving + extra_, need_now_[k] - 0.02));
      need_now_[k] = required(cfg_.margin_now + extra_, need_now_[k], nearest_[k]);
    }
    for (const Track& m : moving_) {
      const double speed = m.v.norm();
      if (walking && speed > kStarts && speed < cfg_.usual_speed) {
        courses_.push_back(speeds_up(m.p, m.v / speed, speed));
      } else {
        courses_.push_back({m.p, m.v, {}});
        for (int i = 0; i <= kSteps; ++i) courses_.back().s[i] = i * kDt;
      }
    }
  }

  // If it follows v for the reaction time and then brakes, and if it follows v for the whole horizon.
  Check check(const Vec2& v) const {
    Check c;
    c.time = cfg_.horizon;
    // Static obstacles, and moving ones that stop.
    brake(v, yaw_rate_, [&](const Vec2& p, const Vec2& d) {
      const std::array<double, 3> room = shield_.clearances(map_, p, d);
      for (int i = 0; i < 3; ++i) {
        c.fixed = std::min(c.fixed, room[i] - need_[i]);
        c.distance = std::min(c.distance, room[i]);
      }
      for (size_t k = 0; k < moving_.size(); ++k) c.moving = std::min(c.moving, gap(moving_[k], moving_[k].p, p, d) - need_now_[k]);
    });
    // Moving obstacles that go on.
    Vec2 p = p0_, u = v_now_;
    const int steps = static_cast<int>(std::ceil(cfg_.horizon / kDt));
    for (int i = 1; i <= steps && !moving_.empty(); ++i) {
      const double t = i * kDt;
      respond(&u, v);
      p += kDt * u;
      for (size_t k = 0; k < moving_.size(); ++k) {
        const double room = gap(moving_[k], moving_[k].p + t * moving_[k].v, p, axis(t, yaw_rate_)) - need_moving_[k] - cfg_.growth * t;
        c.moving = std::min(c.moving, room);
        if (room < 0.0) c.time = std::min(c.time, t);
      }
    }
    return c;
  }

  // Would somebody walk into the robot if it stood still?
  bool somebody_comes() const {
    for (size_t k = 0; k < moving_.size(); ++k) {
      if (moving_[k].v.norm() < cfg_.yield_speed) continue;
      Vec2 p = p0_, u = v_now_;
      for (int i = 1; i * kDt <= cfg_.yield_horizon + 1e-6; ++i) {
        respond(&u, Vec2::Zero());
        p += kDt * u;
        if (gap(moving_[k], moving_[k].p + i * kDt * moving_[k].v, p, d0_) < need_moving_[k]) return true;
      }
    }
    return false;
  }

  int tries() const { return tries_; }  // ways that were tried so far

  // Is there still a way out after the robot has followed v for a moment?
  bool way_out(const Vec2& v) { return moving_.empty() || way_out(v, cfg_.yield_margin, courses_); }

  // And if one of the people who have stopped near the robot walks towards it from now on?
  bool prepared(const Vec2& v) {
    if (cfg_.usual_speed <= 0.0) return true;
    for (size_t k = 0; k < moving_.size(); ++k) {
      const Track& m = moving_[k];
      if (m.v.norm() >= kWalking || m.t - m.t_walked > cfg_.stand_time || nearest_[k] >= kNear) continue;
      const Vec2 e = after(v).p - m.p, u = e.norm() > 1e-3 ? Vec2(e.normalized()) : Vec2(Vec2::UnitX());
      std::vector<Course> courses = courses_;
      courses[k] = speeds_up(m.p, u, std::max(0.0, m.v.dot(u)));
      if (!way_out(v, kStartMargin, courses)) return false;
    }
    return true;
  }

  // The shortest way out of everybody's way, from now on. As the robot goes, the rest of this way becomes shorter than all
  // others, so it does not change its mind. If no way is good, it takes the least bad one, or stands still if that is not
  // worse. Returns whether it is good, or nearly.
  bool leave(Aside aside, const KeepOut& keep_out, Vec2* v) const {
    const double speed = v_now_.norm();
    const double nearest = aside == Aside::kAlong ? 0.0 : std::min(keep_out.radius, (p0_ - keep_out.p).norm());
    double best = risk(Vec2::Zero(), 0.0, 0.0);
    v->setZero();
    for (int a = 0; a < 24; ++a) {
      const double angle = a * (M_PI / 12.0), top = aside == Aside::kAlong ? cfg_.v_side : shield_.limit(angle);
      if (aside == Aside::kAlong && a % 12 != 0) continue;
      const Vec2 u(std::cos(yaw0_ + angle), std::sin(yaw0_ + angle));
      double cost = shield_.seen_ahead(map_, p0_, yaw0_, u) ? 0.0 : 0.5;
      if (speed > 1e-3) cost += 0.15 * std::min(1.0, speed / 0.3) * (1.0 - u.dot(v_now_) / speed);
      for (double way = 0.15; way < 1.3; way += 0.15) {
        if ((p0_ + way * u - keep_out.p).norm() < nearest) break;
        const double r = risk(u, top, way);
        if (r == kBlocked) break;
        const double c = r > 0.0 ? r + cost : way + cost;
        if (c < best) {
          best = c;
          *v = std::min(top, std::sqrt(2.0 * cfg_.brake * way)) * u;
        }
      }
    }
    return best < 40.0;
  }

 private:
  struct Course {  // where somebody will be
    Vec2 p, u;
    std::array<double, kSteps + 1> s;  // how far in the direction u, after each step
    Vec2 at(int i) const { return p + s[std::min(i, kSteps)] * u; }
  };
  struct Motion {  // the robot at step i
    Vec2 p, v;
    Vec2 d;  // from its centre to the front disc
    int i = 0;
  };

  Course speeds_up(const Vec2& p, const Vec2& u, double speed) const {
    Course c{p, u, {}};
    for (int i = 1; i <= kSteps; ++i) {
      speed = std::max(speed, std::min(cfg_.usual_speed, speed + cfg_.usual_accel * kDt));
      c.s[i] = c.s[i - 1] + kDt * speed;
    }
    return c;
  }
  // One step of the robot's own velocity u, if the robot is told to walk with v.
  void respond(Vec2* u, const Vec2& v) const {
    const Vec2 d = follow_ * (v - *u);
    const double n = d.norm(), most = cfg_.accel * kDt;
    *u += n > most ? Vec2(d * (most / n)) : d;
  }
  Vec2 axis(double t, double rate) const {
    const double yaw = yaw0_ + rate * std::min(t, 0.5);
    return cfg_.disc_offset * Vec2(std::cos(yaw), std::sin(yaw));
  }
  // Between the robot at p and the obstacle m at q.
  double gap(const Track& m, const Vec2& q, const Vec2& p, const Vec2& d) const {
    return std::min({(q - p).norm(), (q - p - d).norm(), (q - p + d).norm()}) - 0.5 * m.width - cfg_.disc_radius;
  }
  // Follows v for the reaction time, then brakes. Calls visit(p, axis) on the way.
  template <typename Visit>
  void brake(const Vec2& v, double rate, Visit&& visit) const {
    Vec2 p = p0_, u = v_now_;
    for (double t = kDt; t < 3.0; t += kDt) {
      if (t <= cfg_.react + 0.5 * kDt) {
        respond(&u, v);
      } else {
        const double s = u.norm();
        if (s < 0.02) break;
        u *= std::max(0.0, s - cfg_.brake * kDt) / s;
      }
      p += kDt * u;
      visit(p, axis(t, rate));
    }
  }
  Motion after(const Vec2& v) const {
    Motion m{p0_, v_now_, axis(cfg_.exit_time, yaw_rate_)};
    for (; m.i * kDt < cfg_.exit_time - 1e-6; ++m.i) {
      respond(&m.v, v);
      m.p += kDt * m.v;
    }
    return m;
  }
  // One step on a way of the given length from `from` in the direction u, at the end of which the robot stops.
  void walk(Motion* m, const Vec2& from, const Vec2& u, double top, double way) const {
    const double left = way - u.dot(m->p - from) - cfg_.react * u.dot(m->v);
    respond(&m->v, (left > 0.0 ? std::min(top, std::sqrt(2.0 * cfg_.brake * left)) : 0.0) * u);
    m->p += kDt * m->v;
    ++m->i;
  }
  bool hits_something(const Motion& m) const {
    const std::array<double, 3> c = shield_.clearances(map_, m.p, m.d);
    return c[0] < need_[0] || c[1] < need_[1] || c[2] < need_[2];
  }
  // The distance to somebody that a way out must keep. Beside people who stand, the usual one is enough.
  double exit_margin(size_t k, double margin) const {
    if (moving_[k].v.norm() < kStarts) margin = std::min(margin, cfg_.margin_moving);
    return std::min(margin + extra_, need_moving_[k] + 0.1);
  }

  // How bad is it if the robot goes this way from now on, and stands at its end while the others walk on? 0: nobody comes too near.
  // Otherwise it is worse the nearer they come, and worst if they touch the robot, soon and in its middle most of all.
  double risk(const Vec2& u, double top, double way) const {
    Motion m{p0_, v_now_, d0_};
    double room = 1e9, closest = 1e9, contact = kSteps * kDt;
    while (m.i < kSteps) {
      walk(&m, p0_, u, top, way);
      if (m.v.norm() > 0.02 && hits_something(m)) return kBlocked;
      for (size_t k = 0; k < moving_.size(); ++k) {
        const double g = gap(moving_[k], courses_[k].at(m.i), m.p, m.d);
        room = std::min({room, g - exit_margin(k, cfg_.yield_margin), gap(moving_[k], moving_[k].p, m.p, m.d) - need_now_[k]});
        closest = std::min(closest, g);
        if (g < 0.0) contact = std::min(contact, m.i * kDt);
      }
    }
    return room >= 0.0 ? 0.0 : closest > 0.0 ? 50.0 - 10.0 * closest : 100.0 - 10.0 * contact - 10.0 * closest;
  }

  // Is this a way out for a robot in the state `from`? 1: yes, 0: no, -1: something stands there. At the end of the way, the
  // others go on in straight lines, so their smallest distance needs no more steps.
  int leads_out(const Motion& from, const Vec2& u, double top, double way, double margin, const std::vector<Course>& courses) {
    ++tries_;
    Motion m = from;
    while (m.i < kSteps && (way - u.dot(m.p - from.p) - cfg_.react * u.dot(m.v) > 0.0 || m.v.norm() >= 0.02)) {
      walk(&m, from.p, u, top, way);
      if (hits_something(m)) return -1;
      for (size_t k = 0; k < moving_.size(); ++k)
        if (gap(moving_[k], courses[k].at(m.i), m.p, m.d) < exit_margin(k, margin) || gap(moving_[k], moving_[k].p, m.p, m.d) < need_now_[k])
          return 0;
    }
    for (size_t k = 0; k < moving_.size(); ++k) {
      const Vec2 a = courses[k].at(m.i), ab = courses[k].at(kSteps) - a;
      for (int n = -1; n <= 1; ++n) {
        const double at = ab.squaredNorm() > 1e-9 ? std::clamp((m.p + n * m.d - a).dot(ab) / ab.squaredNorm(), 0.0, 1.0) : 0.0;
        if (gap(moving_[k], a + at * ab, m.p, m.d) < exit_margin(k, margin)) return 0;
      }
      if (gap(moving_[k], moving_[k].p, m.p, m.d) < need_now_[k]) return 0;
    }
    return 1;
  }
  bool way_out(const Vec2& v, double margin, const std::vector<Course>& courses) {
    const Motion from = after(v);
    if (leads_out(from, Vec2::Zero(), 0.0, 0.0, margin, courses) > 0) return true;
    const double yaw = std::atan2(from.d.y(), from.d.x());
    const auto good = [&](int turn, int far) {
      const double angle = turn * (2.0 * M_PI / kTurns);
      return leads_out(from, Vec2(std::cos(yaw + angle), std::sin(yaw + angle)), shield_.limit(angle), 0.3 * far, margin, courses);
    };
    if (good(turn_, far_) > 0) return true;  // it was good for the last velocity
    for (int turn = 0; turn < kTurns; ++turn)
      for (int far = 1; far <= 4; ++far) {
        const int r = good(turn, far);
        if (r > 0) {
          turn_ = turn;
          far_ = far;
          return true;
        }
        if (r < 0) break;  // and in every way that is longer
      }
    return false;
  }

  const Shield& shield_;
  const ShieldConfig& cfg_;
  const FusionMap& map_;
  const std::vector<Track>& moving_;
  const Vec2 p0_, v_now_;
  const double yaw0_, yaw_rate_, extra_, follow_;
  const Vec2 d0_;
  std::array<double, 3> need_;                            // distances that must be kept: to static obstacles
  std::vector<double> need_moving_, need_now_;            // to moving ones that go on, and that stop
  std::vector<double> nearest_;                           // distances to the moving ones if the robot stops now
  std::vector<Course> courses_;
  int turn_ = 0, far_ = 1, tries_ = 0;
};

ShieldResult Shield::filter(const FusionMap& map, const std::vector<Track>& moving, const Pose& robot, const Vec2& v_now,
                            double yaw_rate, const Vec2& v_des, double extra, Aside aside, const KeepOut& keep_out) const {
  const double yaw0 = robot.yaw();
  const bool walking = aside == Aside::kFree, exits = walking && cfg_.exit_time > 0.0;
  Prediction next(*this, map, moving, robot, v_now, yaw_rate, extra, walking);
  ShieldResult out;
  Vec2 want = v_des;
  if (want.norm() > 1e-6) want *= std::min(1.0, limit(std::atan2(want.y(), want.x()) - yaw0) / want.norm());
  // The second choice is safe and leaves a way out, but not if somebody who stands there starts to walk.
  bool second = false;
  if (next.check(want).safe() && (!exits || next.way_out(want))) {
    out.v = want;
    if (!exits || next.prepared(want)) return out;
    second = true;
  }
  out.changed = !second;
  if (!walking) {  // the parts of the velocity along and across the body may only become smaller
    const Vec2 ahead(std::cos(yaw0), std::sin(yaw0)), left(-ahead.y(), ahead.x());
    double best = 1e18;
    for (const double a : {1.0, 0.75, 0.5, 0.25, 0.0})
      for (const double b : {1.0, 0.75, 0.5, 0.25, 0.0}) {
        const Vec2 v = a * want.dot(ahead) * ahead + b * want.dot(left) * left;
        const double cost = (v - want).squaredNorm();
        if (cost < best && next.check(v).safe()) {
          best = cost;
          out.v = v;
        }
      }
    if (best < 1e17) return out;
    out.stuck = true;
    out.crowded = yaw_rate != 0.0 && next.check(Vec2::Zero()).moving < 0.0;
    if (aside == Aside::kNever || !next.somebody_comes()) return out;
    out.stuck = !next.leave(aside, keep_out, &out.v);
    out.aside = out.v.norm() > 0.0;
    return out;
  }

  // Candidates: standing still, and up to 7 speeds in 24 directions around the desired one. The nearest good one is taken.
  struct Candidate {
    double cost;
    Vec2 v;
  };
  std::vector<Candidate> candidates{{want.squaredNorm(), Vec2::Zero()}};
  const double base = want.norm() > 1e-3 ? std::atan2(want.y(), want.x()) : yaw0;
  const double w = want.norm(), top = cfg_.v_max;
  for (int a = 0; a < 24; ++a) {
    const double ang = base + (a % 2 ? 1 : -1) * ((a + 1) / 2) * (M_PI / 12.0);
    std::array<double, 7> speeds{0.25 * w, 0.5 * w, 0.75 * w, w, 0.35 * top, 0.65 * top, top};
    std::sort(speeds.begin(), speeds.end());
    double last = 0.0;
    for (const double s : speeds) {
      const double speed = std::min(s, limit(ang - yaw0));
      if (speed < last + 0.02) continue;
      last = speed;
      const Vec2 v(speed * std::cos(ang), speed * std::sin(ang));
      candidates.push_back({(v - want).squaredNorm(), v});
    }
  }
  std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) { return a.cost < b.cost; });
  // If none is safe because of a static obstacle, the least bad one keeps away from it: touching it costs as much as the whole
  // horizon gains.
  double least_bad = -1e18;
  Vec2 fallback = Vec2::Zero();
  for (const Candidate& a : candidates) {
    if (next.tries() > kMostTries) break;
    const Prediction::Check c = next.check(a.v);
    if (!c.safe()) {
      const double score = c.time + 0.5 * std::clamp(c.moving, -1.0, 0.0) - 40.0 * std::max(0.0, 0.04 - c.distance);
      if (score > least_bad) {
        least_bad = score;
        fallback = a.v;
      }
    } else if (!exits || next.way_out(a.v)) {
      const bool good = !exits || next.prepared(a.v);
      if (good || !second) {
        out.v = a.v;
        out.changed = true;
      }
      if (good) return out;
      second = true;
    }
  }
  if (second) return out;
  out.stuck = true;
  out.v = fallback;
  if (exits && !moving.empty()) {
    next.leave(aside, keep_out, &out.v);
    out.aside = true;
  }
  return out;
}

}  // namespace navrl_go2
