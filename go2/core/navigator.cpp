#include "navigator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace navrl_go2 {

namespace {
double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
ShieldConfig with_limits(ShieldConfig s, const NavigatorConfig& n) {
  s.v_max = n.v_max;
  s.v_side = n.v_side;
  return s;
}
}  // namespace

Navigator::Navigator(const NavigatorConfig& cfg)
    : cfg_(cfg), floor_{Floor(cfg.floor), Floor(cfg.floor)}, map_(cfg.map), tracker_(cfg.tracker), shield_(with_limits(cfg.shield, cfg)),
      guide_(cfg.guide) {
  ranges_.fill(kScanRange);
}

void Navigator::add_odometry(double t, const Pose& pose) {
  const bool jumped_back = t < poses_.newest() - 1.0;
  predictor_.add_pose(t, pose, &poses_);
  if (jumped_back) {  // new clock: nothing that is stored fits any more
    map_.clear();
    tracker_.clear();
    pending_.clear();
    last_data_[0] = last_data_[1] = t_cmd_ = t_plan_ = -1e18;
  }
  flush();
}

void Navigator::add_gyro(double t, const Vec3& w) {
  predictor_.add_gyro(t, w, &poses_);
  flush();
}

void Navigator::add_lidar(double t, const float* points, const float* offsets, int n) {
  const SensorConfig& s = cfg_.lidar;
  if (!s.enabled) return;
  Frame f;
  f.sensor = kLidar;
  f.t = f.t_last = t;
  f.points.reserve(n);
  f.hit.reserve(n);
  f.slice.reserve(n);
  const Eigen::Matrix3f R = s.mount.q.toRotationMatrix().cast<float>();
  const Vec3f p0 = s.mount.p.cast<float>(), lo = cfg_.body_min.cast<float>(), hi = cfg_.body_max.cast<float>();
  const float rmin = static_cast<float>(s.min_range * s.min_range), rmax = static_cast<float>(s.max_range * s.max_range);
  for (int i = 0; i < n; ++i) {
    const Vec3f q(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
    const float r2 = q.squaredNorm();
    if (!(r2 > rmin)) continue;  // also NaN and the zeros of missing returns
    const Vec3f b = R * q + p0;
    if ((b.array() > lo.array()).all() && (b.array() < hi.array()).all()) continue;
    const int slice = offsets ? std::min(255, std::max(0, static_cast<int>(offsets[i] * 100.0f))) : 0;
    f.points.push_back(b);
    f.hit.push_back(r2 <= rmax);
    f.slice.push_back(static_cast<uint8_t>(slice));
    f.t_last = std::max(f.t_last, t + 0.01 * slice);
  }
  pending_.push_back(std::move(f));
  flush();
}

void Navigator::add_depth(double t, const float* depth, int width, int height, double fx, double fy, double cx, double cy) {
  depth_frame(t, depth, 1.0f, width, height, fx, fy, cx, cy);
}

void Navigator::add_depth(double t, const uint16_t* depth, int width, int height, double fx, double fy, double cx, double cy) {
  depth_frame(t, depth, 0.001f, width, height, fx, fy, cx, cy);
}

template <typename T>
void Navigator::depth_frame(double t, const T* depth, float unit, int width, int height, double fx, double fy, double cx, double cy) {
  const SensorConfig& s = cfg_.camera;
  if (!s.enabled) return;
  Frame f;
  f.sensor = kCamera;
  f.t = f.t_last = t;
  const Eigen::Matrix3f R = s.mount.q.toRotationMatrix().cast<float>();
  const Vec3f p0 = s.mount.p.cast<float>(), lo = cfg_.body_min.cast<float>(), hi = cfg_.body_max.cast<float>();
  const float zmin = static_cast<float>(s.min_range), zmax = static_cast<float>(s.max_range);
  const int st = cfg_.depth_step > 0 ? cfg_.depth_step : std::max(1, width / 106);
  f.points.reserve((width / st) * (height / st));
  for (int v = st / 2; v < height; v += st)
    for (int u = st / 2; u < width; u += st) {
      float z = unit * static_cast<float>(depth[v * width + u]);
      if (!(z > zmin)) continue;  // no measurement: this says nothing about free space
      const bool hit = z <= zmax;
      z = std::min(z, zmax);
      const Vec3f b = R * Vec3f(static_cast<float>((u - cx) / fx) * z, static_cast<float>((v - cy) / fy) * z, z) + p0;
      if ((b.array() > lo.array()).all() && (b.array() < hi.array()).all()) continue;
      f.points.push_back(b);
      f.hit.push_back(hit);
      f.slice.push_back(0);
    }
  pending_.push_back(std::move(f));
  flush();
}

void Navigator::flush() {
  // A frame waits until the odometry has reached its last measurement.
  std::sort(pending_.begin(), pending_.end(), [](const Frame& a, const Frame& b) { return a.t_last < b.t_last; });
  while (!pending_.empty() && pending_.front().t_last <= poses_.newest() + 0.005) {
    if (pending_.front().t > poses_.newest() - 1.0) process(pending_.front());
    pending_.pop_front();
  }
  while (pending_.size() > 20) pending_.pop_front();
}

void Navigator::process(const Frame& f) {
  const double t_start = now_ms();
  struct Slice {
    bool ok = false;
    Eigen::Matrix3f level;  // body frame -> levelled frame (yaw removed)
    Eigen::Matrix2f yaw;
    Eigen::Vector2f xy;
    float z;
  };
  std::array<Slice, 256> slices;
  Scan& scan = scans_[f.sensor];
  scan.sensor = f.sensor;
  scan.t = f.t_last;
  scan.span = f.t_last - f.t;
  scan.origins.resize(256);
  const SensorConfig& s = f.sensor == kLidar ? cfg_.lidar : cfg_.camera;
  Pose base;
  std::vector<Vec3f> level;
  std::vector<int> index;
  level.reserve(f.points.size());
  index.reserve(f.points.size());
  for (size_t i = 0; i < f.points.size(); ++i) {
    Slice& c = slices[f.slice[i]];
    if (!c.ok) {
      if (!poses_.at(f.t + 0.01 * f.slice[i], &base)) return;
      const double yaw = base.yaw();
      c.level = (Eigen::AngleAxisd(-yaw, Vec3::UnitZ()) * base.q).toRotationMatrix().cast<float>();
      c.yaw = Eigen::Rotation2Dd(yaw).toRotationMatrix().cast<float>();
      c.xy = base.p.head<2>().cast<float>();
      c.z = static_cast<float>(base.p.z());
      c.ok = true;
    }
    level.push_back(c.level * f.points[i]);
  }
  Floor& floor = floor_[f.sensor];
  if (!floor.update(f.t, level)) return;
  for (int k = 0; k < 256; ++k) {
    if (!slices[k].ok) continue;
    const Vec3f o = slices[k].level * s.mount.p.cast<float>();
    const Eigen::Vector2f xy = slices[k].yaw * o.head<2>() + slices[k].xy;
    scan.origins[k] = Vec3f(xy.x(), xy.y(), floor.height(o));
  }
  scan.rays.resize(f.points.size());
  const float h_min = static_cast<float>(cfg_.map.h_min), slope = static_cast<float>(cfg_.h_slope);
  for (size_t i = 0; i < f.points.size(); ++i) {
    const Slice& c = slices[f.slice[i]];
    const Eigen::Vector2f xy = c.yaw * level[i].head<2>() + c.xy;
    const float h = floor.height(level[i]);
    scan.rays[i].p = Vec3f(xy.x(), xy.y(), h);
    scan.rays[i].origin = f.slice[i];
    scan.rays[i].hit = f.hit[i] && h >= h_min + slope * level[i].head<2>().norm();
  }

  poses_.at(f.t_last, &base);
  scan.up = (base.q * s.mount.q * Vec3::UnitZ()).cast<float>();
  map_.recenter(base.p.x(), base.p.y());
  std::vector<uint8_t>& labels = labels_[f.sensor];
  map_.label(scan, &labels);
  tracker_.update(scan, base.p.head<2>(), &labels);
  map_.insert(scan, labels);
  for (const Track& m : tracker_.moving(scan.t)) map_.clear_moving(scan.t, m.p.x(), m.p.y(), 0.5 * m.width + 0.15);
  if (keep_cloud_ && f.sensor == kLidar) {
    const auto cell = [](float v) { return static_cast<int64_t>(std::floor(10.0f * v)) & 0xfffff; };
    for (size_t i = 0; i < level.size(); ++i) {
      const Vec3f& p = scan.rays[i].p;
      if (f.hit[i] && labels[i] != kMoving && p.z() < static_cast<float>(cfg_.map.h_max))
        cloud_[cell(p.x()) << 40 | cell(p.y()) << 20 | cell(p.z())] = {f.t_last, {p.x(), p.y(), level[i].z() + slices[f.slice[i]].z, p.z()}};
    }
  }
  last_data_[f.sensor] = f.t_last;
  (f.sensor == kLidar ? timing_.lidar : timing_.camera) = now_ms() - t_start;
}

void Navigator::keep_cloud(bool on) {
  keep_cloud_ = on;
  if (!on) cloud_.clear();
}

Navigator::Cloud Navigator::cloud() {
  Cloud out;
  if (cloud_.empty()) return out;
  const Vec3 below = poses_.last().p + Vec3(0.0, 0.0, floor_[kLidar].plane()[2]);
  out.reserve(cloud_.size() + 1);
  out.push_back({static_cast<float>(below.x()), static_cast<float>(below.y()), static_cast<float>(below.z()), 0.0f});
  for (auto i = cloud_.begin(); i != cloud_.end();) {
    if (i->second.first < last_data_[kLidar] - 2.0) {
      i = cloud_.erase(i);
    } else {
      out.push_back(i->second.second);
      ++i;
    }
  }
  return out;
}

bool Navigator::set_goal(const Vec2& goal) {
  const Vec2 p = poses_.empty() ? Vec2(0.0, 0.0) : Vec2(poses_.last().p.head<2>()), d = goal - p;
  if (has_goal_ && !reached_ && (goal - goal_).norm() < cfg_.same_goal) {
    best_length_ += d.norm() - (goal_ - p).norm();  // only the robot's own way is progress
    goal_ = goal;
    return false;
  }
  goal_ = goal;
  has_goal_ = true;
  reached_ = false;
  goal_dir_ = d.norm() > 1e-3 ? Vec2(d.normalized()) : Vec2(Vec2::UnitX());
  guide_.clear();
  t_plan_ = t_impatient_ = -1e18;
  best_length_ = 1e18;
  return true;
}

void Navigator::cancel() { has_goal_ = reached_ = false; }

double Navigator::goal_distance() const {
  return has_goal_ && !poses_.empty() ? (goal_ - poses_.last().p.head<2>()).norm() : 0.0;
}

bool Navigator::ready(double t, Command* cmd) {
  cmd->lidar_ok = cfg_.lidar.enabled && t - last_data_[kLidar] < cfg_.lidar.timeout;
  cmd->camera_ok = cfg_.camera.enabled && t - last_data_[kCamera] < cfg_.camera.timeout;
  const bool sees = cfg_.lidar.enabled ? cmd->lidar_ok : cmd->camera_ok;
  if (sees && t - poses_.newest() < 0.3) {
    const double t0 = now_ms();
    map_.update(t);
    timing_.map = now_ms() - t0;
    return true;
  }
  cmd->state = State::kNoData;
  v_cmd_.setZero();
  t_cmd_ = t;
  return false;
}

Command Navigator::finish(double t, const Vec2& v, double wz, Command cmd) {
  const Pose& pose = poses_.last();
  const double yaw = pose.yaw();
  cmd.vx = v.x() * std::cos(yaw) + v.y() * std::sin(yaw);
  cmd.vy = -v.x() * std::sin(yaw) + v.y() * std::cos(yaw);
  cmd.wz = wz;
  v_cmd_ = v;
  wz_cmd_ = wz;
  t_cmd_ = t;
  return cmd;
}

// Does not turn the body into an obstacle.
double Navigator::limit_turn(double wz) const {
  const Pose& pose = poses_.last();
  const double here = shield_.clearance(map_, pose.p.head<2>(), pose.yaw());
  const double then = shield_.clearance(map_, pose.p.head<2>(), pose.yaw() + 0.3 * wz);
  return then < 0.0 && then < here - 0.01 ? 0.0 : wz;
}

Vec2 Navigator::velocity(double t) {
  // Odometry gives the velocity late: it is a mean over the last 0.2 s. The policy reacts strongly to its velocity and
  // would start to swing. The model of the robot's response to the commands has no delay.
  Vec3 v = Vec3::Zero();
  double yaw_rate = 0.0;
  if (!poses_.velocity(0.2, &v, &yaw_rate)) return v_est_;
  const double dt = std::min(0.2, std::max(0.0, t - t_cmd_));
  v_est_ += (1.0 - std::exp(-dt / cfg_.response)) * (v_cmd_ - v_est_);
  v_est_ += (1.0 - std::exp(-dt / 0.3)) * (v.head<2>() - v_est_);
  return v_est_;
}

Command Navigator::step(double t) {
  Command cmd;
  if (!ready(t, &cmd)) return cmd;
  const Pose& pose = poses_.last();
  const Vec2 p = pose.p.head<2>();
  const Vec2 v_now = velocity(t);
  if (!reached_) aside_ = false;
  if (!has_goal_) {
    cmd.state = State::kIdle;
    return finish(t, Vec2(0.0, 0.0), 0.0, cmd);
  }
  const double dist = (goal_ - p).norm();
  if (reached_ || dist < cfg_.goal_tolerance) {
    reached_ = true;
    cmd = drive(t, 0.0, 0.0, 0.0);
    if (cmd.state == State::kActive) cmd.state = State::kReached;
    return cmd;
  }
  cmd.state = State::kActive;
  const std::vector<Track> moving = tracker_.moving(t);

  // 1. Where to go next.
  double t0 = now_ms();
  if (cfg_.use_guide) {
    if (t - t_plan_ >= cfg_.guide.period - 1e-6) {
      plan_ = guide_.plan(map_, p, goal_);
      t_plan_ = t;
    }
  } else {
    plan_.found = true;
    plan_.point = goal_;
    plan_.length = dist;
  }
  timing_.guide = now_ms() - t0;
  // Between obstacles the policy can come to a standstill, or swing back and forth without end.
  if (plan_.length < best_length_ - 0.2) {
    best_length_ = plan_.length;
    t_progress_ = t;
  } else if (t - t_progress_ > cfg_.patience) {
    best_length_ = plan_.length;
    t_progress_ = t_impatient_ = t;
  }
  cmd.impatient = cfg_.use_guide && t - t_impatient_ < cfg_.patience;
  const Vec2 to_point = plan_.point - p;
  const Vec2 dir = to_point.norm() > 0.05 ? Vec2(to_point.normalized()) : Vec2((goal_ - p) / dist);
  if (cfg_.use_guide) goal_dir_ = dir;

  // 2. The velocity the policy wants.
  t0 = now_ms();
  const double goal_angle = std::atan2(goal_dir_.y(), goal_dir_.x());
  bool clear = true;
  for (int i = 0; i < kRays; ++i) {
    ranges_[i] = map_.raycast(p.x(), p.y(), goal_angle + i * 2.0 * M_PI / kRays, kScanRange, cfg_.inflation);
    clear = clear && ranges_[i] >= kScanRange;
  }
  const double top = std::min(cfg_.v_max, std::max(0.0, speed_));
  const double v_max = cfg_.camera.enabled && !cmd.camera_ok ? std::min(top, cfg_.slow_without_camera) : top;
  const double scale = cfg_.policy_speed > 0.0 && v_max > 0.05 ? cfg_.policy_speed / v_max : 1.0;
  std::vector<PolicyObstacle> obstacles;
  for (const Track& m : moving) {
    obstacles.push_back({m.p, scale * m.v, m.width, m.top});
    clear = clear && (m.p - p).norm() > kScanRange;
  }
  obs_ = make_observation(p, scale * v_now, -floor_[kLidar].plane()[2], p + dir * std::max(plan_.length, dist), goal_dir_, ranges_,
                          obstacles, cfg_.width_margin);
  Vec2 want;
  if (clear || !cfg_.use_policy || !policy_ok_) {
    want = v_max * dir;
  } else if (cmd.impatient) {
    want = 0.5 * v_max * dir;
  } else {
    const std::array<double, 3> a = policy_.forward(obs_);
    want = Eigen::Rotation2Dd(goal_angle) * Vec2((2.0 * a[0] - 1.0) * v_max, (2.0 * a[1] - 1.0) * v_max);
    if (want.norm() > v_max) want *= v_max / want.norm();
  }
  if (dist < cfg_.slow_radius) {
    const double limit = v_max * std::max(0.25, dist / cfg_.slow_radius);
    if (want.norm() > limit) want *= limit / want.norm();
  }
  if (want.norm() > cfg_.v_unseen && !shield_.seen_ahead(map_, p, pose.yaw(), want.normalized())) want *= cfg_.v_unseen / want.norm();
  timing_.policy = now_ms() - t0;

  // 3. Heading: the camera looks where the robot goes. If that is far to the side, the robot turns before it walks.
  const double err = wrap(std::atan2(dir.y(), dir.x()) - pose.yaw());
  double wz = limit_turn(std::min(cfg_.yaw_rate_max, std::max(-cfg_.yaw_rate_max, 2.0 * err)));
  if (std::abs(err) > 0.8) want *= std::max(0.2, 1.0 - (std::abs(err) - 0.8) / 0.8);
  const double dt = std::min(0.2, std::max(0.0, t - t_cmd_));
  const Vec2 dv = want - v_cmd_;
  if (dv.norm() > cfg_.accel * dt) want = v_cmd_ + dv * (cfg_.accel * dt / dv.norm());

  // 4. The shield.
  t0 = now_ms();
  if (cfg_.use_shield) {
    const ShieldResult r = shield_.filter(map_, moving, pose, v_now, wz, want, 0.0, Aside::kFree, keep_out_);
    want = r.v;
    cmd.shielded = r.changed;
    cmd.stuck = r.stuck;
    if (r.aside) wz = 0.0;
  }
  timing_.shield = now_ms() - t0;
  return finish(t, want, wz, cmd);
}

Command Navigator::drive(double t, double vx, double vy, double wz, double extra_margin, Aside aside) {
  Command cmd;
  if (!ready(t, &cmd)) return cmd;
  cmd.state = State::kActive;
  const Pose& pose = poses_.last();
  const Vec2 v_now = velocity(t);
  Vec2 want = Eigen::Rotation2Dd(pose.yaw()) * Vec2(vx, vy);
  if (!cfg_.step_aside) aside = Aside::kNever;
  // After a step aside, it comes to rest gently, unless that would lead it onto the edge of its dock.
  const Vec2 p = pose.p.head<2>(), rest = p + (cfg_.response + 0.5 * v_cmd_.norm() / cfg_.accel_after) * v_cmd_;
  const double nearest = aside == Aside::kYield ? std::min(keep_out_.radius, (p - keep_out_.p).norm()) : 0.0;
  if (aside == Aside::kNever || (rest - keep_out_.p).norm() < nearest) aside_ = false;
  if (aside_) {
    const Vec2 dv = want - v_cmd_;
    const double most = cfg_.accel_after * std::min(0.2, std::max(0.0, t - t_cmd_));
    aside_ = dv.norm() > most;
    if (aside_) want = v_cmd_ + dv * (most / dv.norm());
  }
  double turn = limit_turn(wz);
  const std::vector<Track> moving = tracker_.moving(t);
  ShieldResult r = shield_.filter(map_, moving, pose, v_now, turn, want, extra_margin, aside, keep_out_);
  if (r.stuck && turn != 0.0) {
    // If somebody is so near that the turning body would touch them, it does not turn. Beside an obstacle, it first walks
    // on if it is to walk, too. Otherwise it turns: limit_turn has made sure that it does not touch anything.
    const ShieldResult still = shield_.filter(map_, moving, pose, v_now, 0.0, want, extra_margin, aside, keep_out_);
    if (r.crowded || still.v.norm() > 0.06) {
      turn = 0.0;
      r = still;
    }
  }
  cmd.shielded = r.changed || turn != wz;
  cmd.stuck = r.stuck;
  if (r.aside) {
    aside_ = true;
    cmd.state = State::kYielding;
    return finish(t, r.v, 0.0, cmd);
  }
  // If next to nothing is left of the velocity, the robot stands still. It would drift if it stepped in its place.
  if (cmd.shielded && r.v.norm() < 0.06 && std::abs(turn) < 0.15) return finish(t, Vec2(0.0, 0.0), 0.0, cmd);
  return finish(t, r.v, turn, cmd);
}

}  // namespace navrl_go2
