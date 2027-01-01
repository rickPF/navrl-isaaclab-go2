#include "geometry.hpp"

#include <algorithm>
#include <array>

namespace navrl_go2 {

void PoseBuffer::add(double t, const Pose& pose) {
  if (!buf_.empty() && t <= buf_.back().first) {
    if (t > buf_.back().first - 1.0) return;  // late or repeated message
    buf_.clear();                             // the clock was set back
  }
  buf_.emplace_back(t, pose);
  while (t - buf_.front().first > 3.0) buf_.pop_front();
}

bool PoseBuffer::at(double t, Pose* out, double max_gap) const {
  if (buf_.empty()) return false;
  if (t >= buf_.back().first) {
    *out = buf_.back().second;
    return t - buf_.back().first <= max_gap;
  }
  if (t <= buf_.front().first) {
    *out = buf_.front().second;
    return buf_.front().first - t <= max_gap;
  }
  auto hi = std::lower_bound(buf_.begin(), buf_.end(), t,
                             [](const std::pair<double, Pose>& a, double b) { return a.first < b; });
  auto lo = hi - 1;
  const double s = (t - lo->first) / (hi->first - lo->first);
  out->p = (1.0 - s) * lo->second.p + s * hi->second.p;
  out->q = lo->second.q.slerp(s, hi->second.q);
  return true;
}

bool PoseBuffer::velocity(double window, Vec3* v, double* yaw_rate) const {
  if (buf_.size() < 2) return false;
  const double t1 = buf_.back().first;
  Pose p0;
  double t0 = std::max(t1 - window, buf_.front().first);
  if (!at(t0, &p0) || t1 - t0 < 1e-3) return false;
  *v = (buf_.back().second.p - p0.p) / (t1 - t0);
  *yaw_rate = wrap(buf_.back().second.yaw() - p0.yaw()) / (t1 - t0);
  return true;
}

namespace {
Eigen::Quaterniond rotation(const Vec3& w) {
  const double a = w.norm();
  return a > 1e-9 ? Eigen::Quaterniond(Eigen::AngleAxisd(a, w / a)) : Eigen::Quaterniond::Identity();
}
}  // namespace

Eigen::Quaterniond PosePredictor::turn(Eigen::Quaterniond q, double t0, double t1) const {
  auto it = std::upper_bound(gyro_.begin(), gyro_.end(), t0,
                             [](double a, const std::pair<double, Vec3>& b) { return a < b.first; });
  for (double t = t0; t < t1 && it != gyro_.end(); ++it) {  // a sample holds for the time before it
    const double end = std::min(it->first, t1);
    q = q * rotation(it->second * (end - t));
    t = end;
  }
  return q.normalized();
}

void PosePredictor::add_pose(double t, const Pose& pose, PoseBuffer* out) {
  if (has_pose_ && t <= t_) {
    if (t > t_ - 1.0) return;
    clear();
  }
  const bool gyro = has_pose_ && !gyro_.empty() && gyro_.back().first > t - 0.05 && t - t_ < 0.5;
  if (gyro) {
    out->cut(t_);
    const Eigen::Quaterniond miss = turn(pose_.q, t_, t).conjugate() * pose.q;
    for (const auto& s : gyro_) {
      if (s.first <= t_ || s.first >= t) continue;
      const double a = (s.first - t_) / (t - t_);
      out->add(s.first, {(1.0 - a) * pose_.p + a * pose.p, turn(pose_.q, t_, s.first) * Eigen::Quaterniond::Identity().slerp(a, miss)});
    }
    const Vec3 v = (pose.p - pose_.p) / (t - t_);
    v_ += 0.6 * (v - v_);
  } else {
    v_.setZero();
    out->cut(t);
  }
  out->add(t, pose);
  has_pose_ = true;
  t_ = t;
  pose_ = pose;
  while (!gyro_.empty() && gyro_.front().first < t - 0.5) gyro_.pop_front();
  for (const auto& s : gyro_)
    if (s.first > t) out->add(s.first, {pose_.p + (s.first - t_) * v_, turn(pose_.q, t_, s.first)});
}

void PosePredictor::add_gyro(double t, const Vec3& w, PoseBuffer* out) {
  if (!gyro_.empty() && t <= gyro_.back().first) {
    if (t > gyro_.back().first - 1.0) return;
    clear();
  }
  gyro_.emplace_back(t, w);
  if (gyro_.size() > 2000) gyro_.pop_front();
  if (!has_pose_ || t <= out->newest() || t - t_ > 0.35) return;  // without new poses it stops, and so does the robot
  const Pose& last = out->last();
  out->add(t, {pose_.p + (t - t_) * v_, (last.q * rotation(w * (t - out->newest()))).normalized()});
}

bool Floor::update(double t, const std::vector<Vec3f>& pts) {
  // Height of the candidates over the expected floor. The lowest clear peak of their histogram is the floor; a large
  // flat obstacle would make a second, higher peak.
  constexpr int kBins = 31;
  const float band = static_cast<float>(cfg_.band), r2 = static_cast<float>(cfg_.range * cfg_.range);
  std::array<int, kBins> hist{}, high{};
  const float bin = 2.0f * band / kBins;
  int n = 0, above = 0;
  for (const Vec3f& p : pts) {
    if (p.x() * p.x() + p.y() * p.y() > r2) continue;
    const float h = height(p);
    if (h >= band && h < 3.0f * band) {
      ++high[std::min(kBins - 1, static_cast<int>((h - band) / bin))];
      ++above;
    }
    if (std::abs(h) >= band) continue;
    ++hist[std::min(kBins - 1, static_cast<int>((h + band) / bin))];
    ++n;
  }
  if (n < cfg_.min_points) {
    // Few points where the floor should be. If the robot lies on it, the floor is a narrow peak higher up. If a wall
    // hides the floor, its points are spread over all heights, and the frame is as good as any other.
    int top = 0;
    for (int i = 2; i + 2 < kBins; ++i) top = std::max(top, high[i - 2] + high[i - 1] + high[i] + high[i + 1] + high[i + 2]);
    return above < 4 * cfg_.min_points || 2 * top < above;
  }
  int best = 0;
  std::array<int, kBins> sum{};
  for (int i = 1; i + 1 < kBins; ++i) {
    sum[i] = hist[i - 1] + hist[i] + hist[i + 1];
    best = std::max(best, sum[i]);
  }
  int peak = 1;
  while (peak + 1 < kBins && !(sum[peak] >= 0.3 * best && sum[peak] >= sum[peak + 1])) ++peak;
  const float h0 = -band + (peak + 0.5f) * bin;

  // Least squares around the peak, twice with a narrower band.
  Vec3 fit(n_[0], n_[1], n_[2] + h0);
  for (const double w : {0.05, 0.03}) {
    Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
    Vec3 b = Vec3::Zero();
    int used = 0;
    for (const Vec3f& p : pts) {
      if (p.x() * p.x() + p.y() * p.y() > r2) continue;
      const Vec3 row(p.x(), p.y(), 1.0);
      if (std::abs(p.z() - row.dot(fit)) > w) continue;
      A += row * row.transpose();
      b += row * p.z();
      ++used;
    }
    if (used < cfg_.min_points / 2) return true;
    // Few or badly spread points: stay close to the previous slope and height.
    const Vec3 lambda(0.05 * used + 5.0, 0.05 * used + 5.0, 1.0);
    A += lambda.asDiagonal();
    b += lambda.cwiseProduct(Vec3(n_[0], n_[1], fit[2]));
    fit = A.ldlt().solve(b);
  }
  if (std::hypot(fit[0], fit[1]) > cfg_.max_slope || std::abs(fit[2] + cfg_.stand_height) > 0.25) return true;
  const bool here = !seen_ || std::abs(fit[2] - n_[2]) < cfg_.max_step;

  const double alpha = seen_ ? 1.0 - std::exp(-std::min(1.0, std::max(0.0, t - last_t_)) / cfg_.tau) : 1.0;
  n_ += alpha * (fit - n_);
  seen_ = true;
  last_t_ = t;
  return here;
}

}  // namespace navrl_go2
