#include "tracker.hpp"

#include <algorithm>
#include <cmath>

namespace navrl_go2 {

namespace {
constexpr double kShrink = 0.05;  // share by which a track becomes narrower with a narrower detection: it may show only a part
constexpr double kInside = 0.15;  // tolerance for a second part of the same obstacle [m]
constexpr double kCell = 0.1;     // [m]

// A square of cells with the robot in its middle.
struct Cells {
  int n;
  Vec2 corner;
  Cells(double range, const Vec2& robot)
      : n(2 * static_cast<int>(std::ceil(range / kCell))), corner(robot - Vec2::Constant(0.5 * n * kCell)) {}
  size_t size() const { return static_cast<size_t>(n) * n; }
  int at(double x, double y) const {  // -1: outside
    const int i = static_cast<int>(std::floor((x - corner.x()) / kCell));
    const int j = static_cast<int>(std::floor((y - corner.y()) / kCell));
    return i < 0 || j < 0 || i >= n || j >= n ? -1 : i * n + j;
  }
  template <class F>
  void around(int c, int r, F&& f) const {  // calls f for cell c and those that are at most r cells away
    for (int i = std::max(0, c / n - r); i <= std::min(n - 1, c / n + r); ++i)
      for (int j = std::max(0, c % n - r); j <= std::min(n - 1, c % n + r); ++j) f(i * n + j);
  }
};
}  // namespace

double Tracker::reach(const Track& k) const { return 0.5 * std::max(k.width, cfg_.new_width) + kInside; }

void Tracker::decide(const Scan& scan, const Vec2& robot, std::vector<uint8_t>* labels) const {
  // While the robot walks around a pillar, it sees more and more of it. These points are next to static ones, so they do not
  // belong to somebody who is there at that moment. Otherwise, his or her track would stay at the pillar.
  const Cells cells(cfg_.range, robot);
  std::vector<uint8_t> done(cells.size(), 0), beside(cells.size(), 0);
  for (size_t i = 0; i < scan.rays.size(); ++i) {
    const Vec3f& p = scan.rays[i].p;
    if ((*labels)[i] != kStatic || p.z() < cfg_.min_height[scan.sensor]) continue;
    const int c = cells.at(p.x(), p.y());
    if (c < 0 || done[c]) continue;
    done[c] = 1;
    cells.around(c, 1, [&](int b) { beside[b] = 1; });
  }
  for (size_t i = 0; i < scan.rays.size(); ++i) {
    if ((*labels)[i] != kNew) continue;
    const Vec2 q = scan.rays[i].p.head<2>().cast<double>();
    const int c = cells.at(q.x(), q.y());
    const bool part = !(c >= 0 && beside[c]) && std::any_of(tracks_.begin(), tracks_.end(), [&](const Track& k) {
      return k.moving && (q - k.p).norm() < reach(k);
    });
    (*labels)[i] = part ? kNovel : kStatic;
  }
}

void Tracker::detect(const Scan& scan, const Vec2& robot, const std::vector<uint8_t>& labels,
                     std::vector<Detection>* out) const {
  out->clear();
  const Cells cells(cfg_.range, robot);
  const auto cell = [&](const Vec3f& p) { return cells.at(p.x(), p.y()); };
  std::vector<int> group(cells.size(), -1);  // -1: empty, 0: novel, >0: group number
  std::vector<int> seeds;
  std::vector<bool> is_static(group.size(), false);
  const float min_height = static_cast<float>(cfg_.min_height[scan.sensor]);
  int static_cells = 0;
  for (size_t i = 0; i < scan.rays.size(); ++i) {
    if (labels[i] == kNone || scan.rays[i].p.z() < min_height) continue;
    const int c = cell(scan.rays[i].p);
    if (c < 0) continue;
    if (labels[i] == kNovel && group[c] < 0) {
      group[c] = 0;
      seeds.push_back(c);
    } else if (labels[i] == kStatic && !is_static[c]) {
      is_static[c] = true;
      ++static_cells;
    }
  }
  const double novel_cells = static_cast<double>(seeds.size());
  if (seeds.empty() || (novel_cells * kCell * kCell > cfg_.jump_area && novel_cells > static_cells)) return;

  int groups = 0;
  std::vector<int> stack;
  for (const int s : seeds) {
    if (group[s] != 0) continue;
    group[s] = ++groups;
    stack.assign(1, s);
    while (!stack.empty()) {
      const int c = stack.back();
      stack.pop_back();
      cells.around(c, 2, [&](int b) {
        if (group[b] != 0) return;
        group[b] = groups;
        stack.push_back(b);
      });
    }
  }

  std::vector<std::vector<int>> rays(groups + 1);
  for (size_t i = 0; i < scan.rays.size(); ++i) {
    if (!scan.rays[i].hit || labels[i] == kStatic || scan.rays[i].p.z() > cfg_.top_max) continue;
    const int c = cell(scan.rays[i].p);
    if (c >= 0 && group[c] > 0) rays[group[c]].push_back(static_cast<int>(i));
  }
  Detection d;
  for (int g = 1; g <= groups; ++g) {
    // Two people side by side, or one who passes another, are one group. Tracks that were there before keep them apart:
    // each takes the points that are nearest to where it should be now. What is still wider than a person is cut in two.
    std::vector<const Track*> in;
    for (const Track& k : tracks_) {
      const int c = cells.at(k.p.x(), k.p.y());
      if (!k.moving || c < 0) continue;
      bool near = false;
      cells.around(c, 2, [&](int b) { near |= group[b] == g; });
      if (near) in.push_back(&k);
    }
    const bool whole = make_detection(scan, labels, rays[g], &d);
    if (in.empty() && !whole) continue;
    std::vector<std::vector<int>> part(in.size() + 1);
    if (in.size() < 2 && whole) {
      part[0] = std::move(rays[g]);
    } else {
      for (const int i : rays[g]) {
        const Vec2 q = scan.rays[i].p.head<2>().cast<double>();
        size_t best = in.size();
        double r = 1e9;
        for (size_t k = 0; k < in.size(); ++k) {
          const double e = (q - in[k]->p).norm();
          if (e < 0.5 * in[k]->width + 0.25 && e < r) {
            r = e;
            best = k;
          }
        }
        part[best].push_back(i);
      }
    }
    for (size_t k = 0; k < part.size(); ++k) {
      if (!make_detection(scan, labels, part[k], &d)) continue;
      if (d.single()) {
        out->push_back(d);
        continue;
      }
      std::vector<int> two[2];
      cut(scan, part[k], k < in.size() ? &in[k]->p : nullptr, two);
      for (std::vector<int>& t : two)
        if (make_detection(scan, labels, std::move(t), &d)) out->push_back(d);
    }
  }
}

void Tracker::cut(const Scan& scan, const std::vector<int>& rays, const Vec2* first, std::vector<int> (&two)[2]) const {
  // k-means. Cells count, not points: there are more points on what is nearer.
  std::vector<std::pair<int, int>> cells;
  for (const int i : rays)
    if (scan.rays[i].p.z() >= cfg_.min_height[scan.sensor])
      cells.emplace_back(static_cast<int>(std::floor(scan.rays[i].p.x() / 0.05f)), static_cast<int>(std::floor(scan.rays[i].p.y() / 0.05f)));
  std::sort(cells.begin(), cells.end());
  cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
  const auto middle = [](const std::pair<int, int>& c) { return Vec2(0.05 * (c.first + 0.5), 0.05 * (c.second + 0.5)); };
  const auto farthest = [&](const Vec2& from) {
    Vec2 best = from;
    for (const auto& c : cells)
      if ((middle(c) - from).norm() > (best - from).norm()) best = middle(c);
    return best;
  };
  Vec2 m[2];
  m[0] = first ? *first : farthest(middle(cells.front()));
  m[1] = farthest(m[0]);
  for (int step = 0; step < 10; ++step) {
    Vec2 sum[2] = {Vec2::Zero(), Vec2::Zero()};
    int n[2] = {0, 0};
    for (const auto& c : cells) {
      const Vec2 q = middle(c);
      const int k = (q - m[0]).squaredNorm() > (q - m[1]).squaredNorm();
      sum[k] += q;
      ++n[k];
    }
    if (n[0] == 0 || n[1] == 0) break;
    for (int k = 0; k < 2; ++k) m[k] = sum[k] / n[k];
  }
  for (const int i : rays) {
    const Vec2 q = scan.rays[i].p.head<2>().cast<double>();
    two[(q - m[0]).squaredNorm() > (q - m[1]).squaredNorm()].push_back(i);
  }
}

bool Tracker::make_detection(const Scan& scan, const std::vector<uint8_t>& labels, std::vector<int> rays, Detection* d) const {
  Vec2 mean = Vec2::Zero(), eye = Vec2::Zero();
  int n = 0, novel = 0;
  d->top = 0.0;
  for (const int i : rays) {
    const Vec3f& p = scan.rays[i].p;
    d->top = std::max(d->top, static_cast<double>(p.z()));
    if (p.z() < cfg_.min_height[scan.sensor]) continue;
    mean += p.head<2>().cast<double>();
    eye += scan.origins[scan.rays[i].origin].head<2>().cast<double>();
    ++n;
    novel += labels[i] == kNovel;
  }
  if (novel < cfg_.min_points[scan.sensor]) return false;
  mean /= static_cast<double>(n);
  eye /= static_cast<double>(n);
  const Vec2 dir = (mean - eye).normalized(), side(-dir.y(), dir.x());
  double lo = 1e9, hi = -1e9, near = 1e9, far = -1e9;
  d->lo.setConstant(1e9);
  d->hi.setConstant(-1e9);
  for (const int i : rays) {
    if (scan.rays[i].p.z() < cfg_.min_height[scan.sensor]) continue;
    const Vec2 q = scan.rays[i].p.head<2>().cast<double>(), e = q - mean;
    d->lo = d->lo.cwiseMin(q);
    d->hi = d->hi.cwiseMax(q);
    lo = std::min(lo, e.dot(side));
    hi = std::max(hi, e.dot(side));
    near = std::min(near, e.dot(dir));
    far = std::max(far, e.dot(dir));
  }
  if (hi - lo > cfg_.max_width || far - near > cfg_.max_width) return false;
  // Only the near side is seen. Its mean lies about 0.4 widths in front of the centre. At the edge of the view, only a
  // narrow part is visible of something that is wider.
  d->width = std::max(0.1, hi - lo);
  d->length = far - near;
  d->depth = std::max(0.15, 0.4 * d->width);
  d->side = side;
  d->p = mean + 0.5 * (lo + hi) * side + d->depth * dir;
  d->rays = std::move(rays);
  return true;
}

void Tracker::predict(Track* k, double t) const {
  const double dt = t - k->t;
  if (dt <= 0.0) return;
  Eigen::Matrix4d F = Eigen::Matrix4d::Identity();
  F(0, 2) = F(1, 3) = dt;
  const double q = cfg_.accel * cfg_.accel, a = 0.25 * dt * dt * dt * dt * q, b = 0.5 * dt * dt * dt * q, c = dt * dt * q;
  Eigen::Matrix4d Q = Eigen::Matrix4d::Zero();
  Q(0, 0) = Q(1, 1) = a;
  Q(0, 2) = Q(2, 0) = Q(1, 3) = Q(3, 1) = b;
  Q(2, 2) = Q(3, 3) = c;
  k->P = F * k->P * F.transpose() + Q;
  k->p += dt * k->v;
  k->t = t;
}

void Tracker::set_truth(std::vector<Track> tracks) {
  for (Track& k : tracks) {
    k.t_walked = k.t;
    if (k.v.norm() < kWalking)
      for (const Track& old : tracks_)
        if (old.id == k.id) k.t_walked = old.t_walked;
  }
  truth_ = true;
  tracks_ = std::move(tracks);
}

void Tracker::update(const Scan& scan, const Vec2& robot, std::vector<uint8_t>* labels) {
  if (truth_) {
    for (uint8_t& l : *labels)
      if (l == kNew) l = kStatic;
    for (size_t i = 0; i < scan.rays.size(); ++i)
      for (const Track& k : tracks_) {
        const Vec2 d = scan.rays[i].p.head<2>().cast<double>() - k.p - (scan.t - k.t) * k.v;
        if ((*labels)[i] != kNone && d.norm() < 0.5 * k.width + 0.12) (*labels)[i] = kMoving;
      }
    return;
  }
  for (Track& k : tracks_) predict(&k, scan.t);
  decide(scan, robot, labels);
  std::vector<Detection> found;
  detect(scan, robot, *labels, &found);

  // Something in front of a person can hide a part of him or her, and so can the edge of the view. The middle of the visible
  // part is not the middle of the person then. All that is known is that the part fits into the width of the person, so its
  // middle may be off by up to slack() to both sides.
  const auto slack = [](const Track& k, const Detection& d) { return 0.5 * std::max(0.0, k.width - d.width); };
  // The way from the track to a detection that slack() does not explain. A detection shows the obstacle as it was in the middle
  // of the scan. How far its middle is behind the visible part depends on the width of the whole: of something round, 0.4
  // widths, or less if only the edge is visible.
  const auto off = [&](const Track& k, const Detection& d) {
    Vec2 e = d.p - k.p + 0.5 * scan.span * k.v;
    const double depth = 0.4 * k.width * std::min(1.0, 0.5 + d.width / k.width);
    if (d.width < k.width) e += (depth - d.depth) * Vec2(d.side.y(), -d.side.x());
    const double most = slack(k, d);
    return Vec2(e - std::clamp(e.dot(d.side), -most, most) * d.side);
  };

  // Something in front of a person can also cut him or her into two parts. A person who is so close that the middle is nearer
  // than the shortest range of the camera has two parts, too. Both are where the track is.
  const auto at = [&](const Track& k, const Detection& d) {
    return std::abs((d.p - k.p).dot(d.side)) + 0.5 * d.width < reach(k) && (d.p - k.p).norm() < reach(k);
  };

  // Nearest pairs first. The second part of somebody does not belong to another person, who is hidden behind him or her.
  struct Pair {
    double d;
    int track, det;
  };
  std::vector<Pair> pairs;
  for (size_t j = 0; j < found.size(); ++j) {
    const bool taken = std::any_of(tracks_.begin(), tracks_.end(), [&](const Track& k) { return at(k, found[j]); });
    for (size_t i = 0; i < tracks_.size(); ++i) {
      const double d = off(tracks_[i], found[j]).norm();
      if (d < cfg_.gate && (!taken || at(tracks_[i], found[j]))) pairs.push_back({d, static_cast<int>(i), static_cast<int>(j)});
    }
  }
  std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.d < b.d; });
  std::vector<bool> track_done(tracks_.size(), false), det_done(found.size(), false);
  const double r = cfg_.sigma[scan.sensor] * cfg_.sigma[scan.sensor];
  for (const Pair& m : pairs) {
    if (track_done[m.track] || det_done[m.det]) continue;
    track_done[m.track] = det_done[m.det] = true;
    Track& k = tracks_[m.track];
    const Detection& d = found[m.det];
    k.t_seen = scan.t;
    const double s = slack(k, d);
    const Eigen::Matrix2d S = k.P.topLeftCorner<2, 2>() + r * Eigen::Matrix2d::Identity() + s * s / 3.0 * d.side * d.side.transpose();
    const Eigen::Matrix<double, 4, 2> K = k.P.leftCols<2>() * S.inverse();
    const Eigen::Vector4d dx = K * off(k, d);
    k.P = (k.P - K * k.P.topRows<2>()).eval();
    k.p += dx.head<2>();
    k.v += dx.tail<2>();
    if (k.v.norm() >= kWalking) k.t_walked = scan.t;
    k.width += (d.width > k.width ? 0.3 : kShrink) * (d.width - k.width);
    k.top = std::max(d.top, k.top + 0.1 * (d.top - k.top));
    if (!k.seen_by[scan.sensor]) {
      k.lo[scan.sensor] = d.lo;
      k.hi[scan.sensor] = d.hi;
      k.seen_by[scan.sensor] = true;
    }
    ++k.hits;
    if (!k.moving && k.hits >= cfg_.confirm_hits && scan.t - k.t_first >= cfg_.confirm_age && k.v.norm() > cfg_.confirm_speed) {
      const int axis = std::abs(k.v.x()) > std::abs(k.v.y()) ? 0 : 1;
      const double sign = k.v[axis] > 0.0 ? 1.0 : -1.0;
      const double a = sign * (d.lo[axis] - k.lo[scan.sensor][axis]), b = sign * (d.hi[axis] - k.hi[scan.sensor][axis]);
      k.moving = std::min(a, b) > cfg_.confirm_travel;
    }
    if (k.moving)
      for (const int i : d.rays) (*labels)[i] = kMoving;
  }
  for (size_t j = 0; j < found.size(); ++j) {
    if (det_done[j]) continue;
    const Detection& d = found[j];
    if (std::any_of(tracks_.begin(), tracks_.end(), [&](const Track& k) { return k.moving && at(k, d); })) {  // a second part
      for (const int i : d.rays) (*labels)[i] = kMoving;
      continue;
    }
    Track k;
    k.id = next_id_++;
    k.p = d.p;
    k.lo[scan.sensor] = d.lo;
    k.hi[scan.sensor] = d.hi;
    k.width = d.width;
    k.top = d.top;
    k.t = k.t_first = k.t_seen = k.t_walked = scan.t;
    k.hits = 1;
    k.seen_by[scan.sensor] = true;
    k.P.diagonal() << r, r, 1.0, 1.0;
    tracks_.push_back(k);
  }
  tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                               [&](const Track& k) { return scan.t - k.t_seen > cfg_.lost; }),
                tracks_.end());
}

std::vector<Track> Tracker::moving(double t) const {
  std::vector<Track> out;
  for (Track k : tracks_) {
    if (!k.moving) continue;
    k.p += std::min(0.5, std::max(0.0, t - k.t)) * k.v;
    out.push_back(k);
  }
  return out;
}

}  // namespace navrl_go2
