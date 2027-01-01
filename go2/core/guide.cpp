#include "guide.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <utility>

namespace navrl_go2 {

GuideResult Guide::plan(const FusionMap& map, const Vec2& robot, const Vec2& goal) {
  const int n = map.size();
  const double res = map.config().res;
  const Vec2 corner = map.corner();
  const std::vector<float>& dist = map.distance_grid();
  const auto cell = [&](const Vec2& p) {
    return Eigen::Vector2i(static_cast<int>(std::floor((p.x() - corner.x()) / res)),
                           static_cast<int>(std::floor((p.y() - corner.y()) / res)));
  };
  const auto centre = [&](int c) { return Vec2(corner + res * Vec2(c / n + 0.5, c % n + 0.5)); };

  // Cost of a step into each cell; 0 = blocked.
  cost_.resize(static_cast<size_t>(n) * n);
  const float r = static_cast<float>(cfg_.radius), soft = static_cast<float>(cfg_.comfort);
  for (size_t i = 0; i < cost_.size(); ++i)
    cost_[i] = dist[i] < r ? 0.0f : 1.0f + static_cast<float>(cfg_.weight) * std::max(0.0f, (soft - dist[i]) / (soft - r));
  // The previous path is a little cheaper, so that the plan does not jump between two equal ways.
  for (const Vec2& p : previous_) {
    const Eigen::Vector2i c = cell(p);
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy) {
        const int x = c.x() + dx, y = c.y() + dy;
        if (x >= 0 && y >= 0 && x < n && y < n && cost_[x * n + y] >= 1.0f) cost_[x * n + y] = 0.8f + 0.8f * (cost_[x * n + y] - 1.0f);
      }
  }

  GuideResult out;
  const Eigen::Vector2i s = cell(robot);
  out.point = goal;
  out.length = (goal - robot).norm();
  if (s.x() < 1 || s.y() < 1 || s.x() >= n - 1 || s.y() >= n - 1) return out;
  // The robot may stand closer to an obstacle than a path may lead: it can always leave.
  for (int dx = -3; dx <= 3; ++dx)
    for (int dy = -3; dy <= 3; ++dy) {
      const int x = s.x() + dx, y = s.y() + dy;
      if (x >= 0 && y >= 0 && x < n && y < n && cost_[x * n + y] == 0.0f && dist[x * n + y] > 0.0f) cost_[x * n + y] = 6.0f;
    }

  // A*. It ends at the goal, or at the edge of the map if the goal lies outside.
  g_.assign(cost_.size(), 1e30f);
  parent_.assign(cost_.size(), -1);
  closed_.assign(cost_.size(), 0);
  using Item = std::pair<float, int>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
  const auto h = [&](int c) { return static_cast<float>(0.8 * (goal - centre(c)).norm() / res); };
  const int start = s.x() * n + s.y();
  g_[start] = 0.0f;
  open.push({h(start), start});
  int end = -1, best = start;
  float best_h = h(start);
  while (!open.empty()) {
    const int c = open.top().second;
    open.pop();
    if (closed_[c]) continue;
    closed_[c] = 1;
    const int x = c / n, y = c % n;
    const float hc = h(c);
    if (hc < best_h) {
      best_h = hc;
      best = c;
    }
    if (hc < 1.0f || x == 0 || y == 0 || x == n - 1 || y == n - 1) {
      end = c;
      break;
    }
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy) {
        const int q = (x + dx) * n + y + dy;
        if ((dx == 0 && dy == 0) || closed_[q] || cost_[q] == 0.0f) continue;
        const float g = g_[c] + (dx != 0 && dy != 0 ? 1.41421356f : 1.0f) * 0.5f * (cost_[c] + cost_[q]);
        if (g < g_[q]) {
          g_[q] = g;
          parent_[q] = c;
          open.push({g + h(q), q});
        }
      }
  }
  out.found = end >= 0;
  if (end < 0) end = best;
  for (int c = end; c >= 0; c = parent_[c]) out.path.push_back(centre(c));
  std::reverse(out.path.begin(), out.path.end());
  previous_ = out.path;
  if (out.path.size() < 2) return out;

  // The farthest point of the path that can be reached in a straight line.
  out.length = 0.0;
  std::vector<double> at(out.path.size(), 0.0);
  for (size_t i = 1; i < out.path.size(); ++i) at[i] = at[i - 1] + (out.path[i] - out.path[i - 1]).norm();
  const double here = map.distance(robot.x(), robot.y());
  const double need = std::min(cfg_.radius, std::max(0.0, here - 0.05));
  size_t k = 1;
  for (size_t i = 1; i < out.path.size() && at[i] <= cfg_.look_ahead; ++i) {
    const Vec2 d = out.path[i] - robot;
    const int steps = std::max(1, static_cast<int>(d.norm() / (0.5 * res)));
    bool clear = true;
    for (int j = 1; j <= steps && clear; ++j) {
      const Vec2 p = robot + d * j / steps;
      clear = map.distance(p.x(), p.y()) >= need;
    }
    if (clear) k = i;
  }
  out.point = out.path[k];
  const double rest = out.found ? (goal - out.path.back()).norm() : 0.0;
  out.length = (out.path[k] - robot).norm() + at.back() - at[k] + rest;
  if (out.found && k + 1 == out.path.size() && rest < 2.0 * res) out.point = goal;
  return out;
}

}  // namespace navrl_go2
