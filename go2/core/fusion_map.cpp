#include "fusion_map.hpp"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <limits>

namespace navrl_go2 {

constexpr float kLeft = 3.0f;  // voxels that become free within this time belong to the same thing that leaves [s]

FusionMap::FusionMap(const MapConfig& cfg)
    : cfg_(cfg), inv_res_(1.0 / cfg.res), n_(2 * static_cast<int>(std::lround(cfg.half_size / cfg.res))),
      nz_(static_cast<int>(std::lround((cfg.top - cfg.h_min) / cfg.res_z))),
      nz_block_(std::min(nz_, static_cast<int>(std::lround((cfg.h_max - cfg.h_min) / cfg.res_z)))) {
  const size_t voxels = static_cast<size_t>(n_) * n_ * nz_, layers = static_cast<size_t>(n_) * n_ * kLayers;
  odds_.resize(voxels);
  for (auto& v : last_hit_) v.resize(voxels);
  scan_hit_.resize(voxels);
  scan_free_.resize(voxels);
  ray_done_.resize(voxels);
  hit_count_.resize(voxels);
  novel_.resize(voxels);
  edge_.resize(voxels);
  scan_edge_.resize(voxels);
  floor_edge_ = static_cast<uint8_t>(std::min<double>(kOpen, kEdge * cfg.floor_margin / cfg.res_z));
  here_.resize(voxels);
  came_.resize(voxels);
  left_.resize(static_cast<size_t>(n_) * n_);
  left_time_.resize(static_cast<size_t>(n_) * n_);
  left_came_.resize(static_cast<size_t>(n_) * n_);
  left_hit_.resize(static_cast<size_t>(n_) * n_);
  for (auto* v : {&free_since_, &last_free_, &occ_since_, &last_occ_}) v->resize(layers);
  passed_.resize(static_cast<size_t>(n_) * n_);
  layer_hit_.resize(layers);
  layer_free_.resize(layers);
  blocked_.resize(static_cast<size_t>(n_) * n_);
  dist_.resize(static_cast<size_t>(n_) * n_);
  ox_ = oy_ = -n_ / 2;
  clear();
}

void FusionMap::clear() {
  for (int c = 0; c < n_ * n_; ++c) reset_column(c);
  std::fill(scan_hit_.begin(), scan_hit_.end(), 0u);
  std::fill(scan_free_.begin(), scan_free_.end(), 0u);
  std::fill(ray_done_.begin(), ray_done_.end(), 0u);
  std::fill(layer_hit_.begin(), layer_hit_.end(), 0u);
  std::fill(layer_free_.begin(), layer_free_.end(), 0u);
  std::fill(novel_.begin(), novel_.end(), uint8_t{0});
  novel_list_.clear();
  std::fill(blocked_.begin(), blocked_.end(), uint8_t{0});
  std::fill(dist_.begin(), dist_.end(), static_cast<float>(cfg_.half_size));
  scan_ = 0;
  t0_ = -1.0;
  last_forget_ = 0.0;
}

void FusionMap::reset_column(int col) {
  const size_t v = static_cast<size_t>(col) * nz_, l = static_cast<size_t>(col) * kLayers;
  std::fill_n(odds_.begin() + v, nz_, 0.0f);
  std::fill_n(novel_.begin() + v, nz_, uint8_t{0});
  std::fill_n(here_.begin() + v, nz_, uint8_t{0});
  std::fill_n(edge_.begin() + v, nz_, kOpen);
  clear_edge(static_cast<int>(v));
  for (auto& h : last_hit_) std::fill_n(h.begin() + v, nz_, -kNever);
  passed_[col] = -kNever;
  left_[col] = 0;
  left_time_[col] = -kNever;
  std::fill_n(free_since_.begin() + l, kLayers, kNever);
  std::fill_n(last_free_.begin() + l, kLayers, -kNever);
  std::fill_n(occ_since_.begin() + l, kLayers, kNever);
  std::fill_n(last_occ_.begin() + l, kLayers, -kNever);
}

void FusionMap::recenter(double x, double y) {
  const int nx = cell(x) - n_ / 2, ny = cell(y) - n_ / 2;
  if (nx == ox_ && ny == oy_) return;
  // The memory is used as a ring: only the columns that enter the map are cleared.
  if (std::abs(nx - ox_) >= n_ || std::abs(ny - oy_) >= n_) {
    for (int c = 0; c < n_ * n_; ++c) reset_column(c);
  } else {
    for (int cx = nx; cx < nx + n_; ++cx) {
      const bool new_x = cx < ox_ || cx >= ox_ + n_;
      for (int cy = ny; cy < ny + n_; ++cy)
        if (new_x || cy < oy_ || cy >= oy_ + n_) reset_column(column(cx, cy));
    }
  }
  ox_ = nx;
  oy_ = ny;
}

int FusionMap::voxel_index(const Vec3f& p) const {
  const int cx = cell(p.x()), cy = cell(p.y());
  const int iz = static_cast<int>(std::floor((p.z() - cfg_.h_min) / cfg_.res_z));
  if (!inside(cx, cy) || iz < 0 || iz >= nz_) return -1;
  return column(cx, cy) * nz_ + iz;
}

bool FusionMap::layer_free(int col, int l, float t) const {
  // Under an open sky the upper layers are never seen free, because no ray returns from there. Most things stand on the
  // floor: a layer that was not seen is taken as free if the next one below that was seen is free.
  for (int c = col * kLayers + l; l >= 0; --l, --c) {
    const bool seen_free = last_free_[c] >= t - 10.0f, seen_hit = last_occ_[c] >= t - 10.0f;
    if (seen_free || seen_hit) return seen_free && free_since_[c] <= t - cfg_.free_time;
  }
  return false;
}

bool FusionMap::free_below(int col, int l) const {
  const int c = col * kLayers, top = layer(nz_block_ - 1);
  for (int k = 0; k <= top; ++k)
    if (last_free_[c + k] > occ_since_[c + l]) return true;
  return false;
}

bool FusionMap::known_free(int cx, int cy, int l, float t) const {
  // The neighbours must be known free, too. Otherwise noise at the edge of a static obstacle would look like motion.
  for (int dx = -1; dx <= 1; ++dx)
    for (int dy = -1; dy <= 1; ++dy) {
      if (!inside(cx + dx, cy + dy)) return false;
      const int c = column(cx + dx, cy + dy);
      for (int k = std::max(0, l - 1); k <= std::min(kLayers - 1, l + 1); ++k)
        if (!layer_free(c, k, t)) return false;
    }
  return true;
}

void FusionMap::label(const Scan& scan, std::vector<uint8_t>* labels) const {
  labels->assign(scan.rays.size(), kNone);
  if (t0_ < 0.0) return;
  const float t = static_cast<float>(scan.t - t0_);
  int last_key = -1;
  uint8_t last_label = kNone;
  for (size_t i = 0; i < scan.rays.size(); ++i) {
    const Scan::Ray& r = scan.rays[i];
    if (!r.hit) continue;
    const int v = voxel_index(r.p);
    if (v < 0) continue;
    const int l = layer(v % nz_), key = (v / nz_) * kLayers + l;
    if (key != last_key) {
      last_key = key;
      last_label = known_free(cell(r.p.x()), cell(r.p.y()), l, t) ? kNovel : kStatic;
    }
    (*labels)[i] = last_label == kStatic && (!here_[v] || came_[v] > t - cfg_.new_time) ? static_cast<uint8_t>(kNew) : last_label;
  }
}

// Clips the segment a-b to the box. Returns false if nothing is left.
static bool clip(Vec3f* a, Vec3f* b, const Vec3f& lo, const Vec3f& hi) {
  const Vec3f d = *b - *a;
  float t0 = 0.0f, t1 = 1.0f;
  for (int i = 0; i < 3; ++i) {
    if (std::abs(d[i]) < 1e-9f) {
      if ((*a)[i] < lo[i] || (*a)[i] > hi[i]) return false;
      continue;
    }
    float u = (lo[i] - (*a)[i]) / d[i], v = (hi[i] - (*a)[i]) / d[i];
    if (u > v) std::swap(u, v);
    t0 = std::max(t0, u);
    t1 = std::min(t1, v);
    if (t0 >= t1) return false;
  }
  *b = *a + t1 * d;
  *a = *a + t0 * d;
  return true;
}

// Marks the voxels from a to b, without the one that contains b and without those that the ray passes above the edge.
void FusionMap::trace(const Vec3f& a, const Vec3f& b) {
  const float s[3] = {static_cast<float>(inv_res_), static_cast<float>(inv_res_), static_cast<float>(1.0 / cfg_.res_z)};
  const float o[3] = {0.0f, 0.0f, static_cast<float>(cfg_.h_min)};
  int c[3], step[3], end[3];
  float next[3], delta[3];
  for (int i = 0; i < 3; ++i) {
    const float p = (a[i] - o[i]) * s[i], q = (b[i] - o[i]) * s[i], d = q - p;
    c[i] = static_cast<int>(std::floor(p));
    end[i] = static_cast<int>(std::floor(q));
    step[i] = d > 0.0f ? 1 : -1;
    delta[i] = std::abs(d) > 1e-6f ? 1.0f / std::abs(d) : kNever;
    next[i] = std::abs(d) > 1e-6f ? (d > 0.0f ? c[i] + 1 - p : p - c[i]) * delta[i] : kNever;
  }
  c[2] = std::min(std::max(c[2], 0), nz_ - 1);
  end[2] = std::min(std::max(end[2], 0), nz_ - 1);
  int left = std::abs(end[0] - c[0]) + std::abs(end[1] - c[1]) + std::abs(end[2] - c[2]);
  int wx = wrapped(c[0]), wy = wrapped(c[1]);
  const float z = (a.z() - o[2]) * s[2], dz = (b.z() - a.z()) * s[2], margin = static_cast<float>(cfg_.edge_margin / cfg_.res_z);
  float in = 0.0f;  // where the ray enters the voxel, as a part of its length
  for (; left > 0; --left) {
    const int i = next[0] < next[1] ? (next[0] < next[2] ? 0 : 2) : (next[1] < next[2] ? 1 : 2);
    if (inside(c[0], c[1]) && c[2] >= 0 && c[2] < nz_) {
      const int v = (wx * n_ + wy) * nz_ + c[2];
      const float low = z + (dz < 0.0f ? next[i] : in) * dz - c[2];  // the lowest point of the ray in the voxel
      // With free space below, the voxel is not the upper edge of something that stands on the floor.
      if (scan_free_[v] != scan_ && (kEdge * (low - margin) <= edge_[v] || (c[2] > 0 && odds_[v - 1] < 0.0f))) {
        scan_free_[v] = scan_;
        frees_.push_back(v);
      }
    }
    in = next[i];
    c[i] += step[i];
    next[i] += delta[i];
    if (i == 0) {
      wx += step[0];
      if (wx == n_) wx = 0;
      if (wx < 0) wx = n_ - 1;
    } else if (i == 1) {
      wy += step[1];
      if (wy == n_) wy = 0;
      if (wy < 0) wy = n_ - 1;
    }
  }
}

void FusionMap::insert(const Scan& scan, const std::vector<uint8_t>& labels) {
  if (t0_ < 0.0) t0_ = scan.t;
  const float t = static_cast<float>(scan.t - t0_);
  const int s = scan.sensor;
  ++scan_;
  hits_.clear();
  frees_.clear();
  layers_.clear();

  // 1. End points.
  for (size_t i = 0; i < scan.rays.size(); ++i) {
    const Scan::Ray& r = scan.rays[i];
    if (!r.hit) continue;
    const int v = voxel_index(r.p);
    if (v < 0) continue;
    const float h = static_cast<float>((r.p.z() - cfg_.h_min) / cfg_.res_z);
    const uint8_t edge = static_cast<uint8_t>(kEdge * (h - std::floor(h)));
    if (scan_hit_[v] == scan_) {
      scan_edge_[v] = std::max(scan_edge_[v], edge);
    } else {
      scan_hit_[v] = scan_;
      scan_edge_[v] = edge;
      hit_count_[v] = 0;
      hits_.push_back(v);
      const bool novel = labels[i] == kNovel && r.p.z() >= cfg_.novel_height;
      if (novel && !novel_[v] && odds_[v] <= 0.0f) {
        novel_[v] = 1;
        novel_list_.push_back(v);
      } else if (!novel) {
        novel_[v] = 0;
      }
    }
    if (labels[i] != kMoving && hit_count_[v] < 255) ++hit_count_[v];
    const int c = (v / nz_) * kLayers + layer(v % nz_);
    if (layer_hit_[c] != scan_) {
      layer_hit_[c] = scan_;
      layers_.push_back(c);
    }
  }
  // 2. Free space, one ray for each voxel in which rays end.
  const Vec3f lo(ox_ * cfg_.res + 1e-4, oy_ * cfg_.res + 1e-4, cfg_.h_min + 1e-4);
  const Vec3f hi((ox_ + n_) * cfg_.res - 1e-4, (oy_ + n_) * cfg_.res - 1e-4, cfg_.h_min + nz_ * cfg_.res_z - 1e-4);
  for (const Scan::Ray& r : scan.rays) {
    Vec3f a = scan.origins[r.origin], b = r.p;
    if (!clip(&a, &b, lo, hi)) continue;
    const int v = voxel_index(b);
    if (v < 0 || ray_done_[v] == scan_) continue;
    ray_done_[v] = scan_;
    trace(a, b);
    if (r.p.z() < cfg_.h_min && !here_[v] && scan_free_[v] != scan_) {  // goes on to the floor
      scan_free_[v] = scan_;
      frees_.push_back(v);
    }
  }
  if (s == kLidar && !scan.rays.empty()) {
    const Vec3f& o = scan.origins[scan.rays.back().origin];
    lidar_height_ = o.z();
    lidar_xy_ = o.head<2>();
    lidar_up_ = scan.up;
  }
  const int level = static_cast<int>((lidar_height_ - cfg_.h_min) / cfg_.res_z);  // the voxel at the lidar's height
  // 3. Evidence.
  for (const int v : hits_) {
    if (hit_count_[v] < cfg_.min_points[s]) continue;
    odds_[v] = std::min(cfg_.hi, odds_[v] + cfg_.hit);
    last_hit_[s][v] = t;
    set_edge(v);
    if (!here_[v]) {
      here_[v] = 1;
      came_[v] = t;
    }
  }
  for (const int v : frees_) {
    if (scan_hit_[v] == scan_ || t - last_hit_[1 - s][v] < cfg_.hold) continue;
    odds_[v] = std::max(cfg_.lo, odds_[v] + cfg_.miss);
    if (s == kLidar && v % nz_ <= level) passed_[v / nz_] = t;
    if (here_[v] && odds_[v] <= 0.0f) leave(v, t);
    const int c = (v / nz_) * kLayers + layer(v % nz_);
    if (layer_hit_[c] == scan_ || layer_free_[c] == scan_) continue;
    layer_free_[c] = scan_;
    if (t - last_occ_[c] < 1.0f) continue;
    // Seen free for the first time, or again after something stood here. If the layers below are known to be free, this
    // one is, too: the rays that end on a person are often the first ones that pass in front of the chest.
    if (free_since_[c] == kNever || t - last_free_[c] > 10.0f)
      free_since_[c] = layer_free(c / kLayers, c % kLayers - 1, t) ? t - static_cast<float>(cfg_.free_time) : t;
    last_free_[c] = t;
  }
  for (const int c : layers_) {
    if (t - last_occ_[c] > 0.6f) {
      occ_since_[c] = t;
      // Something has come here. Remember now whether the place was free, also if only the layers below showed it.
      if (last_free_[c] < t - 10.0f && layer_free(c / kLayers, c % kLayers, t)) {
        free_since_[c] = t - static_cast<float>(cfg_.free_time);
        last_free_[c] = t;
      }
    }
    last_occ_[c] = t;
    if (t - occ_since_[c] > cfg_.settle_time) free_since_[c] = kNever;
  }
}

float FusionMap::seen_to(const Eigen::Vector2f& p) const {
  // A direction with elevation e towards p is at the end of the view if its angle to the equator of the (tilted) lidar is
  // view_up: s cos(e) + z sin(e) = sin(view_up), with s = the tilt of the axis towards p.
  const Eigen::Vector2f d = p - lidar_xy_;
  const float r = d.norm();
  if (r < 1e-3f) return lidar_height_;
  const float s = d.dot(lidar_up_.head<2>()) / r, z = lidar_up_.z();
  const float up = static_cast<float>(std::sin(cfg_.view_up * M_PI / 180.0)) / std::hypot(s, z);
  const float e = std::asin(std::min(1.0f, up)) - std::atan2(s, z);
  return lidar_height_ + std::max(0.0f, r - 0.7f * static_cast<float>(cfg_.res)) * std::tan(std::min(1.3f, std::max(0.0f, e)));
}

void FusionMap::set_edge(int v) {
  // Follows the highest points of the scans, quickly up and slowly down: from far away, they are less accurate.
  const int e = edge_[v], n = scan_edge_[v], k = v % nz_;
  edge_[v] = static_cast<uint8_t>(!here_[v] ? n : n > e ? (e + n + 1) / 2 : e - (e - n) / 8);
  // A thing that goes on in the voxel above has no edge here.
  if (k + 1 < nz_ && here_[v + 1]) edge_[v] = kOpen;
  if (k > 0 && here_[v - 1]) edge_[v - 1] = kOpen;
}

void FusionMap::leave(int v, float t) {
  const int col = v / nz_, k = v % nz_;
  here_[v] = 0;
  clear_edge(v);
  if (cfg_.h_min + k * cfg_.res_z < cfg_.left_height - 1e-6 || k > 31) return;
  const float hit = std::max(last_hit_[0][v], last_hit_[1][v]);
  if (left_time_[col] < t - kLeft) {
    left_[col] = 0;
    left_came_[col] = came_[v];
    left_hit_[col] = hit;
  }
  left_[col] |= 1u << k;
  left_time_[col] = t;
  left_came_[col] = std::min(left_came_[col], came_[v]);
  left_hit_[col] = std::max(left_hit_[col], hit);
}

void FusionMap::clear_moving(double time, double x, double y, double r) {
  const float t = static_cast<float>(time - t0_);
  const int m = static_cast<int>(std::ceil(r * inv_res_)), cx = cell(x), cy = cell(y);
  for (int dx = -m; dx <= m; ++dx)
    for (int dy = -m; dy <= m; ++dy) {
      if (dx * dx + dy * dy > m * m || !inside(cx + dx, cy + dy)) continue;
      const int col = column(cx + dx, cy + dy);
      for (int iz = 0; iz < nz_; ++iz)
        if (free_since_[col * kLayers + layer(iz)] < t - cfg_.free_time) odds_[col * nz_ + iz] = std::min(odds_[col * nz_ + iz], 0.0f);
    }
}

// Exact squared distance transform of one line (Felzenszwalb and Huttenlocher 2012).
static void transform_line(const float* f, int n, float* d, int* v, float* z) {
  int k = 0;
  v[0] = 0;
  z[0] = -1e30f;
  z[1] = 1e30f;
  for (int q = 1; q < n; ++q) {
    float s;
    do {
      const int p = v[k];
      s = ((f[q] + q * q) - (f[p] + p * p)) / (2 * q - 2 * p);
    } while (s <= z[k] && --k >= 0);
    ++k;
    v[k] = q;
    z[k] = s;
    z[k + 1] = 1e30f;
  }
  k = 0;
  for (int q = 0; q < n; ++q) {
    while (z[k + 1] < q) ++k;
    d[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
  }
}

void FusionMap::update(double time) {
  const float t = static_cast<float>(time - t0_);
  if (time - last_forget_ > 1.0) {
    last_forget_ = time;
    const float limit = t - static_cast<float>(cfg_.forget);
    for (size_t v = 0; v < odds_.size(); ++v)
      if (odds_[v] > 0.0f && std::max(last_hit_[0][v], last_hit_[1][v]) < limit) odds_[v] = 0.0f;
  }
  size_t kept = 0;
  for (const int v : novel_list_) {
    if (!novel_[v]) continue;
    if (std::max(last_hit_[0][v], last_hit_[1][v]) < t - cfg_.forget_novel) {
      odds_[v] = std::min(odds_[v], 0.0f);
      novel_[v] = 0;
    } else {
      novel_list_[kept++] = v;
    }
  }
  novel_list_.resize(kept);
  const int below = std::min(nz_, std::max(0, static_cast<int>(std::ceil((lidar_height_ - cfg_.h_min) / cfg_.res_z))));
  const float gone = static_cast<float>(cfg_.gone_time);
  constexpr float kFar = 1e6f;
  std::vector<float> f(static_cast<size_t>(n_) * n_), g(static_cast<size_t>(n_) * n_);  // to blocked, to free cells
  std::vector<uint8_t> some(n_);  // columns j with a blocked cell
  for (int i = 0; i < n_; ++i)
    for (int j = 0; j < n_; ++j) {
      const int col = column(ox_ + i, oy_ + j);
      float* o = &odds_[static_cast<size_t>(col) * nz_];
      if (passed_[col] > t - 0.3f && std::any_of(o + below, o + nz_, [this](float v) { return v >= cfg_.occ; })) {
        const Eigen::Vector2f p(static_cast<float>((ox_ + i + 0.5) * cfg_.res), static_cast<float>((oy_ + j + 0.5) * cfg_.res));
        const float end = seen_to(p);
        for (int k = below; k < nz_ && cfg_.h_min + (k + 1) * cfg_.res_z < end; ++k)
          if (std::max(last_hit_[0][col * nz_ + k], last_hit_[1][col * nz_ + k]) < t - gone) {
            o[k] = std::min(o[k], 0.0f);
            if (here_[col * nz_ + k]) leave(col * nz_ + k, t);
          }
      }
      if (left_[col] != 0 && left_time_[col] >= t - kLeft && static_cast<int>(std::bitset<32>(left_[col]).count()) >= cfg_.left_voxels)
        for (int k = 0; k < nz_; ++k) {
          const int v = col * nz_ + k;
          const float hit = std::max(last_hit_[0][v], last_hit_[1][v]);
          if (here_[v] && came_[v] >= left_came_[col] - 1.0f && hit < t - 1.0f && hit < left_hit_[col] + 0.2f) {
            o[k] = std::min(o[k], 0.0f);
            here_[v] = 0;
            clear_edge(v);
          }
        }
      bool b = std::any_of(o, o + nz_block_, [this](float v) { return v >= cfg_.occ; });
      for (int k = nz_block_; k < nz_ && !b; ++k) b = o[k] >= cfg_.occ && !free_below(col, layer(k));
      blocked_[i * n_ + j] = b;
      f[i * n_ + j] = b ? 0.0f : kFar;
      g[i * n_ + j] = b ? kFar : 0.0f;
      some[j] |= b;
    }
  std::vector<float> line(n_), out(n_), z(n_ + 1);
  std::vector<int> v(n_);
  for (int j = 0; j < n_; ++j)
    for (std::vector<float>* h : {&f, &g}) {
      if (h == &g && !some[j]) continue;
      for (int i = 0; i < n_; ++i) line[i] = (*h)[i * n_ + j];
      transform_line(line.data(), n_, out.data(), v.data(), z.data());
      for (int i = 0; i < n_; ++i) (*h)[i * n_ + j] = out[i];
    }
  const float res = static_cast<float>(cfg_.res), far = static_cast<float>(cfg_.half_size);
  for (int i = 0; i < n_; ++i) {
    transform_line(&f[i * n_], n_, out.data(), v.data(), z.data());
    for (int j = 0; j < n_; ++j)
      dist_[i * n_ + j] = out[j] >= kFar ? far : std::max(0.0f, res * (std::sqrt(out[j]) - 0.5f));
    if (std::none_of(&blocked_[i * n_], &blocked_[i * n_] + n_, [](uint8_t b) { return b; })) continue;
    transform_line(&g[i * n_], n_, out.data(), v.data(), z.data());
    for (int j = 0; j < n_; ++j)
      if (blocked_[i * n_ + j]) dist_[i * n_ + j] = -std::min(far, res * (std::sqrt(out[j]) - 0.5f));
  }
}

bool FusionMap::blocked(double x, double y) const {
  const int cx = cell(x) - ox_, cy = cell(y) - oy_;
  return cx >= 0 && cy >= 0 && cx < n_ && cy < n_ && blocked_[cx * n_ + cy];
}

double FusionMap::raycast(double x, double y, double angle, double max_range, double inflation) const {
  const double c = std::cos(angle), s = std::sin(angle);
  double r = 0.0;
  while (r < max_range) {
    const double d = distance(x + r * c, y + r * s) - inflation;
    if (d <= 0.0) return r;
    r += std::max(d, 0.25 * cfg_.res);
  }
  return max_range;
}

float FusionMap::voxel(double x, double y, double h) const {
  const int v = voxel_index(Vec3f(x, y, h));
  return v < 0 ? 0.0f : odds_[v];
}

std::vector<double> FusionMap::layer_ages(double x, double y, double h, double t) const {
  const int v = voxel_index(Vec3f(x, y, h));
  if (v < 0) return {};
  const int c = (v / nz_) * kLayers + layer(v % nz_);
  const double now = t - t0_;
  return {now - last_free_[c], now - last_occ_[c], now - free_since_[c]};
}

}  // namespace navrl_go2
