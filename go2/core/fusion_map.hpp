// One obstacle map for a lidar and a depth camera.
//
// The map is a grid of voxels that moves with the robot. Its height axis is the height above the floor. What stands
// between h_min and h_max blocks the robot. The map reaches higher, up to `top`, because the lidar sees only the upper
// body of a person behind the robot. A thing above h_max blocks the robot, too, unless a sensor has seen that the space
// below it is free, as it is below a table. Each measurement adds evidence for "occupied" at its end point and for "free"
// along its ray. Four rules let the two sensors share one map:
//   1. A ray starts at the sensor that measured it, at the pose of that moment.
//   2. A pixel without depth, or a lidar direction without return, is no information. It is not free space.
//   3. A voxel that one sensor has just hit is not cleared by the other one (hold). Each sensor sees things that the
//      other cannot see: the camera low obstacles in front, the lidar the sides and the back.
//   4. Voxels that no sensor looks at keep their state for a while (forget): the robot remembers a low obstacle that
//      has left the view of the camera.
//
// A low box fills only the lower part of its uppermost voxels. When the robot turns away, the lowest rays of the lidar
// pass just above the box, through these voxels. They say nothing about the box. So the map remembers for each voxel how
// high something was hit in it, and only rays that pass lower than that count as "free". In the same way, the lowest
// voxels count as free only when a ray has passed close to h_min, because a box may be just high enough to block the robot.
//
// What appears in space that was seen free before has moved there. `label` marks such points for the tracker. They
// block the robot like all others, but the map forgets them soon after they are gone (forget_novel), so that a person
// leaves no trail where no ray clears it.
//
// Somebody who stands still beside the robot for a while becomes part of the static map. Close to the robot, both sensors
// see only the middle of a person, and no ray clears the feet and the head when the person walks on. They go together
// with the middle: once left_voxels of a column that were occupied are seen free, the map drops the others that came at
// the same time or later, unless something has hit them after the last hit on the middle: then something else is there.
// Voxels lower than left_height do not count. Otherwise, the map would lose low boxes: when the robot comes close, it
// sees only their upper edge, and then nothing.
#pragma once

#include <cstdint>
#include <vector>

#include "geometry.hpp"

namespace navrl_go2 {

enum Sensor { kLidar = 0, kCamera = 1 };

struct MapConfig {
  double res = 0.1;        // horizontal voxel size [m]
  double res_z = 0.1;      // vertical voxel size [m]
  double half_size = 8.0;  // the map reaches this far from the robot in x and y [m]
  double h_min = 0.10;     // lower things can be stepped on or over [m above the floor]
  double h_max = 0.60;     // the robot walks under higher things [m above the floor]
  double top = 1.70;       // upper end of the map, for moving obstacles [m above the floor]
  // log-odds as in NavRL's map: p_hit 0.70, p_miss 0.35, p_min 0.12, p_max 0.97, p_occ 0.80
  float hit = 0.85f, miss = -0.62f, lo = -2.0f, hi = 3.5f, occ = 1.39f;
  // A ray shows that a voxel is free if it passes at most so far above the highest hit in it, and in the lowest voxels at
  // most so far above h_min [m]. The size of a voxel switches these rules off.
  double edge_margin = 0.0, floor_margin = 0.03;
  double hold = 0.5;          // rule 3 [s]
  double forget = 60.0;       // rule 4 [s]
  double forget_novel = 0.8;  // the same for things that have just appeared [s]
  double novel_height = 0.35; // the part of an obstacle below this height is always remembered for the long time [m]
  int min_points[2] = {1, 2}; // points in a voxel for a hit: lidar, camera
  // Under an open sky no ray returns through the space where a person stood, so no ray clears it. The lidar sees all
  // heights from its own up to the end of its view: if its rays pass at or below its height and nothing has been hit
  // above for gone_time [s], nothing is there. view_up: upper end of the view above the lidar's equator [deg], a little
  // less than the 52 degrees of the Mid-360.
  double gone_time = 1.5, view_up = 49.0;
  int left_voxels = 3;        // so many voxels of a column must become free to show that what stood there has left
  double left_height = 0.3;   // [m]
  double free_time = 0.5;     // seen free for this long: known free [s]
  double settle_time = 2.5;   // what stays in one place for this long is static [s]
  double new_time = 1.2;      // kNew: this long after the first hit. A person needs so long to walk out of a voxel [s]
};

// One frame of one sensor. Coordinates: x, y in the odometry frame, z = height above the floor.
struct Scan {
  struct Ray {
    Vec3f p;              // end point
    uint16_t origin = 0;  // index into origins
    bool hit = true;      // false: the ray only shows free space up to p
  };
  Sensor sensor = kLidar;
  double t = 0.0;     // of its last measurement
  double span = 0.0;  // since its first one [s]
  Vec3f up = Vec3f::UnitZ();  // axis of the lidar, normal to its equator
  std::vector<Vec3f> origins;
  std::vector<Ray> rays;
};

enum Label : uint8_t {
  kNone = 0,    // not a hit, or outside the map
  kStatic = 1,  // on something that was already there, or in space not seen before
  kNovel = 2,   // in space that was known to be free
  kMoving = 3,  // set by the tracker: part of a moving obstacle, kept out of the static map
  kNew = 4,     // in space not seen before, where nothing was until lately. The tracker decides: it belongs to a moving
                // obstacle that is there, or it is static
};

class FusionMap {
 public:
  explicit FusionMap(const MapConfig& cfg = MapConfig());
  void clear();
  void recenter(double x, double y);
  void label(const Scan& scan, std::vector<uint8_t>* labels) const;
  void insert(const Scan& scan, const std::vector<uint8_t>& labels);
  // Removes what a moving obstacle left in the static map before it was recognised.
  void clear_moving(double t, double x, double y, double r);
  // Blocked cells and their distance field. Call after the inserts of a cycle.
  void update(double t);

  bool blocked(double x, double y) const;
  // Distance from (x, y) to the edge of the nearest blocked cell [m]. Inside an obstacle it is negative: the way out.
  // Outside the map: the map's half size.
  float distance(double x, double y) const {
    const int cx = cell(x) - ox_, cy = cell(y) - oy_;
    if (cx < 0 || cy < 0 || cx >= n_ || cy >= n_) return static_cast<float>(cfg_.half_size);
    return dist_[cx * n_ + cy];
  }
  // The same, interpolated between the cells: changes smoothly while the robot moves.
  float distance_smooth(double x, double y) const {
    const double u = x * inv_res_ - 0.5 - ox_, v = y * inv_res_ - 0.5 - oy_;
    const int i = static_cast<int>(std::floor(u)), j = static_cast<int>(std::floor(v));
    if (i < 0 || j < 0 || i + 1 >= n_ || j + 1 >= n_) return static_cast<float>(cfg_.half_size);
    const float a = static_cast<float>(u - i), b = static_cast<float>(v - j);
    const float* d = &dist_[static_cast<size_t>(i) * n_ + j];
    return (1 - a) * ((1 - b) * d[0] + b * d[1]) + a * ((1 - b) * d[n_] + b * d[n_ + 1]);
  }
  // Range of a horizontal ray to where the distance to obstacles falls below `inflation`.
  double raycast(double x, double y, double angle, double max_range, double inflation) const;

  int size() const { return n_; }
  Vec2 corner() const { return Vec2(ox_ * cfg_.res, oy_ * cfg_.res); }
  const std::vector<uint8_t>& blocked_grid() const { return blocked_; }  // [ix * size + iy] from corner()
  const std::vector<float>& distance_grid() const { return dist_; }
  float voxel(double x, double y, double h) const;  // log-odds, 0 = unknown or outside
  // Whether a sensor has looked there closely enough to see an obstacle that is just high enough to block the robot.
  bool seen(double x, double y) const { return voxel(x, y, cfg_.h_min + 0.5 * cfg_.res_z) != 0.0f; }
  // For tests: seconds at time t since the layer at height h was last seen free, was last hit, and became free.
  std::vector<double> layer_ages(double x, double y, double h, double t) const;
  const MapConfig& config() const { return cfg_; }

 private:
  static constexpr int kLayers = 8;       // height layers of the known-free test
  static constexpr float kNever = 1e30f;  // "since never"
  static constexpr float kEdge = 250.0f;  // edges are stored in 1/250 of a voxel's height
  static constexpr uint8_t kOpen = 255;   // no edge in this voxel: nothing was hit in it, or also in the one above

  int cell(double v) const { return static_cast<int>(std::floor(v * inv_res_)); }
  int wrapped(int c) const { const int m = c % n_; return m < 0 ? m + n_ : m; }
  int column(int cx, int cy) const { return wrapped(cx) * n_ + wrapped(cy); }
  bool inside(int cx, int cy) const { return cx >= ox_ && cy >= oy_ && cx < ox_ + n_ && cy < oy_ + n_; }
  int voxel_index(const Vec3f& p) const;
  int layer(int iz) const { return iz * kLayers / nz_; }
  void reset_column(int col);
  bool layer_free(int col, int l, float t) const;
  bool free_below(int col, int l) const;
  void set_edge(int v);        // after a hit in voxel v
  void clear_edge(int v) { edge_[v] = v % nz_ == 0 ? floor_edge_ : kOpen; }
  void leave(int v, float t);  // voxel v was occupied and has become free
  float seen_to(const Eigen::Vector2f& p) const;  // the greatest height that the lidar sees at p
  bool known_free(int cx, int cy, int l, float t) const;
  void trace(const Vec3f& a, const Vec3f& b);

  MapConfig cfg_;
  double inv_res_;
  int n_, nz_;
  int nz_block_;         // the lowest voxels of a column, up to h_max
  int ox_ = 0, oy_ = 0;  // first cell of the map
  double t0_ = -1.0;     // times are stored as float seconds since the first scan
  double last_forget_ = 0.0;

  std::vector<float> odds_;                           // voxels
  std::vector<float> last_hit_[2];                    // voxels, per sensor
  std::vector<uint32_t> scan_hit_, scan_free_, ray_done_;
  std::vector<uint8_t> hit_count_, novel_;
  std::vector<uint8_t> edge_, scan_edge_;             // voxels: how high something was hit in it, before and in this scan
  uint8_t floor_edge_ = kOpen;                        // edge_ of the lowest voxels in which nothing was hit
  std::vector<uint8_t> here_;                         // voxels: hit, and not seen free since
  std::vector<float> came_;                           // voxels: the first of these hits
  std::vector<uint32_t> left_;                        // columns: the voxels that have become free lately, one bit each
  // Columns: when the last of these voxels became free, their earliest came_, and the last hit on any of them.
  std::vector<float> left_time_, left_came_, left_hit_;
  std::vector<float> free_since_, last_free_, occ_since_, last_occ_;  // columns x kLayers
  std::vector<float> passed_;                         // columns: a lidar ray has passed at or below the lidar's height
  float lidar_height_ = 0.45f;
  Eigen::Vector2f lidar_xy_ = Eigen::Vector2f::Zero();
  Vec3f lidar_up_ = Vec3f::UnitZ();
  std::vector<uint32_t> layer_hit_, layer_free_;
  uint32_t scan_ = 0;
  std::vector<int> hits_, frees_, layers_, novel_list_;

  std::vector<uint8_t> blocked_;
  std::vector<float> dist_;
};

}  // namespace navrl_go2
