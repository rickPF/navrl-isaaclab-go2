// Seven small scenes for a map that takes a lidar and a depth camera. Each scene goes through NavRL's own map_manager
// (class mapManager::occMap, called through its ROS callbacks) and through the fusion map of this repository.
//
//   check --ros-args --params-file params.yaml
#include <cv_bridge/cv_bridge.h>
#include <map_manager/occupancyMap.h>

#include <cstdio>
#include <functional>
#include <limits>
#include <random>

#include "navigator.hpp"

using Eigen::Matrix3d;
using Eigen::Vector3d;

namespace {
struct Box {
  Vector3d lo, hi;
};
using Scene = std::vector<Box>;

// Mounting as in params.yaml. The body stands 0.32 m above the floor, which is the plane z = 0.
const Vector3d kBody(0.0, 0.0, 0.32), kLidarPos(0.161, 0.0, 0.123), kCameraPos(0.345, 0.0, 0.03);
const Matrix3d kLidarRot = Eigen::AngleAxisd(13.0 * M_PI / 180.0, Vector3d::UnitY()).toRotationMatrix();
const Matrix3d kCameraRot =
    Eigen::AngleAxisd(10.0 * M_PI / 180.0, Vector3d::UnitY()).toRotationMatrix() *
    (Matrix3d() << 0, 0, 1, -1, 0, 0, 0, -1, 0).finished();
constexpr int kW = 212, kH = 120;
const double kF = 0.5 * kW / std::tan(43.5 * M_PI / 180.0), kCx = 0.5 * (kW - 1), kCy = 0.5 * (kH - 1);

// Range error of both sensors: 1 cm.
double noise() {
  static std::mt19937 rng(1);
  static std::normal_distribution<double> n(0.0, 0.01);
  return n(rng);
}

double cast(const Scene& s, const Vector3d& o, const Vector3d& d) {
  double best = d.z() < -1e-9 ? -o.z() / d.z() : 1e9;
  for (const Box& b : s) {
    double t0 = 0.0, t1 = 1e9;
    for (int i = 0; i < 3; ++i) {
      const double inv = 1.0 / (std::abs(d[i]) < 1e-12 ? 1e-12 : d[i]);
      double a = (b.lo[i] - o[i]) * inv, c = (b.hi[i] - o[i]) * inv;
      if (a > c) std::swap(a, c);
      t0 = std::max(t0, a);
      t1 = std::min(t1, c);
    }
    if (t0 < t1) best = std::min(best, t0);
  }
  return best;
}

std::vector<float> lidar(const Scene& s, double x = 0.0) {
  std::vector<float> out;
  static int phase = 0;
  phase = (phase + 1) % 5;
  for (double el = -7.0 + 0.2 * phase; el < 52.0; el += 1.0)
    for (double az = -180.0 + 0.2 * phase; az < 180.0; az += 1.0) {
      const double e = el * M_PI / 180.0, a = az * M_PI / 180.0;
      const Vector3d d(std::cos(e) * std::cos(a), std::cos(e) * std::sin(a), std::sin(e));
      const double r = cast(s, kBody + kLidarPos + Vector3d(x, 0, 0), kLidarRot * d) + noise();
      if (r > 40.0) continue;
      for (int i = 0; i < 3; ++i) out.push_back(static_cast<float>(r * d[i]));
    }
  return out;
}

std::vector<float> depth(const Scene& s, double x = 0.0) {
  std::vector<float> out(kW * kH);
  for (int v = 0; v < kH; ++v)
    for (int u = 0; u < kW; ++u) {
      const Vector3d d = kCameraRot * Vector3d((u - kCx) / kF, (v - kCy) / kF, 1.0);
      const double z = cast(s, kBody + kCameraPos + Vector3d(x, 0, 0), d) + noise();
      out[v * kW + u] = z > 10.0 || z < 0.28 ? 0.0f : static_cast<float>(z);
    }
  return out;
}

class Upstream : public mapManager::occMap {
 public:
  Upstream() { initMap(); }
  void add_lidar(const std::vector<float>& p, double x) {
    auto msg = std::make_shared<sensor_msgs::msg::PointCloud2>();
    pcl::PointCloud<pcl::PointXYZ> cloud;
    for (size_t i = 0; i + 2 < p.size(); i += 3) cloud.push_back(pcl::PointXYZ(p[i], p[i + 1], p[i + 2]));
    pcl::toROSMsg(cloud, *msg);
    pointcloudOdomCB(msg, odom(x));
    updateOccupancyCB();
  }
  void add_depth(const std::vector<float>& d, double x) {
    cv::Mat img(kH, kW, CV_16UC1);
    for (int i = 0; i < kW * kH; ++i) img.at<uint16_t>(i / kW, i % kW) = static_cast<uint16_t>(1000.0f * d[i] + 0.5f);
    depthOdomCB(cv_bridge::CvImage(std_msgs::msg::Header(), "16UC1", img).toImageMsg(), odom(x));
    updateOccupancyCB();
  }
  bool occupied(const Box& b) {
    for (double x = b.lo.x() + 0.02; x < b.hi.x(); x += 0.05)
      for (double y = b.lo.y() + 0.02; y < b.hi.y(); y += 0.05)
        for (double z = 0.15; z < std::min(b.hi.z(), 0.6); z += 0.1)
          if (isOccupied(Vector3d(x, y, z))) return true;
    return false;
  }

 private:
  static nav_msgs::msg::Odometry::SharedPtr odom(double x) {
    auto o = std::make_shared<nav_msgs::msg::Odometry>();
    o->pose.pose.position.x = kBody.x() + x;
    o->pose.pose.position.y = kBody.y();
    o->pose.pose.position.z = kBody.z();
    o->pose.pose.orientation.w = 1.0;
    return o;
  }
};

class Ours {
 public:
  explicit Ours(bool lidar) : nav_(config(lidar)) {}
  void add_lidar(const std::vector<float>& p, double x) {
    t_ += 0.05;
    nav_.add_odometry(t_, {kBody + Vector3d(x, 0, 0), Eigen::Quaterniond::Identity()});
    nav_.add_lidar(t_, p.data(), nullptr, static_cast<int>(p.size() / 3));
    nav_.step(t_);
  }
  void add_depth(const std::vector<float>& d, double x) {
    t_ += 0.05;
    nav_.add_odometry(t_, {kBody + Vector3d(x, 0, 0), Eigen::Quaterniond::Identity()});
    nav_.add_depth(t_, d.data(), kW, kH, kF, kF, kCx, kCy);
    nav_.step(t_);
  }
  bool occupied(const Box& b) {
    for (double x = b.lo.x() + 0.02; x < b.hi.x(); x += 0.05)
      for (double y = b.lo.y() + 0.02; y < b.hi.y(); y += 0.05)
        if (nav_.map().blocked(x, y)) return true;
    return false;
  }

 private:
  static navrl_go2::NavigatorConfig config(bool lidar) {
    navrl_go2::NavigatorConfig c;
    c.lidar.enabled = lidar;
    c.lidar.mount = {kLidarPos, Eigen::Quaterniond(kLidarRot)};
    c.camera.mount = {kCameraPos, Eigen::Quaterniond(kCameraRot)};
    c.camera.min_range = 0.25;
    c.camera.max_range = 3.5;
    c.lidar.max_range = 6.5;
    c.depth_step = 1;
    return c;
  }
  navrl_go2::Navigator nav_;
  double t_ = 100.0;
};

using Data = std::vector<float>;
using Add = std::function<void(const Data&, double)>;  // data, x of the robot
struct Case {
  const char* name;
  bool lidar;   // is there a lidar?
  bool wanted;  // must the box be in the map at the end?
  std::function<bool(Add, Add, std::function<bool(const Box&)>)> run;
};
}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  // No surface lies on the border between two voxels.
  const auto wall = [](double x) { return Box{{x + 0.05, -6.0, 0.0}, {x + 0.25, 6.0, 2.5}}; };
  const Box front{{1.54, -0.24, 0.0}, {1.84, 0.24, 0.46}};  // 1.2 m in front of the camera
  const Box beside{{0.44, 0.27, 0.31}, {0.56, 0.34, 0.46}};  // the end of a beam, 0.1 m beside the front leg
  const Box low{{0.54, -0.24, 0.0}, {0.64, 0.24, 0.16}};    // 0.2 m in front of the camera, below the lidar's view
  const std::vector<Case> cases = {
      {"1 end of a beam beside the front leg, has left the camera's view (no lidar)", false, true,
       [&](Add, Add d, auto occ) {
         const Scene s{beside, wall(3.0)};
         for (int i = 0; i < 10; ++i) d(depth(s, -1.0), -1.0);
         for (int i = 0; i < 20; ++i) d(depth(s), 0.0);
         return occ(beside);
       }},
      {"2 the points of the box come last in the point cloud", true, true,
       [&](Add l, Add, auto occ) {
         Data box, rest;
         const Data p = lidar({front, wall(8.0)});
         for (size_t i = 0; i + 2 < p.size(); i += 3) {
           const Vector3d q = kBody + kLidarPos + kLidarRot * Vector3d(p[i], p[i + 1], p[i + 2]);
           const bool on = q.x() > 1.4 && q.x() < 1.9 && std::abs(q.y()) < 0.25 && q.z() > 0.05;
           (on ? box : rest).insert((on ? box : rest).end(), p.begin() + i, p.begin() + i + 3);
         }
         rest.insert(rest.end(), box.begin(), box.end());
         for (int i = 0; i < 20; ++i) l(rest, 0.0);
         return occ(front);
       }},
      {"3 box is gone since the last image: the camera has stopped", true, false,
       [&](Add l, Add d, auto occ) {
         for (int i = 0; i < 12; ++i) i % 3 == 0 ? l(lidar({front, wall(4.0)}), 0.0) : d(depth({front, wall(4.0)}), 0.0);
         for (int i = 0; i < 60; ++i) l(lidar({wall(4.0)}), 0.0);
         return occ(front);
       }},
      {"4 box is gone, the next wall is 8 m away (lidar only)", true, false,
       [&](Add l, Add, auto occ) {
         for (int i = 0; i < 12; ++i) l(lidar({front, wall(8.0)}), 0.0);
         for (int i = 0; i < 60; ++i) l(lidar({wall(8.0)}), 0.0);
         return occ(front);
       }},
      {"5 low box 0.2 m in front of the camera, too close to be measured", true, true,
       [&](Add l, Add d, auto occ) {
         const Scene s{low, wall(3.0)};
         for (int i = 0; i < 20; ++i) i % 3 == 0 ? l(lidar(s, -1.0), -1.0) : d(depth(s, -1.0), -1.0);
         for (int i = 0; i < 30; ++i) i % 3 == 0 ? l(lidar(s), 0.0) : d(depth(s), 0.0);
         return occ(low);
       }},
      {"6 box, and a post 0.4 m from the camera at the left edge (no lidar)", false, true,
       [&](Add, Add d, auto occ) {
         const Scene s{front, wall(3.0), {{0.73, 0.26, 0.0}, {0.77, 0.38, 1.5}}};
         for (int i = 0; i < 20; ++i) d(depth(s), 0.0);
         return occ(front);
       }},
      {"7 low box is gone, open floor behind it (lidar only)", true, false,
       [&](Add l, Add, auto occ) {
         const Box b{{1.54, -0.24, 0.0}, {1.84, 0.24, 0.26}};
         for (int i = 0; i < 12; ++i) l(lidar({b, wall(4.0)}), 0.0);
         for (int i = 0; i < 60; ++i) l(lidar({wall(4.0)}), 0.0);
         return occ(b);
       }},
  };
  std::printf("%-77s %-8s %-13s %s\n", "scene", "in map?", "NavRL's map", "this repository");
  int bad[2] = {0, 0};
  for (const Case& c : cases) {
    std::streambuf* saved = std::cout.rdbuf(nullptr);  // the constructor prints all parameters
    auto up = std::make_shared<Upstream>();
    std::cout.rdbuf(saved);
    Ours ours(c.lidar);
    const bool a = c.run([&](const Data& p, double x) { up->add_lidar(p, x); }, [&](const Data& p, double x) { up->add_depth(p, x); },
                         [&](const Box& q) { return up->occupied(q); });
    const bool b = c.run([&](const Data& p, double x) { ours.add_lidar(p, x); }, [&](const Data& p, double x) { ours.add_depth(p, x); },
                         [&](const Box& q) { return ours.occupied(q); });
    bad[0] += a != c.wanted;
    bad[1] += b != c.wanted;
    std::printf("%-77s %-8s %-13s %s\n", c.name, c.wanted ? "yes" : "no", a == c.wanted ? "correct" : a ? "still there" : "missing",
                b == c.wanted ? "correct" : b ? "still there" : "missing");
  }
  std::printf("wrong: NavRL's map %d of %zu, this repository %d of %zu\n", bad[0], cases.size(), bad[1], cases.size());
  rclcpp::shutdown();
  return 0;
}
