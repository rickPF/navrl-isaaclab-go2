// How much computing time and memory does the navigation need on this computer?
//
// The robot trots through a room with 18 obstacles, 5 people and walls. The sensors are cast analytically with the data
// rates of the real ones: Mid-360 (200,000 points per second in frames of 0.1 s), D435i (848 x 480, 15 images per
// second), an odometry with 10 poses per second, a gyroscope with 200 Hz. Everything is computed as fast as possible in
// one thread. Making the data is not part of the measured time.
//
//   navrl_bench [policy file] [seconds]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "navigator.hpp"

using namespace navrl_go2;

namespace {

struct Box { double x, y, hx, hy, h; };
struct Person { double x, y, vx, vy; };

double cast(const Vec3& o, const Vec3& d, const std::vector<Box>& boxes, const std::vector<Person>& people) {
  double t = d.z() < -1e-9 ? -o.z() / d.z() : 40.0;
  for (const Box& b : boxes) {
    double lo = 0.0, hi = t;
    const double c[3] = {b.x, b.y, 0.5 * b.h}, h[3] = {b.hx, b.hy, 0.5 * b.h};
    for (int k = 0; k < 3 && lo < hi; ++k) {
      const double inv = 1.0 / (std::abs(d[k]) > 1e-12 ? d[k] : 1e-12);
      const double t1 = (c[k] - h[k] - o[k]) * inv, t2 = (c[k] + h[k] - o[k]) * inv;
      lo = std::max(lo, std::min(t1, t2));
      hi = std::min(hi, std::max(t1, t2));
    }
    if (lo < hi && lo > 0.0) t = std::min(t, lo);
  }
  for (const Person& q : people) {
    const double ex = o.x() - q.x, ey = o.y() - q.y, a = d.x() * d.x() + d.y() * d.y(), b = d.x() * ex + d.y() * ey;
    const double disc = b * b - a * (ex * ex + ey * ey - 0.0625);
    if (disc <= 0.0) continue;
    const double s = (-b - std::sqrt(disc)) / a, z = o.z() + s * d.z();
    if (s > 0.0 && z > 0.0 && z < 1.7) t = std::min(t, s);
  }
  return t;
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Stat {
  const char* name;
  std::vector<double> ms;
  template <typename F>
  void run(F&& f) {
    const double t0 = now_ms();
    f();
    ms.push_back(now_ms() - t0);
  }
  double sum() const { double s = 0.0; for (double v : ms) s += v; return s; }
  void print(double seconds) {
    std::sort(ms.begin(), ms.end());
    std::printf("%-34s %6zu x  mean %6.2f ms   99 %% %6.2f ms   longest %6.2f ms   %5.1f %% of a core\n", name, ms.size(), sum() / ms.size(),
                ms[static_cast<size_t>(0.99 * (ms.size() - 1))], ms.back(), 0.1 * sum() / seconds);
  }
};

}  // namespace

int main(int argc, char** argv) {
  const std::string policy = argc > 1 ? argv[1] : "models/navrl_policy.bin";
  const double seconds = argc > 2 ? std::atof(argv[2]) : 60.0;
  NavigatorConfig cfg;
  cfg.lidar.mount = {Vec3(0.161, 0, 0.123), Eigen::Quaterniond(Eigen::AngleAxisd(13 * M_PI / 180, Vec3::UnitY()))};
  Eigen::Matrix3d optical;
  optical << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  cfg.camera.mount = {Vec3(0.345, 0, 0.03), Eigen::AngleAxisd(10 * M_PI / 180, Vec3::UnitY()) * Eigen::Quaterniond(optical)};
  cfg.camera.min_range = 0.25;
  cfg.camera.max_range = 3.5;
  cfg.lidar.max_range = 6.5;
  Navigator nav(cfg);
  std::string error;
  if (!nav.load_policy(policy, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }

  std::mt19937 rng(1);
  const auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
  std::vector<Box> boxes = {{0, 7, 8, .1, 2}, {0, -7, 8, .1, 2}, {8, 0, .1, 7, 2}, {-8, 0, .1, 7, 2}};
  while (boxes.size() < 22) {
    const Box b{uni(-7, 7), uni(-6, 6), uni(.15, .4), uni(.15, .4), uni(0, 1) < .4 ? uni(.12, .28) : uni(.4, 1.8)};
    if (std::abs(std::hypot(b.x, b.y) - 4.0) > 1.0) boxes.push_back(b);  // the robot walks on a circle of 4 m
  }
  std::vector<Person> people;
  for (int i = 0; i < 5; ++i) people.push_back({uni(-6, 6), uni(-6, 6), uni(-1, 1), uni(-1, 1)});

  const double speed = 0.8, w = 2 * M_PI * 2.5;
  const auto pose = [&](double t) {
    const double a = speed * t / 4.0;
    return Pose{Vec3(4 * std::cos(a), 4 * std::sin(a), 0.32 + 0.005 * std::sin(2 * w * t)),
                Eigen::AngleAxisd(a + M_PI / 2, Vec3::UnitZ()) * Eigen::AngleAxisd(0.02 * std::sin(w * t), Vec3::UnitY()) *
                    Eigen::AngleAxisd(0.03 * std::cos(w * t), Vec3::UnitX())};
  };

  Stat lidar{"lidar frame (20,000 points)", {}}, camera{"depth image (848 x 480)", {}}, step{"command (map, guide, policy, shield)", {}},
      other{"odometry and gyroscope", {}};
  constexpr int kW = 848, kH = 480;
  const double f = 424 / std::tan(43.5 * M_PI / 180);
  std::vector<uint16_t> depth(kW * kH);
  std::vector<float> points, offsets;
  std::normal_distribution<double> noise(0.0, 0.02);
  const double start = now_ms();
  double making = 0.0;
  for (int k = 0; k < static_cast<int>(200 * seconds); ++k) {  // steps of 5 ms
    const double t = 0.005 * k;
    const double t0 = now_ms();
    for (Person& q : people) {
      q.x += 0.005 * q.vx, q.y += 0.005 * q.vy;
      if (std::abs(q.x) > 7) q.vx = -q.vx;
      if (std::abs(q.y) > 6) q.vy = -q.vy;
    }
    const Pose here = pose(t), next = pose(t + 0.005);
    const Eigen::AngleAxisd turn(here.q.conjugate() * next.q);
    const Vec3 rate = turn.axis() * turn.angle() / 0.005;
    const Pose from = here * cfg.lidar.mount;
    for (int i = 0; i < 1000; ++i) {
      const double az = uni(-M_PI, M_PI), el = uni(-7, 52) * M_PI / 180;
      const Vec3 d(std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el));
      const double r = cast(from.p, from.q * d, boxes, people);
      const double q = r < 39 ? r + noise(rng) : 0.0;
      for (int j = 0; j < 3; ++j) points.push_back(static_cast<float>(q * d[j]));
      offsets.push_back(static_cast<float>(0.005 * (k % 20)));
    }
    const bool image = k % 13 == 0;
    if (image) {
      const Pose cam = here * cfg.camera.mount;
      for (int v = 0; v < kH; v += 4)
        for (int u = 0; u < kW; u += 4) {  // every fourth pixel is enough: the navigator takes every eighth
          const Vec3 d((u - 423.5) / f, (v - 239.5) / f, 1.0);
          const double z = cast(cam.p, cam.q * d.normalized(), boxes, people) / d.norm();
          depth[v * kW + u] = z > 0.28 && z < 10 ? static_cast<uint16_t>(1000 * z * (1 + 0.01 * z * noise(rng) / 0.02)) : 0;
        }
    }
    making += now_ms() - t0;

    other.run([&] { nav.add_gyro(t, rate); });
    if (k % 20 == 19) {
      lidar.run([&] { nav.add_lidar(t - 0.095, points.data(), offsets.data(), static_cast<int>(offsets.size())); });
      points.clear();
      offsets.clear();
    }
    if (k % 20 == 9 && k > 20) other.run([&] { nav.add_odometry(t - 0.05, pose(t - 0.05)); });
    if (image) camera.run([&] { nav.add_depth(t, depth.data(), kW, kH, f, f, 423.5, 239.5); });
    if (k % 200 == 100) nav.set_goal(Vec2(-4 * std::sin(t), 4 * std::cos(t)));
    if (k % 8 == 0) step.run([&] { nav.step(t); });
  }
  const double busy = lidar.sum() + camera.sum() + step.sum() + other.sum();
  std::printf("%.0f s of sensor data in %.1f s, of which %.1f s were spent on making the data\n", seconds, (now_ms() - start) / 1000, making / 1000);
  for (Stat* s : {&lidar, &camera, &step, &other}) s->print(seconds);
  std::printf("together: %.1f %% of one core\n", 0.1 * busy / seconds);
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);)
    if (line.rfind("VmHWM", 0) == 0) std::printf("memory: %s\n", line.c_str() + 6);
  std::printf("moving obstacles seen at the end: %zu\n", nav.moving(seconds).size());
  return 0;
}
