// Python module navrl_go2_core. The simulation and the tests use it; the ROS nodes link the same library.
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // lists such as sigma are copied: assign the whole list

#include <stdexcept>

#include "navigator.hpp"

namespace py = pybind11;
using namespace navrl_go2;
using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;

namespace {
Pose pose_of(const Vec3& p, const Eigen::Vector4d& q_wxyz) {
  return {p, Eigen::Quaterniond(q_wxyz[0], q_wxyz[1], q_wxyz[2], q_wxyz[3]).normalized()};
}
}  // namespace

PYBIND11_MODULE(navrl_go2_core, m) {
  py::enum_<State>(m, "State")
      .value("IDLE", State::kIdle).value("ACTIVE", State::kActive).value("REACHED", State::kReached).value("NO_DATA", State::kNoData)
      .value("YIELDING", State::kYielding);

  py::class_<MapConfig>(m, "MapConfig")
      .def_readwrite("res", &MapConfig::res).def_readwrite("res_z", &MapConfig::res_z)
      .def_readwrite("half_size", &MapConfig::half_size).def_readwrite("h_min", &MapConfig::h_min)
      .def_readwrite("h_max", &MapConfig::h_max).def_readwrite("top", &MapConfig::top).def_readwrite("hold", &MapConfig::hold)
      .def_readwrite("forget", &MapConfig::forget).def_readwrite("free_time", &MapConfig::free_time)
      .def_readwrite("settle_time", &MapConfig::settle_time).def_readwrite("forget_novel", &MapConfig::forget_novel)
      .def_readwrite("gone_time", &MapConfig::gone_time).def_readwrite("view_up", &MapConfig::view_up)
      .def_readwrite("left_voxels", &MapConfig::left_voxels)
      .def_readwrite("edge_margin", &MapConfig::edge_margin).def_readwrite("floor_margin", &MapConfig::floor_margin);
  py::class_<FloorConfig>(m, "FloorConfig")
      .def_readwrite("stand_height", &FloorConfig::stand_height).def_readwrite("tau", &FloorConfig::tau)
      .def_readwrite("band", &FloorConfig::band).def_readwrite("range", &FloorConfig::range);
  py::class_<TrackerConfig>(m, "TrackerConfig")
      .def_readwrite("range", &TrackerConfig::range).def_readwrite("accel", &TrackerConfig::accel)
      .def_readwrite("gate", &TrackerConfig::gate).def_readwrite("lost", &TrackerConfig::lost)
      .def_readwrite("min_height", &TrackerConfig::min_height).def_readwrite("min_points", &TrackerConfig::min_points)
      .def_readwrite("sigma", &TrackerConfig::sigma).def_readwrite("confirm_travel", &TrackerConfig::confirm_travel)
      .def_readwrite("new_width", &TrackerConfig::new_width)
      .def_readwrite("confirm_hits", &TrackerConfig::confirm_hits).def_readwrite("max_width", &TrackerConfig::max_width)
      .def_readwrite("confirm_speed", &TrackerConfig::confirm_speed).def_readwrite("confirm_age", &TrackerConfig::confirm_age);
  py::class_<ShieldConfig>(m, "ShieldConfig")
      .def_readwrite("disc_offset", &ShieldConfig::disc_offset).def_readwrite("disc_radius", &ShieldConfig::disc_radius)
      .def_readwrite("growth", &ShieldConfig::growth).def_readwrite("margin", &ShieldConfig::margin).def_readwrite("margin_moving", &ShieldConfig::margin_moving)
      .def_readwrite("margin_now", &ShieldConfig::margin_now)
      .def_readwrite("horizon", &ShieldConfig::horizon).def_readwrite("react", &ShieldConfig::react)
      .def_readwrite("brake", &ShieldConfig::brake).def_readwrite("v_max", &ShieldConfig::v_max)
      .def_readwrite("v_side", &ShieldConfig::v_side)
      .def_readwrite("yield_horizon", &ShieldConfig::yield_horizon).def_readwrite("yield_speed", &ShieldConfig::yield_speed)
      .def_readwrite("yield_margin", &ShieldConfig::yield_margin).def_readwrite("accel", &ShieldConfig::accel)
      .def_readwrite("exit_time", &ShieldConfig::exit_time).def_readwrite("usual_speed", &ShieldConfig::usual_speed)
      .def_readwrite("usual_accel", &ShieldConfig::usual_accel).def_readwrite("stand_time", &ShieldConfig::stand_time);
  py::enum_<Aside>(m, "Aside")
      .value("YIELD", Aside::kYield).value("ALONG", Aside::kAlong).value("NEVER", Aside::kNever);
  py::class_<GuideConfig>(m, "GuideConfig")
      .def_readwrite("radius", &GuideConfig::radius).def_readwrite("comfort", &GuideConfig::comfort)
      .def_readwrite("weight", &GuideConfig::weight).def_readwrite("look_ahead", &GuideConfig::look_ahead)
      .def_readwrite("period", &GuideConfig::period);
  py::class_<SensorConfig>(m, "SensorConfig")
      .def("set_mount", [](SensorConfig& s, const Vec3& p, const Eigen::Vector4d& q) { s.mount = pose_of(p, q); })
      .def_readwrite("min_range", &SensorConfig::min_range).def_readwrite("max_range", &SensorConfig::max_range)
      .def_readwrite("timeout", &SensorConfig::timeout).def_readwrite("enabled", &SensorConfig::enabled);
  py::class_<NavigatorConfig>(m, "NavigatorConfig")
      .def(py::init<>())
      .def_readwrite("map", &NavigatorConfig::map).def_readwrite("floor", &NavigatorConfig::floor)
      .def_readwrite("tracker", &NavigatorConfig::tracker).def_readwrite("shield", &NavigatorConfig::shield)
      .def_readwrite("guide", &NavigatorConfig::guide).def_readwrite("use_guide", &NavigatorConfig::use_guide)
      .def_readwrite("response", &NavigatorConfig::response)
      .def_readwrite("patience", &NavigatorConfig::patience)
      .def_readwrite("policy_speed", &NavigatorConfig::policy_speed)
      .def_readwrite("lidar", &NavigatorConfig::lidar).def_readwrite("camera", &NavigatorConfig::camera)
      .def_readwrite("depth_step", &NavigatorConfig::depth_step).def_readwrite("h_slope", &NavigatorConfig::h_slope)
      .def_readwrite("v_max", &NavigatorConfig::v_max).def_readwrite("v_side", &NavigatorConfig::v_side)
      .def_readwrite("v_unseen", &NavigatorConfig::v_unseen).def_readwrite("yaw_rate_max", &NavigatorConfig::yaw_rate_max).def_readwrite("accel", &NavigatorConfig::accel)
      .def_readwrite("inflation", &NavigatorConfig::inflation).def_readwrite("width_margin", &NavigatorConfig::width_margin)
      .def_readwrite("slow_without_camera", &NavigatorConfig::slow_without_camera)
      .def_readwrite("goal_tolerance", &NavigatorConfig::goal_tolerance)
      .def_readwrite("slow_radius", &NavigatorConfig::slow_radius)
      .def_readwrite("use_policy", &NavigatorConfig::use_policy).def_readwrite("use_shield", &NavigatorConfig::use_shield)
      .def_readwrite("step_aside", &NavigatorConfig::step_aside).def_readwrite("accel_after", &NavigatorConfig::accel_after);

  py::class_<Command>(m, "Command")
      .def_readonly("vx", &Command::vx).def_readonly("vy", &Command::vy).def_readonly("wz", &Command::wz)
      .def_readonly("state", &Command::state).def_readonly("shielded", &Command::shielded)
      .def_readonly("stuck", &Command::stuck).def_readonly("impatient", &Command::impatient).def_readonly("lidar_ok", &Command::lidar_ok)
      .def_readonly("camera_ok", &Command::camera_ok);
  py::class_<Track>(m, "Track")
      .def_readonly("id", &Track::id).def_readonly("p", &Track::p).def_readonly("v", &Track::v)
      .def_readonly("width", &Track::width).def_readonly("top", &Track::top).def_readonly("moving", &Track::moving)
      .def_readonly("hits", &Track::hits).def_readonly("t_walked", &Track::t_walked)
      .def_property_readonly("seen_by", [](const Track& t) { return py::make_tuple(t.seen_by[0], t.seen_by[1]); });
  py::class_<Timing>(m, "Timing")
      .def_readonly("lidar", &Timing::lidar).def_readonly("camera", &Timing::camera).def_readonly("map", &Timing::map)
      .def_readonly("guide", &Timing::guide)
      .def_readonly("policy", &Timing::policy).def_readonly("shield", &Timing::shield);

  py::class_<Navigator>(m, "Navigator")
      .def(py::init<const NavigatorConfig&>())
      .def("load_policy", [](Navigator& n, const std::string& path) {
        std::string error;
        if (!n.load_policy(path, &error)) throw std::runtime_error(error);
      })
      .def("add_odometry", [](Navigator& n, double t, const Vec3& p, const Eigen::Vector4d& q) { n.add_odometry(t, pose_of(p, q)); })
      .def("add_gyro", &Navigator::add_gyro).def("set_speed", &Navigator::set_speed)
      .def("pose", [](const Navigator& n) -> py::object {  // the newest: t, position, quaternion w x y z
        double t;
        Pose p;
        if (!n.pose(&t, &p)) return py::none();
        return py::make_tuple(t, p.p, Eigen::Vector4d(p.q.w(), p.q.x(), p.q.y(), p.q.z()));
      })
      .def("add_lidar", [](Navigator& n, double t, const Array& points, const py::object& offsets) {
        if (points.ndim() != 2 || points.shape(1) != 3) throw std::invalid_argument("points: n x 3");
        Array o;
        if (!offsets.is_none()) o = offsets.cast<Array>();
        if (!offsets.is_none() && o.size() != points.shape(0)) throw std::invalid_argument("one offset for each point");
        n.add_lidar(t, points.data(), offsets.is_none() ? nullptr : o.data(), static_cast<int>(points.shape(0)));
      }, py::arg("t"), py::arg("points"), py::arg("offsets") = py::none())
      .def("add_depth", [](Navigator& n, double t, const Array& depth, double fx, double fy, double cx, double cy) {
        if (depth.ndim() != 2) throw std::invalid_argument("depth: height x width");
        n.add_depth(t, depth.data(), static_cast<int>(depth.shape(1)), static_cast<int>(depth.shape(0)), fx, fy, cx, cy);
      })
      .def("set_goal", &Navigator::set_goal).def("cancel", &Navigator::cancel).def("step", &Navigator::step)
      .def("drive", &Navigator::drive, py::arg("t"), py::arg("vx"), py::arg("vy"), py::arg("wz"), py::arg("extra_margin") = 0.0,
           py::arg("aside") = Aside::kYield)
      .def("set_keep_out", &Navigator::set_keep_out, py::arg("p"), py::arg("radius"))
      .def_property_readonly("guide", [](const Navigator& n) {  // found, point, length, path
        const GuideResult& g = n.guide();
        return py::make_tuple(g.found, g.point, g.length, g.path);
      })
      .def("set_true_tracks", [](Navigator& n, double t, const std::vector<std::array<double, 6>>& a) {  // x, y, vx, vy, width, top
        std::vector<Track> k(a.size());
        for (size_t i = 0; i < a.size(); ++i) {
          k[i].id = static_cast<int>(i) + 1;
          k[i].p = Vec2(a[i][0], a[i][1]);
          k[i].v = Vec2(a[i][2], a[i][3]);
          k[i].width = a[i][4];
          k[i].top = a[i][5];
          k[i].t = k[i].t_seen = t;
          k[i].moving = true;
        }
        n.set_true_tracks(k);
      })
      .def("moving", &Navigator::moving).def_property_readonly("tracks", &Navigator::tracks)
      .def_property_readonly("timing", &Navigator::timing).def_property_readonly("goal_distance", &Navigator::goal_distance)
      .def_property_readonly("ranges", &Navigator::ranges)
      .def_property_readonly("observation", [](const Navigator& n) {
        const Observation& o = n.observation();
        return py::make_tuple(o.state, o.scan, o.dyn);
      })
      .def("scan", [](const Navigator& n, int sensor) {  // points (x, y, height), hit, label
        const Scan& s = n.scan(sensor);
        const py::ssize_t k = static_cast<py::ssize_t>(n.labels(sensor).size());
        py::array_t<float> p({k, py::ssize_t{3}});
        py::array_t<uint8_t> a({k, py::ssize_t{2}});
        for (py::ssize_t i = 0; i < k; ++i) {
          for (int j = 0; j < 3; ++j) p.mutable_at(i, j) = s.rays[i].p[j];
          a.mutable_at(i, 0) = s.rays[i].hit;
          a.mutable_at(i, 1) = n.labels(sensor)[i];
        }
        return py::make_tuple(p, a);
      })
      .def("keep_cloud", &Navigator::keep_cloud)
      .def("cloud", [](Navigator& n) {  // points (x, y, z, height)
        const auto c = n.cloud();
        py::array_t<float> a({static_cast<py::ssize_t>(c.size()), py::ssize_t{4}});
        for (size_t i = 0; i < c.size(); ++i) std::copy(c[i].begin(), c[i].end(), a.mutable_data(static_cast<py::ssize_t>(i), 0));
        return a;
      })
      .def("floor_plane", [](const Navigator& n, int sensor) { return n.floor(sensor).plane(); })
      .def("blocked", [](const Navigator& n, double x, double y) { return n.map().blocked(x, y); })
      .def("distance", [](const Navigator& n, double x, double y) { return n.map().distance(x, y); })
      .def("voxel", [](const Navigator& n, double x, double y, double h) { return n.map().voxel(x, y, h); })
      .def("layer_ages", [](const Navigator& n, double x, double y, double h, double t) { return n.map().layer_ages(x, y, h, t); })
      .def("grid", [](const Navigator& n) {  // blocked cells [ix, iy], corner of the map
        const FusionMap& g = n.map();
        py::array_t<uint8_t> a({g.size(), g.size()});
        std::copy(g.blocked_grid().begin(), g.blocked_grid().end(), a.mutable_data());
        return py::make_tuple(a, g.corner());
      });

  py::class_<Policy>(m, "Policy")
      .def(py::init([](const std::string& path) {
        auto p = std::make_unique<Policy>();
        std::string error;
        if (!p->load(path, &error)) throw std::runtime_error(error);
        return p;
      }))
      .def("forward", [](const Policy& p, const Array& obs) {  // the 205 numbers of navrl_lab/ppo.py
        if (obs.size() != 205) throw std::invalid_argument("205 numbers");
        Observation o;
        const float* x = obs.data();
        std::copy(x, x + 8, o.state.begin());
        std::copy(x + 8, x + 152, o.scan.begin());
        std::copy(x + 155, x + 205, o.dyn.begin());
        return p.forward(o);
      });
  m.def("make_observation", [](const Vec2& robot, const Vec2& v, double height, const Vec2& goal, const Vec2& dir,
                               const std::array<double, kRays>& ranges, const std::vector<std::array<double, 6>>& obstacles,
                               double width_margin) {
    std::vector<PolicyObstacle> ob;
    for (const auto& a : obstacles) ob.push_back({Vec2(a[0], a[1]), Vec2(a[2], a[3]), a[4], a[5]});
    const Observation o = make_observation(robot, v, height, goal, dir, ranges, ob, width_margin);
    return py::make_tuple(o.state, o.scan, o.dyn);
  }, py::arg("robot"), py::arg("velocity"), py::arg("height"), py::arg("goal"), py::arg("goal_dir"), py::arg("ranges"),
     py::arg("obstacles"), py::arg("width_margin") = 0.0);
}
