// ROS 2 node around core/navigator: odometry, points, depth images and a goal in, velocity commands out.
// Parameters: config/go2.yaml. Topics: docs/go2.md.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/int8.hpp>
#include <std_msgs/msg/u_int8.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <visualization_msgs/msg/marker_array.hpp>
#ifdef HAVE_LIVOX
#include <livox_ros_driver2/msg/custom_msg.hpp>
#endif

#include "navigator.hpp"

using namespace navrl_go2;
using geometry_msgs::msg::PointStamped;
using geometry_msgs::msg::PoseStamped;
using geometry_msgs::msg::TwistStamped;
using nav_msgs::msg::Odometry;
using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;
using sensor_msgs::msg::PointCloud2;
using sensor_msgs::msg::PointField;

namespace {

double seconds(const builtin_interfaces::msg::Time& t) { return t.sec + 1e-9 * t.nanosec; }

Pose inverse(const Pose& a) {
  const Eigen::Quaterniond q = a.q.conjugate();
  return {-(q * a.p), q};
}

Pose pose_of(const geometry_msgs::msg::Pose& m) {
  return {Vec3(m.position.x, m.position.y, m.position.z),
          Eigen::Quaterniond(m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z).normalized()};
}

// x, y, z [m], roll, pitch, yaw [deg]
Pose pose_of(const std::vector<double>& v) {
  const double d = M_PI / 180.0;
  return {Vec3(v[0], v[1], v[2]), Eigen::AngleAxisd(v[5] * d, Vec3::UnitZ()) * Eigen::AngleAxisd(v[4] * d, Vec3::UnitY()) *
                                      Eigen::AngleAxisd(v[3] * d, Vec3::UnitX())};
}

}  // namespace

class NavrlNode : public rclcpp::Node {
 public:
  NavrlNode() : Node("navrl") {
    read_parameters();
    nav_ = std::make_unique<Navigator>(cfg_);
    std::string error;
    if (!nav_->load_policy(policy_, &error)) throw std::runtime_error("policy: " + error);

    const auto sensor = rclcpp::SensorDataQoS();
    const auto add = [this](auto s) { subs_.push_back(s); };
    add(create_subscription<Odometry>("odometry", rclcpp::QoS(50).best_effort(), [this](Odometry::ConstSharedPtr m) { on_odometry(*m); }));
    if (use_imu_)
      add(create_subscription<sensor_msgs::msg::Imu>("imu", rclcpp::QoS(200).best_effort(), [this](sensor_msgs::msg::Imu::ConstSharedPtr m) {
        const auto& w = m->angular_velocity;
        nav_->add_gyro(seconds(m->header.stamp), imu_rot_ * Vec3(w.x, w.y, w.z));
        publish_odometry();
      }));
    if (cfg_.lidar.enabled) {
      if (livox_format_) {
#ifdef HAVE_LIVOX
        add(create_subscription<livox_ros_driver2::msg::CustomMsg>("points", sensor, [this](livox_ros_driver2::msg::CustomMsg::ConstSharedPtr m) { on_livox(*m); }));
#else
        throw std::runtime_error("lidar.format is livox, but this node was built without livox_ros_driver2");
#endif
      } else {
        add(create_subscription<PointCloud2>("points", sensor, [this](PointCloud2::ConstSharedPtr m) { on_points(m); }));
      }
    }
    if (cfg_.camera.enabled) {
      add(create_subscription<Image>("depth", sensor, [this](Image::ConstSharedPtr m) { on_depth(*m); }));
      add(create_subscription<CameraInfo>("depth_info", sensor, [this](CameraInfo::ConstSharedPtr m) { info_ = m; }));
    }
    add(create_subscription<PoseStamped>("goal_pose", 5, [this](PoseStamped::ConstSharedPtr m) { on_goal(m->header, m->pose.position); }));
    add(create_subscription<PointStamped>("way_point", 5, [this](PointStamped::ConstSharedPtr m) { on_goal(m->header, m->point); }));
    // linear.x, linear.y, angular.z: velocity. linear.z: added to the margins of the shield [m]; negative: closer.
    // angular.x: what to do about somebody who would walk into the robot even if it stood still.
    // 0: step aside, but not into navrl/keep_out. 1: only forwards or backwards, but anywhere. 2: nothing.
    add(create_subscription<TwistStamped>("navrl/drive", 5, [this](TwistStamped::ConstSharedPtr m) {
      if (outdated(m->header, goal_stamp_)) return;
      drive_stamp_ = seconds(m->header.stamp);
      drive_ = m;
      t_drive_ = now();
      nav_->cancel();
    }));
    // The place around the dock, in the frame of the odometry. point.z: its radius [m], 0: there is none.
    add(create_subscription<PointStamped>("navrl/keep_out", 5, [this](PointStamped::ConstSharedPtr m) { nav_->set_keep_out(Vec2(m->point.x, m->point.y), m->point.z); }));
    add(create_subscription<std_msgs::msg::Int8>("stop", 5, [this](std_msgs::msg::Int8::ConstSharedPtr m) { stopped_ = m->data != 0; }));
    add(create_subscription<std_msgs::msg::Float32>("speed", 5, [this](std_msgs::msg::Float32::ConstSharedPtr m) { nav_->set_speed(m->data); }));

    cmd_pub_ = create_publisher<TwistStamped>("cmd_vel", 5);
    odom_pub_ = create_publisher<Odometry>("navrl/odom", 50);
    state_pub_ = create_publisher<std_msgs::msg::UInt8>("navrl/state", 5);
    reached_pub_ = create_publisher<PointStamped>("navrl/reached", 5);
    map_pub_ = create_publisher<PointCloud2>("navrl/map", 1);
    path_pub_ = create_publisher<nav_msgs::msg::Path>("navrl/path", 1);
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("navrl/obstacles", 1);
    cloud_pub_ = create_publisher<PointCloud2>("navrl/cloud", 5);
    diag_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", 5);
    tf_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    timers_.push_back(rclcpp::create_timer(this, get_clock(), rclcpp::Duration::from_seconds(1.0 / rate_), [this] { on_step(); }));
    timers_.push_back(rclcpp::create_timer(this, get_clock(), rclcpp::Duration::from_seconds(0.2), [this] { show(); }));
    timers_.push_back(rclcpp::create_timer(this, get_clock(), rclcpp::Duration::from_seconds(1.0), [this] { report(); }));
    RCLCPP_INFO(get_logger(), "ready: lidar %s, camera %s, %.1f m/s", cfg_.lidar.enabled ? "on" : "off", cfg_.camera.enabled ? "on" : "off", cfg_.v_max);
  }

 private:
  // ---- parameters. "1" and "1.0" are both accepted for a number.
  rclcpp::ParameterValue get(const std::string& name, const rclcpp::ParameterValue& value) {
    rcl_interfaces::msg::ParameterDescriptor d;
    d.dynamic_typing = true;
    d.read_only = true;
    return declare_parameter(name, value, d);
  }
  void number(const std::string& name, double* v) {
    const rclcpp::ParameterValue p = get(name, rclcpp::ParameterValue(*v));
    if (p.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER) *v = static_cast<double>(p.get<int64_t>());
    else if (p.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE) *v = p.get<double>();
    else throw std::runtime_error("parameter " + name + " must be a number");
  }
  Pose mount(const std::string& name, std::vector<double> v) {
    const rclcpp::ParameterValue p = get(name, rclcpp::ParameterValue(v));
    if (p.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER_ARRAY) {
      const auto a = p.get<std::vector<int64_t>>();
      v.assign(a.begin(), a.end());
    } else {
      v = p.get<std::vector<double>>();
    }
    if (v.size() != 6) throw std::runtime_error("parameter " + name + " needs x, y, z [m], roll, pitch, yaw [deg]");
    return pose_of(v);
  }

  void read_parameters() {
    policy_ = declare_parameter<std::string>("policy", "");
    frame_ = declare_parameter<std::string>("frame", "map");
    body_frame_ = declare_parameter<std::string>("body_frame", "base_link");
    publish_tf_ = declare_parameter<bool>("publish_tf", true);
    number("rate", &rate_);
    cfg_.lidar.enabled = declare_parameter<bool>("lidar.enabled", true);
    cfg_.camera.enabled = declare_parameter<bool>("camera.enabled", true);
    const std::string format = declare_parameter<std::string>("lidar.format", "pointcloud2");
    if (format != "pointcloud2" && format != "livox") throw std::runtime_error("lidar.format must be pointcloud2 or livox");
    livox_format_ = format == "livox";
    registered_ = declare_parameter<bool>("lidar.registered", false);
    cfg_.lidar.mount = mount("lidar.mount", {0.161, 0.0, 0.123, 0.0, 13.0, 0.0});
    cfg_.camera.mount = mount("camera.mount", {0.345, 0.0, 0.03, 0.0, 10.0, 0.0});
    Eigen::Matrix3d optical;  // x right, y down, z forward -> x forward, y left, z up
    optical << 0, 0, 1, -1, 0, 0, 0, -1, 0;
    cfg_.camera.mount.q = cfg_.camera.mount.q * Eigen::Quaterniond(optical);
    use_imu_ = declare_parameter<bool>("imu.enabled", true);
    imu_rot_ = mount("imu.mount", {0.161, 0.0, 0.123, 0.0, 13.0, 0.0}).q;
    odom_mount_ = mount("odometry.mount", {0.162, 0.023, 0.078, 0.0, 13.0, 0.0});
    odom_mount_inv_ = inverse(odom_mount_);
    level_start_ = declare_parameter<bool>("odometry.starts_at_zero", true);
    number("odometry.latency", &latency_);
    cfg_.lidar.max_range = 6.5;
    cfg_.camera.min_range = 0.25;
    cfg_.camera.max_range = 3.5;
    number("lidar.min_range", &cfg_.lidar.min_range);
    number("lidar.max_range", &cfg_.lidar.max_range);
    number("lidar.timeout", &cfg_.lidar.timeout);
    number("lidar.view_up", &cfg_.map.view_up);
    number("camera.min_range", &cfg_.camera.min_range);
    number("camera.max_range", &cfg_.camera.max_range);
    number("camera.timeout", &cfg_.camera.timeout);
    number("v_max", &cfg_.v_max);
    number("v_side", &cfg_.v_side);
    number("v_unseen", &cfg_.v_unseen);
    number("yaw_rate_max", &cfg_.yaw_rate_max);
    number("accel", &cfg_.accel);
    number("accel_after", &cfg_.accel_after);
    number("inflation", &cfg_.inflation);
    number("goal_tolerance", &cfg_.goal_tolerance);
    number("slow_radius", &cfg_.slow_radius);
    number("slow_without_camera", &cfg_.slow_without_camera);
    number("patience", &cfg_.patience);
    number("map.h_min", &cfg_.map.h_min);
    number("map.h_max", &cfg_.map.h_max);
    number("map.top", &cfg_.map.top);
    number("map.forget", &cfg_.map.forget);
    number("floor.stand_height", &cfg_.floor.stand_height);
    number("tracker.range", &cfg_.tracker.range);
    number("tracker.lidar_min_height", &cfg_.tracker.min_height[kLidar]);
    number("tracker.accel", &cfg_.tracker.accel);
    number("shield.margin", &cfg_.shield.margin);
    number("shield.margin_moving", &cfg_.shield.margin_moving);
    cfg_.step_aside = declare_parameter<bool>("step_aside", cfg_.step_aside);
    number("shield.disc_radius", &cfg_.shield.disc_radius);
    number("shield.disc_offset", &cfg_.shield.disc_offset);
    number("shield.horizon", &cfg_.shield.horizon);
    number("shield.react", &cfg_.shield.react);
    number("shield.brake", &cfg_.shield.brake);
    number("shield.exit_time", &cfg_.shield.exit_time);
    number("shield.usual_speed", &cfg_.shield.usual_speed);
    number("shield.stand_time", &cfg_.shield.stand_time);
  }

  // ---- sensors
  void on_odometry(const Odometry& m) {
    const double stamp = seconds(m.header.stamp);
    if (latency_ >= 0.0) {
      if (std::abs(stamp - odom_stamp_) > 1.0) clock_error_ = 1e18;  // it was started again
      clock_error_ = std::min(clock_error_, now().seconds() - latency_ - stamp);
      odom_stamp_ = stamp;
    }
    const double t = stamp + clock_error_;
    const Pose o = pose_of(m.pose.pose);
    raw_.add(t, o);
    // An odometry that starts at zero is tilted like the sensor it belongs to. The body was level then.
    nav_->add_odometry(t, level_start_ ? odom_mount_ * o * odom_mount_inv_ : o * odom_mount_inv_);
    source_frame_ = m.header.frame_id;
    publish_odometry();
    while (!waiting_.empty() && seconds(waiting_.front()->header.stamp) + clock_error_ <= raw_.newest() + 0.005) {
      add_registered(*waiting_.front());
      waiting_.pop_front();
    }
  }

  void publish_odometry() {
    double t;
    Pose p;
    if (!nav_->pose(&t, &p) || (t > t_odom_pub_ && t < t_odom_pub_ + 0.0145)) return;
    t_odom_pub_ = t;
    Odometry m;
    m.header.stamp = rclcpp::Time(static_cast<int64_t>(t * 1e9));
    m.header.frame_id = frame_;
    m.child_frame_id = body_frame_;
    m.pose.pose.position.x = p.p.x(), m.pose.pose.position.y = p.p.y(), m.pose.pose.position.z = p.p.z();
    m.pose.pose.orientation.w = p.q.w(), m.pose.pose.orientation.x = p.q.x();
    m.pose.pose.orientation.y = p.q.y(), m.pose.pose.orientation.z = p.q.z();
    odom_pub_->publish(m);
    if (!publish_tf_) return;
    geometry_msgs::msg::TransformStamped f;
    f.header = m.header;
    f.child_frame_id = body_frame_;
    f.transform.translation.x = p.p.x(), f.transform.translation.y = p.p.y(), f.transform.translation.z = p.p.z();
    f.transform.rotation = m.pose.pose.orientation;
    tf_->sendTransform(f);
  }

  // Reads x, y, z and, if there is one, the time of each point. Returns the time of the first point.
  double read(const PointCloud2& m, std::vector<float>* xyz, std::vector<float>* offsets) {
    int at[3] = {-1, -1, -1}, time = -1;
    uint8_t type = 0;
    for (const PointField& f : m.fields) {
      if (f.name == "x" || f.name == "y" || f.name == "z") at[f.name[0] - 'x'] = static_cast<int>(f.offset);
      if (f.name == "timestamp" || f.name == "time" || f.name == "t" || f.name == "offset_time") {
        time = static_cast<int>(f.offset);
        type = f.datatype;
      }
    }
    if (at[0] < 0 || at[1] < 0 || at[2] < 0) return -1.0;
    const size_t n = static_cast<size_t>(m.width) * m.height;
    std::vector<double> when;
    xyz->resize(3 * n);
    if (time >= 0) when.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const uint8_t* p = &m.data[i * m.point_step];
      for (int k = 0; k < 3; ++k) std::memcpy(&(*xyz)[3 * i + k], p + at[k], 4);
      if (time < 0) continue;
      if (type == PointField::FLOAT64) {
        std::memcpy(&when[i], p + time, 8);
      } else if (type == PointField::FLOAT32) {
        float v;
        std::memcpy(&v, p + time, 4);
        when[i] = v;
      } else {
        uint32_t v;
        std::memcpy(&v, p + time, 4);
        when[i] = v;
      }
    }
    offsets->clear();
    if (when.empty()) return seconds(m.header.stamp);
    // Nanoseconds (Livox, Ouster) or seconds (Velodyne), since 1970 or since the start of the frame.
    const auto [lo, hi] = std::minmax_element(when.begin(), when.end());
    const double first = *lo, unit = *hi - first > 1e3 ? 1e-9 : 1.0;
    if ((*hi - first) * unit > 0.5) return seconds(m.header.stamp);
    offsets->resize(n);
    for (size_t i = 0; i < n; ++i) (*offsets)[i] = static_cast<float>((when[i] - first) * unit);
    return seconds(m.header.stamp);
  }

  void on_points(const PointCloud2::ConstSharedPtr& m) {
    if (registered_) {
      waiting_.push_back(m);
      if (waiting_.size() > 5) waiting_.pop_front();
      return;
    }
    const double t = read(*m, &xyz_, &offsets_);
    if (t < 0.0) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "the point cloud has no x, y, z");
      return;
    }
    last_lidar_ = t;
    nav_->add_lidar(t, xyz_.data(), offsets_.empty() ? nullptr : offsets_.data(), static_cast<int>(xyz_.size() / 3));
  }

  // Points in the frame of the odometry, for example /registered_scan or /cloud_registered. They go back into the frame of
  // the lidar, because the map must know where each ray began.
  void add_registered(const PointCloud2& m) {
    const double stamp = read(m, &xyz_, &offsets_), t = stamp + clock_error_;
    Pose o;
    if (stamp < 0.0 || !raw_.at(t, &o)) return;
    const Pose back = inverse(cfg_.lidar.mount) * odom_mount_ * inverse(o);
    const Eigen::Matrix3f R = back.q.toRotationMatrix().cast<float>();
    const Vec3f p = back.p.cast<float>();
    for (size_t i = 0; i + 2 < xyz_.size(); i += 3) {
      Eigen::Map<Vec3f> q(&xyz_[i]);
      q = (R * q + p).eval();
    }
    last_lidar_ = t;
    nav_->add_lidar(t, xyz_.data(), nullptr, static_cast<int>(xyz_.size() / 3));
  }

#ifdef HAVE_LIVOX
  void on_livox(const livox_ros_driver2::msg::CustomMsg& m) {
    const size_t n = m.points.size();
    xyz_.resize(3 * n);
    offsets_.resize(n);
    for (size_t i = 0; i < n; ++i) {
      xyz_[3 * i] = m.points[i].x, xyz_[3 * i + 1] = m.points[i].y, xyz_[3 * i + 2] = m.points[i].z;
      offsets_[i] = 1e-9f * static_cast<float>(m.points[i].offset_time);
    }
    last_lidar_ = seconds(m.header.stamp);
    nav_->add_lidar(last_lidar_, xyz_.data(), offsets_.data(), static_cast<int>(n));
  }
#endif

  void on_depth(const Image& m) {
    if (!info_ || info_->width != m.width || info_->height != m.height) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "no camera_info that fits the depth image");
      return;
    }
    const double t = seconds(m.header.stamp), fx = info_->k[0], fy = info_->k[4], cx = info_->k[2], cy = info_->k[5];
    const int w = static_cast<int>(m.width), h = static_cast<int>(m.height);
    if (m.encoding == "16UC1" || m.encoding == "mono16") {
      nav_->add_depth(t, reinterpret_cast<const uint16_t*>(m.data.data()), w, h, fx, fy, cx, cy);
    } else if (m.encoding == "32FC1") {
      nav_->add_depth(t, reinterpret_cast<const float*>(m.data.data()), w, h, fx, fy, cx, cy);
    } else {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "depth image: encoding %s is not supported", m.encoding.c_str());
      return;
    }
    last_camera_ = t;
  }

  // ---- commands
  // Goals and velocities come over different topics. If this node is late, one of each may be waiting, and it can get the
  // older one last. Without this check, the robot stood still, because a velocity from before the goal had cancelled the goal.
  static bool outdated(const std_msgs::msg::Header& h, double other) {
    const double t = seconds(h.stamp);
    return t > other - 1.0 && t < other;  // much older: from another clock
  }

  void on_goal(const std_msgs::msg::Header& h, const geometry_msgs::msg::Point& p) {
    if (outdated(h, drive_stamp_)) return;
    Vec3 g(p.x, p.y, p.z);
    if (level_start_ && !source_frame_.empty() && h.frame_id == source_frame_ && source_frame_ != frame_) {
      g = odom_mount_ * g;
    } else if (!h.frame_id.empty() && h.frame_id != frame_) {
      RCLCPP_ERROR(get_logger(), "goal in frame %s, but this node works in %s", h.frame_id.c_str(), frame_.c_str());
      return;
    }
    drive_.reset();
    const bool again = seconds(h.stamp) - goal_stamp_ < 1.0 && (g.head<2>() - goal_).norm() < cfg_.same_goal;
    goal_stamp_ = seconds(h.stamp);
    goal_ = g.head<2>();
    if (nav_->set_goal(goal_)) was_reached_ = false;
    if (!again) RCLCPP_INFO(get_logger(), "goal %.2f %.2f, %.1f m away", goal_.x(), goal_.y(), nav_->goal_distance());
  }

  void on_step() {
    const double t = now().seconds();
    if (drive_) {
      const double age = (now() - t_drive_).seconds();
      if (age < 0.0 || age > 0.3) drive_.reset();  // whoever drives must keep sending
    }
    const auto& v = drive_ ? drive_->twist : zero_;
    const auto aside = static_cast<Aside>(std::clamp(std::lround(v.angular.x), 0L, 2L));
    cmd_ = drive_ ? nav_->drive(t, v.linear.x, v.linear.y, v.angular.z, v.linear.z, aside) : nav_->step(t);
    TwistStamped m;
    m.header.stamp = now();
    m.header.frame_id = body_frame_;
    if (!stopped_) {
      m.twist.linear.x = cmd_.vx;
      m.twist.linear.y = cmd_.vy;
      m.twist.angular.z = cmd_.wz;
    }
    cmd_pub_->publish(m);
    std_msgs::msg::UInt8 s;
    s.data = static_cast<uint8_t>(cmd_.state);
    state_pub_->publish(s);
    if (cmd_.state == State::kReached && !was_reached_) {
      was_reached_ = true;
      PointStamped r;
      r.header.stamp = m.header.stamp;
      r.header.frame_id = frame_;
      r.point.x = goal_.x();
      r.point.y = goal_.y();
      reached_pub_->publish(r);
    }
    if (cmd_.state == State::kNoData) RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "no data: %s", ages(t).c_str());
    const Timing& c = nav_->timing();
    const double ms[6] = {c.lidar, c.camera, c.map, c.guide, c.policy, c.shield};
    for (int i = 0; i < 6; ++i) ms_[i] = std::max(ms_[i], ms[i]);
  }

  std::string ages(double t) const {
    double p = -1e18;
    Pose pose;
    char s[200];
    if (!nav_->pose(&p, &pose)) return "no odometry yet";
    std::snprintf(s, sizeof s, "age of the odometry %.2f s, lidar %.2f s, camera %.2f s", t - p, t - last_lidar_, t - last_camera_);
    return s;
  }

  // ---- for people
  void report() {
    static const char* names[] = {"idle", "active", "reached", "no data", "steps aside"};
    static const char* steps[] = {"lidar", "camera", "map", "guide", "policy", "shield"};
    diagnostic_msgs::msg::DiagnosticArray a;
    a.header.stamp = now();
    a.status.resize(1);
    auto& s = a.status[0];
    s.name = "navrl";
    s.message = names[static_cast<int>(cmd_.state)];
    s.level = cmd_.state == State::kNoData ? s.ERROR : (cfg_.camera.enabled && !cmd_.camera_ok) ? s.WARN : s.OK;
    const auto add = [&s](const std::string& k, const std::string& v) {
      diagnostic_msgs::msg::KeyValue x;
      x.key = k;
      x.value = v;
      s.values.push_back(x);
    };
    add("sensors", ages(now().seconds()));
    add("shield", cmd_.stuck ? "no safe velocity" : cmd_.shielded ? "has changed the velocity" : "passes");
    for (int i = 0; i < 6; ++i) {
      char v[32];
      std::snprintf(v, sizeof v, "%.2f", ms_[i]);
      add(std::string(steps[i]) + " [ms], longest of the last second", v);
      ms_[i] = 0.0;
    }
    diag_pub_->publish(a);
  }

  PointCloud2 cloud(const rclcpp::Time& stamp, const std::vector<std::string>& fields, const std::vector<float>& values) const {
    PointCloud2 m;
    m.header.stamp = stamp;
    m.header.frame_id = frame_;
    m.point_step = static_cast<uint32_t>(4 * fields.size());
    m.height = 1;
    m.width = static_cast<uint32_t>(values.size() / fields.size());
    m.row_step = m.point_step * m.width;
    m.is_dense = true;
    for (const std::string& name : fields) {
      PointField f;
      f.name = name;
      f.offset = static_cast<uint32_t>(4 * m.fields.size());
      f.datatype = PointField::FLOAT32;
      f.count = 1;
      m.fields.push_back(f);
    }
    m.data.resize(4 * values.size());
    if (!values.empty()) std::memcpy(m.data.data(), values.data(), m.data.size());
    return m;
  }

  // The points of the lidar for a route planner, in the same frame as navrl/odom. intensity: height above the floor.
  void publish_cloud() {
    nav_->keep_cloud(cloud_pub_->get_subscription_count() > 0);
    std::vector<float> v;
    for (const auto& p : nav_->cloud()) v.insert(v.end(), p.begin(), p.end());
    if (!v.empty()) cloud_pub_->publish(cloud(now(), {"x", "y", "z", "intensity"}, v));
  }

  void show() {
    publish_cloud();
    const auto stamp = now();
    if (map_pub_->get_subscription_count() > 0) {
      const FusionMap& map = nav_->map();
      std::vector<float> pts;
      const int n = map.size();
      const double res = map.config().res;
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          if (map.blocked_grid()[static_cast<size_t>(i) * n + j]) {
            pts.push_back(static_cast<float>(map.corner().x() + (i + 0.5) * res));
            pts.push_back(static_cast<float>(map.corner().y() + (j + 0.5) * res));
            pts.push_back(0.0f);
          }
      map_pub_->publish(cloud(stamp, {"x", "y", "z"}, pts));
    }
    if (path_pub_->get_subscription_count() > 0) {
      nav_msgs::msg::Path m;
      m.header.stamp = stamp;
      m.header.frame_id = frame_;
      for (const Vec2& q : nav_->guide().path) {
        PoseStamped p;
        p.header = m.header;
        p.pose.position.x = q.x();
        p.pose.position.y = q.y();
        m.poses.push_back(p);
      }
      path_pub_->publish(m);
    }
    if (marker_pub_->get_subscription_count() > 0) {
      visualization_msgs::msg::MarkerArray a;
      visualization_msgs::msg::Marker m;
      m.header.stamp = stamp;
      m.header.frame_id = frame_;
      m.action = m.DELETEALL;
      a.markers.push_back(m);
      m.action = m.ADD;
      for (const Track& k : nav_->moving(stamp.seconds())) {
        m.id = 2 * k.id;
        m.type = m.CYLINDER;
        m.pose.position.x = k.p.x(), m.pose.position.y = k.p.y(), m.pose.position.z = 0.5 * k.top;
        m.scale.x = m.scale.y = k.width, m.scale.z = k.top;
        m.color.r = 1.0f, m.color.g = 0.4f, m.color.b = 0.1f, m.color.a = 0.6f;
        a.markers.push_back(m);
        m.id = 2 * k.id + 1;
        m.type = m.ARROW;
        geometry_msgs::msg::Point p;
        p.x = k.p.x(), p.y = k.p.y(), p.z = 0.5;
        m.points = {p, p};
        m.points[1].x += k.v.x(), m.points[1].y += k.v.y();
        m.pose = geometry_msgs::msg::Pose();
        m.scale.x = 0.05, m.scale.y = m.scale.z = 0.1;
        a.markers.push_back(m);
        m.points.clear();
      }
      marker_pub_->publish(a);
    }
  }

  NavigatorConfig cfg_;
  std::unique_ptr<Navigator> nav_;
  std::string policy_, frame_, body_frame_, source_frame_;
  bool publish_tf_ = true, livox_format_ = false, registered_ = false, use_imu_ = true, level_start_ = true;
  double rate_ = 25.0;
  Pose odom_mount_, odom_mount_inv_;
  Eigen::Quaterniond imu_rot_;
  PoseBuffer raw_;  // the odometry as it comes
  std::deque<PointCloud2::ConstSharedPtr> waiting_;
  std::vector<float> xyz_, offsets_;
  CameraInfo::ConstSharedPtr info_;
  double last_lidar_ = -1e18, last_camera_ = -1e18, t_odom_pub_ = -1e18;

  TwistStamped::ConstSharedPtr drive_;
  const geometry_msgs::msg::Twist zero_;
  rclcpp::Time t_drive_;
  double drive_stamp_ = 0.0, goal_stamp_ = 0.0;  // of the last velocity and of the last goal
  // For an odometry whose clock is not ours. The time from a measurement to the arrival of its pose is `latency_` at least.
  // The quickest pose so far tells what to add to the stamps.
  double latency_ = -1.0, clock_error_ = 0.0, odom_stamp_ = 0.0;
  Vec2 goal_ = Vec2::Zero();
  bool stopped_ = false, was_reached_ = false;
  Command cmd_;
  double ms_[6] = {};

  std::vector<rclcpp::SubscriptionBase::SharedPtr> subs_;
  std::vector<rclcpp::TimerBase::SharedPtr> timers_;
  rclcpp::Publisher<TwistStamped>::SharedPtr cmd_pub_;
  rclcpp::Publisher<Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr state_pub_;
  rclcpp::Publisher<PointStamped>::SharedPtr reached_pub_;
  rclcpp::Publisher<PointCloud2>::SharedPtr map_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<PointCloud2>::SharedPtr cloud_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_pub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<NavrlNode>());
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("navrl"), "%s", e.what());
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
