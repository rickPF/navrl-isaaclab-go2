// Between ROS topics and the sport service of the Go2.
//
//   cmd_vel (TwistStamped)      -> Move, and StopMove when it becomes zero or stops coming
//   posture (String)            -> "lie": StandDown, "stand": StandUp, then BalanceStand
//   lf/lowstate (unitree_go)    -> battery (BatteryState), with the information whether it is charging
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>

#include <geometry_msgs/msg/twist_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/battery_state.hpp>
#include <std_msgs/msg/string.hpp>
#include <unitree_api/msg/request.hpp>
#include <unitree_go/msg/low_state.hpp>

using geometry_msgs::msg::TwistStamped;
using sensor_msgs::msg::BatteryState;

class Go2Bridge : public rclcpp::Node {
  enum Api : int64_t { kBalanceStand = 1002, kStopMove = 1003, kStandUp = 1004, kStandDown = 1005, kMove = 1008 };
  enum class Posture { kWalk, kLie, kGetUp };

 public:
  Go2Bridge() : Node("go2_bridge") {
    timeout_ = declare_parameter<double>("timeout", 0.3);
    get_up_time_ = declare_parameter<double>("get_up_time", 1.5);
    limit_ = {declare_parameter<double>("limit.forward", 1.2), declare_parameter<double>("limit.side", 0.8), declare_parameter<double>("limit.turn", 1.5)};
    charging_current_ = declare_parameter<double>("charging_current", 0.3);
    request_ = create_publisher<unitree_api::msg::Request>("/api/sport/request", 10);
    battery_ = create_publisher<BatteryState>("battery", 5);
    cmd_sub_ = create_subscription<TwistStamped>("cmd_vel", 5, [this](TwistStamped::ConstSharedPtr m) {
      cmd_ = m->twist;
      t_cmd_ = now();
    });
    posture_sub_ = create_subscription<std_msgs::msg::String>("posture", 5, [this](std_msgs::msg::String::ConstSharedPtr m) { on_posture(m->data); });
    low_sub_ = create_subscription<unitree_go::msg::LowState>("lf/lowstate", rclcpp::QoS(1).best_effort(), [this](unitree_go::msg::LowState::ConstSharedPtr m) { on_low(*m); });
    t_cmd_ = t_posture_ = t_battery_ = now();
    timer_ = rclcpp::create_timer(this, get_clock(), rclcpp::Duration::from_seconds(0.02), [this] { step(); });
  }

 private:
  void send(Api id, const std::string& parameter = "") {
    unitree_api::msg::Request r;
    r.header.identity.api_id = id;
    r.parameter = parameter;
    request_->publish(r);
  }

  void on_posture(const std::string& p) {
    if (p == "lie" && posture_ != Posture::kLie) {
      send(kStopMove);
      send(kStandDown);
      posture_ = Posture::kLie;
    } else if (p == "stand" && posture_ != Posture::kGetUp) {  // also right after the start, when it may be lying
      send(kStandUp);
      posture_ = Posture::kGetUp;
      t_posture_ = now();
    } else if (p != "lie" && p != "stand") {
      RCLCPP_ERROR(get_logger(), "posture must be lie or stand, not %s", p.c_str());
    }
  }

  void step() {
    if (posture_ == Posture::kLie) return;
    if (posture_ == Posture::kGetUp) {
      if ((now() - t_posture_).seconds() < get_up_time_) return;
      send(kBalanceStand);  // unlocks the joints: the robot can walk again
      posture_ = Posture::kWalk;
      stops_ = 0;
      return;
    }
    const double age = (now() - t_cmd_).seconds();
    const bool fresh = age >= 0.0 && age < timeout_;  // a clock that was set back counts as old
    const double v[3] = {cmd_.linear.x, cmd_.linear.y, cmd_.angular.z};
    const bool good = std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
    if (fresh && good && std::abs(v[0]) + std::abs(v[1]) + std::abs(v[2]) > 1e-3) {
      char s[96];
      std::snprintf(s, sizeof s, "{\"x\":%.3f,\"y\":%.3f,\"z\":%.3f}", clip(v[0], limit_[0]), clip(v[1], limit_[1]), clip(v[2], limit_[2]));
      send(kMove, s);
      stops_ = 0;
    } else if (stops_ < 3) {  // more than once, in case a message is lost
      send(kStopMove);
      ++stops_;
    }
  }

  static double clip(double v, double top) { return std::min(top, std::max(-top, v)); }

  void on_low(const unitree_go::msg::LowState& m) {
    if ((now() - t_battery_).seconds() < 0.5 && (now() - t_battery_).seconds() >= 0.0) return;
    t_battery_ = now();
    BatteryState b;
    b.header.stamp = now();
    b.voltage = m.power_v;
    b.current = 0.001f * static_cast<float>(m.bms_state.current);
    b.percentage = 0.01f * static_cast<float>(m.bms_state.soc);
    b.present = true;
    b.power_supply_technology = BatteryState::POWER_SUPPLY_TECHNOLOGY_LION;
    b.power_supply_status = b.percentage > 0.995f ? BatteryState::POWER_SUPPLY_STATUS_FULL
                            : b.current > charging_current_ ? BatteryState::POWER_SUPPLY_STATUS_CHARGING
                                                            : BatteryState::POWER_SUPPLY_STATUS_DISCHARGING;
    battery_->publish(b);
  }

  double timeout_, get_up_time_, charging_current_;
  std::array<double, 3> limit_;
  geometry_msgs::msg::Twist cmd_;
  rclcpp::Time t_cmd_, t_posture_, t_battery_;
  Posture posture_ = Posture::kWalk;
  int stops_ = 3;
  rclcpp::Publisher<unitree_api::msg::Request>::SharedPtr request_;
  rclcpp::Publisher<BatteryState>::SharedPtr battery_;
  rclcpp::Subscription<TwistStamped>::SharedPtr cmd_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr posture_sub_;
  rclcpp::Subscription<unitree_go::msg::LowState>::SharedPtr low_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<Go2Bridge>());
  rclcpp::shutdown();
  return 0;
}
