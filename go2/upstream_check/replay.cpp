// Feeds recorded sensor data to NavRL's map_manager and writes what its map contains around the robot.
//
//   replay IN OUT lidar|camera|both --ros-args --params-file params.yaml
//
// IN (see record.py): records of a type byte, a double time and the data. OUT: for each query, 80 x 80 bytes.
#include <cv_bridge/cv_bridge.h>
#include <map_manager/occupancyMap.h>

#include <cstdio>
#include <fstream>
#include <string>

class Map : public mapManager::occMap {
 public:
  Map() { initMap(); }
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  std::ifstream in(argv[1], std::ios::binary);
  std::ofstream out(argv[2], std::ios::binary);
  const std::string use = argv[3];
  std::streambuf* saved = std::cout.rdbuf(nullptr);
  auto map = std::make_shared<Map>();
  std::cout.rdbuf(saved);
  auto odom = std::make_shared<nav_msgs::msg::Odometry>();
  const auto read = [&](auto* p, size_t n) { in.read(reinterpret_cast<char*>(p), n * sizeof(*p)); };
  char type;
  double t, next = 0.0;
  while (in.get(type)) {
    read(&t, 1);
    if (t >= next) {  // the map is updated by a timer of 50 ms
      map->updateOccupancyCB();
      next = t + 0.05;
    }
    double pose[7];
    int n[2];
    if (type == 'Q') {
      double c[2];
      read(c, 2);
      std::vector<char> g(6400);
      for (int i = 0; i < 80; ++i)
        for (int j = 0; j < 80; ++j)
          for (double z = 0.15; z < 0.6; z += 0.1)
            if (map->isOccupied(Eigen::Vector3d(c[0] + 0.1 * i + 0.05, c[1] + 0.1 * j + 0.05, z))) g[80 * i + j] = 1;
      out.write(g.data(), g.size());
      continue;
    }
    read(pose, 7);  // of the time of the data: the ROS node pairs the messages by their time stamps
    auto& p = odom->pose.pose;
    p.position.x = pose[0]; p.position.y = pose[1]; p.position.z = pose[2];
    p.orientation.w = pose[3]; p.orientation.x = pose[4]; p.orientation.y = pose[5]; p.orientation.z = pose[6];
    read(n, 2);
    if (type == 'L') {
      std::vector<float> x(3 * n[0]);
      read(x.data(), x.size());
      if (use == "camera") continue;
      pcl::PointCloud<pcl::PointXYZ> cloud;
      for (int i = 0; i < n[0]; ++i) cloud.push_back(pcl::PointXYZ(x[3 * i], x[3 * i + 1], x[3 * i + 2]));
      auto msg = std::make_shared<sensor_msgs::msg::PointCloud2>();
      pcl::toROSMsg(cloud, *msg);
      map->pointcloudOdomCB(msg, std::make_shared<nav_msgs::msg::Odometry>(*odom));
    } else {
      cv::Mat img(n[1], n[0], CV_16UC1);
      read(img.ptr<uint16_t>(0), n[0] * n[1]);
      if (use == "lidar") continue;
      map->depthOdomCB(cv_bridge::CvImage(std_msgs::msg::Header(), "16UC1", img).toImageMsg(),
                       std::make_shared<nav_msgs::msg::Odometry>(*odom));
    }
  }
  rclcpp::shutdown();
  return 0;
}
