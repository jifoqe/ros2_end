// 影像處理arcuo marker
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "cv_bridge/cv_bridge.h"
#include <opencv2/opencv.hpp>
#include <opencv2/aruco.hpp>
#include <std_msgs/msg/string.hpp>
#include <map>
#include <cmath>
#include <array>

class ArucoCameraNode : public rclcpp::Node
{
public:
  ArucoCameraNode()
  : Node("aruco_camera_node"),
    origin_set_(false),
    origin_id_(0),
    x_axis_id_(11),
    calibration_count_(0)
  {
    last_position_publish_time_ = this->now();
    subscription_ = this->create_subscription<sensor_msgs::msg::Image>(
      "/image_raw", 10,
      std::bind(&ArucoCameraNode::image_callback, this, std::placeholders::_1));

    publisher_ = this->create_publisher<sensor_msgs::msg::Image>("/camera_image", 10);
    gray_publisher_ = this->create_publisher<sensor_msgs::msg::Image>("/camera_image_gray", 10);
    
    // auto qos = rclcpp::QoS(rclcpp::KeepLast(1));
    // qos.best_effort();
    // qos.durability_volatile();
    // position_publisher_ = this->create_publisher<std_msgs::msg::String>("/web_position_data", qos);

    position_publisher_ = this->create_publisher<std_msgs::msg::String>("/web_position_data", 10);
    aruco_dict_ = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);

    camera_matrix_ = (cv::Mat1d(3,3) <<
      631.795158, 0.0, 351.233396,
      0.0, 631.033112, 248.646594,
      0.0, 0.0, 1.0);

    dist_coeffs_ = (cv::Mat1d(1,5) <<
      0.033686,
      -0.132685,
      0.003571,
      0.006269,
      0.000000);

    marker_length_ = 0.096; // meters

    // Marker 0 = 原點
    origin_id_ = 0;

    // Marker 11 = X軸方向
    x_axis_id_ = 11;

    // Marker 0 到 Marker 11 的實際距離
    // 例如100cm = 1.0
    origin_to_x_distance_ = 0.332;

    // 座標系建立時收集的影像數量
    calibration_frames_ = 30;

    // 低通濾波參數
    alpha_ = 0.1;
    yaw_alpha_ = 0.1;
  }

private:
  //旋轉矩陣
  cv::Mat T_inv(const cv::Mat &R, const cv::Mat &t)
  {
    cv::Mat R_inv = R.t();
    cv::Mat t_inv = -R_inv * t;

    cv::Mat T = cv::Mat::eye(4,4,CV_64F);
    R_inv.copyTo(T(cv::Rect(0,0,3,3)));
    t_inv.copyTo(T(cv::Rect(3,0,1,3)));
    return T;
  }

  //從 rvec 和 tvec 轉換成 4x4 的變換矩陣
  cv::Mat T_from_rvec_tvec(const cv::Vec3d &rvec, const cv::Vec3d &tvec)
  {
    cv::Mat R;
    cv::Rodrigues(rvec, R);

    cv::Mat t = (cv::Mat1d(3,1) << tvec[0], tvec[1], tvec[2]);

    cv::Mat T = cv::Mat::eye(4,4,CV_64F);
    R.copyTo(T(cv::Rect(0,0,3,3)));
    t.copyTo(T(cv::Rect(3,0,1,3)));
    return T;
  }

  void image_callback(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    try {
      cv::Mat frame = cv_bridge::toCvCopy(msg, "bgr8")->image;
      cv::Mat gray;
      cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

      std::vector<int> ids;
      std::vector<std::vector<cv::Point2f>> corners;
      cv::aruco::detectMarkers(frame, aruco_dict_, corners, ids);//找到aruco marker

      if (ids.empty()) return;

      cv::aruco::drawDetectedMarkers(frame, corners, ids);//畫到frame上匡

      //算出3d位置
      std::vector<cv::Vec3d> rvecs, tvecs;
      cv::aruco::estimatePoseSingleMarkers(
        corners, marker_length_, camera_matrix_, dist_coeffs_, rvecs, tvecs);

      std::map<int, cv::Mat> T_cam_marker;

      //畫出xyz軸
      for (size_t i = 0; i < ids.size(); i++) {
        cv::aruco::drawAxis(frame, camera_matrix_, dist_coeffs_,rvecs[i], tvecs[i], 0.05);
        T_cam_marker[ids[i]] = T_from_rvec_tvec(rvecs[i], tvecs[i]);
      }

      // -----------------------------
      // Marker 0 和 Marker 11 建立笛卡兒座標
      // -----------------------------
      if (!origin_set_) {
        if (T_cam_marker.count(origin_id_) == 0 ||
            T_cam_marker.count(x_axis_id_) == 0) {

          RCLCPP_WARN_THROTTLE(
            this->get_logger(),
            *this->get_clock(),
            2000,
            "等待 Marker 0 和 Marker 11..."
          );

          return;
        }

        cv::Mat t0 = T_cam_marker[origin_id_](cv::Rect(3,0,1,3));
        cv::Mat t11 = T_cam_marker[x_axis_id_](cv::Rect(3,0,1,3));

        double t0_x = t0.at<double>(0,0);
        double t0_y = t0.at<double>(1,0);

        double t11_x = t11.at<double>(0,0);
        double t11_y = t11.at<double>(1,0);

        //累加Marker 0的位置
        calibration_origin_x_ += t0_x;
        calibration_origin_y_ += t0_y;

        //累加Marker 11的位置
        calibration_x_axis_x_ += t11_x;
        calibration_x_axis_y_ += t11_y;

        calibration_count_++;

        RCLCPP_INFO_THROTTLE(
          this->get_logger(),
          *this->get_clock(),
          500,
          "建立座標系中... %d / %d",
          calibration_count_,
          calibration_frames_
        );

        //還沒收集足夠資料
        if (calibration_count_ < calibration_frames_) {
          return;
        }

        // -----------------------------
        // 計算30幀平均位置
        // -----------------------------
        origin_camera_x_ =
          calibration_origin_x_ / calibration_count_;

        origin_camera_y_ =
          calibration_origin_y_ / calibration_count_;

        double x_axis_camera_x =
          calibration_x_axis_x_ / calibration_count_;

        double x_axis_camera_y =
          calibration_x_axis_y_ / calibration_count_;

        // -----------------------------
        // 計算Marker 0 -> Marker 11
        // -----------------------------
        double dx =
          x_axis_camera_x - origin_camera_x_;

        double dy =
          x_axis_camera_y - origin_camera_y_;

        //計算平均後的0到11距離
        double detected_distance =
          std::sqrt(dx * dx + dy * dy);

        if (detected_distance < 0.001) {
          RCLCPP_WARN(this->get_logger(),
                      "Marker 0 和 Marker 11 距離太近，無法建立座標");
          calibration_count_ = 0;
          calibration_origin_x_ = 0.0;
          calibration_origin_y_ = 0.0;
          calibration_x_axis_x_ = 0.0;
          calibration_x_axis_y_ = 0.0;
          return;
        }

        // -----------------------------
        // 計算世界座標X軸方向
        // -----------------------------
        world_x_axis_angle_ =
          std::atan2(dy, dx);

        // -----------------------------
        // 使用實際距離進行比例校正
        // -----------------------------
        scale_ =
          origin_to_x_distance_ / detected_distance;

        origin_set_ = true;

        RCLCPP_INFO(
          this->get_logger(),
          "World Coordinate System建立完成"
        );

        RCLCPP_INFO(
          this->get_logger(),
          "使用 %d 幀平均建立座標系",
          calibration_count_
        );

        RCLCPP_INFO(
          this->get_logger(),
          "Marker 0 = Origin"
        );

        RCLCPP_INFO(
          this->get_logger(),
          "Marker 11 = X Axis"
        );

        RCLCPP_INFO(
          this->get_logger(),
          "0 -> 11 Real Distance = %.2f cm",
          origin_to_x_distance_ * 100.0
        );

        RCLCPP_INFO(
          this->get_logger(),
          "0 -> 11 Detected Distance = %.2f cm",
          detected_distance * 100.0
        );

        RCLCPP_INFO(
          this->get_logger(),
          "Scale = %.4f",
          scale_
        );

        RCLCPP_INFO(
          this->get_logger(),
          "X Axis Angle = %.2f deg",
          world_x_axis_angle_ * 180.0 / CV_PI
        );
      }

      // -----------------------------
      // 計算所有Marker的世界座標
      // -----------------------------
      for (auto &p : T_cam_marker)
      {
          int id = p.first;

          cv::Mat t = p.second(cv::Rect(3,0,1,3));

          // ===============================
          // 1. 取得Marker相對於Marker 0的位置
          // ===============================
          double dx =
            t.at<double>(0,0) - origin_camera_x_;

          double dy =
            t.at<double>(1,0) - origin_camera_y_;

          // ===============================
          // 2. 使用0 -> 11建立笛卡兒座標
          // ===============================
          double cos_theta =
            std::cos(world_x_axis_angle_);

          double sin_theta =
            std::sin(world_x_axis_angle_);

          double x_world =
            cos_theta * dx + sin_theta * dy;

          double y_world =
            -sin_theta * dx + cos_theta * dy;

          // ===============================
          // 3. 使用0 -> 11實際距離校正比例
          // ===============================
          x_world =
            x_world * scale_;

          y_world =
            y_world * scale_;

          // ===============================
          // 4. meter → cm
          // ===============================
          double x_now =
            x_world * 100.0;

          double y_now =
            y_world * 100.0;

          // ===============================
          // 5. 計算世界座標中的Yaw
          // ===============================
          cv::Mat R =
            p.second(cv::Rect(0,0,3,3));

          double yaw_camera =
            atan2(
              R.at<double>(1,0),
              R.at<double>(0,0));

          double yaw_world =
            yaw_camera - world_x_axis_angle_;

          double yaw_now =
            yaw_world * 180.0 / CV_PI;

          //限制Yaw在-180~180
          while (yaw_now > 180.0)
            yaw_now -= 360.0;

          while (yaw_now < -180.0)
            yaw_now += 360.0;

          // ===============================
          // 6. 初始化
          // ===============================
          if (x_prev_.find(id) == x_prev_.end())
          {
              x_prev_[id] = x_now;
              y_prev_[id] = y_now;
              yaw_prev_[id] = yaw_now;
          }

          // ===============================
          // 7. 防止座標突然跳動
          // ===============================
          // if (std::abs(x_now - x_prev_[id]) > 1.0)
          //   x_now = x_prev_[id];

          // if (std::abs(y_now - y_prev_[id]) > 1.0)
          //   y_now = y_prev_[id];

          double yaw_difference =
            yaw_now - yaw_prev_[id];

          if (yaw_difference > 180.0)
            yaw_difference -= 360.0;

          if (yaw_difference < -180.0)
            yaw_difference += 360.0;

          // if (std::abs(yaw_difference) > 20.0)
          //   yaw_now = yaw_prev_[id];


          // ===============================
          // 8. 低通濾波
          // ===============================
          // double x_cm =
          //   alpha_ * x_now +
          //   (1 - alpha_) * x_prev_[id];

          // double y_cm =
          //   alpha_ * y_now +
          //   (1 - alpha_) * y_prev_[id];

          // double yaw_deg =
          //   yaw_alpha_ * yaw_now +
          //   (1 - yaw_alpha_) * yaw_prev_[id];

          double x_cm = x_now;
          double y_cm = y_now;
          double yaw_deg = yaw_now;

          //更新歷史值
          x_prev_[id] = x_cm;
          y_prev_[id] = y_cm;
          yaw_prev_[id] = yaw_deg;

          //統計30比資料

          // ===============================
          // 9. 印出Car 2
          // ===============================
          if (id == 1 || id == 2 || id == 3 || id == 4)
          {
            yaw_deg = -1 * yaw_deg;
          }
          latest_position_[id] = {x_cm, y_cm, yaw_deg};

          // if (id == 1)
          // {
          //   RCLCPP_INFO(this->get_logger(),
          //               "Car %d: x=%.2f cm, y=%.2f cm, yaw=%.2f deg",
          //               id, x_cm, y_cm, yaw_deg);
          // }

          // ===============================
          // 10. 發布ROS2訊息
          // ===============================
          // std_msgs::msg::String msg_out;
          // char buf[128];
          // std::snprintf(buf, sizeof(buf), "%d,%.2f,%.2f,%.2f",
          //               id, x_cm, y_cm, yaw_deg);

          // msg_out.data = std::string(buf);
          // position_publisher_->publish(msg_out);


          rclcpp::Time now = this->now();
          if ((now - last_position_publish_time_).seconds() >= 0.5)
          {
              for (auto &p : latest_position_)
              {
                  int id = p.first;

                  double x_cm = p.second[0];
                  double y_cm = p.second[1];
                  double yaw_deg = p.second[2];

                  std_msgs::msg::String msg_out;
                  char buf[128];

                  std::snprintf(
                      buf,
                      sizeof(buf),
                      "%d,%.2f,%.2f,%.2f",
                      id, x_cm, y_cm, yaw_deg
                  );

                  msg_out.data = std::string(buf);

                  position_publisher_->publish(msg_out);

                  if(id == 4 || id == 3 || id == 2 || id == 1){
                    RCLCPP_INFO(
                        this->get_logger(),
                        "發布 %d: x=%.2f cm, y=%.2f cm, yaw=%.2f deg",
                        id, x_cm, y_cm, yaw_deg
                    );
                  }
                 
              }

              last_position_publish_time_ = now;
          }

          
      }

      cv::imshow("Camera", frame);
      cv::imshow("Gray", gray);
      cv::waitKey(1);

      publisher_->publish(*cv_bridge::CvImage(msg->header,"bgr8",frame).toImageMsg());
      gray_publisher_->publish(*cv_bridge::CvImage(msg->header,"mono8",gray).toImageMsg());

    }
    catch (cv_bridge::Exception &e) {
      RCLCPP_ERROR(this->get_logger(), "%s", e.what());
    }
  }

private:
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr subscription_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr publisher_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr gray_publisher_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr position_publisher_;
  rclcpp::Time last_position_publish_time_;
  std::map<int, std::array<double, 3>> latest_position_;

  cv::Ptr<cv::aruco::Dictionary> aruco_dict_;
  cv::Mat camera_matrix_;
  cv::Mat dist_coeffs_;
  double marker_length_;

  int origin_id_;
  int x_axis_id_;
  bool origin_set_;

  //Marker 0在Camera座標的位置
  double origin_camera_x_;
  double origin_camera_y_;

  //Marker 11在Camera座標的位置累加
  double calibration_origin_x_ = 0.0;
  double calibration_origin_y_ = 0.0;
  double calibration_x_axis_x_ = 0.0;
  double calibration_x_axis_y_ = 0.0;

  //座標系建立使用的影像數量
  int calibration_count_;
  int calibration_frames_;

  //世界X軸角度
  double world_x_axis_angle_;

  //Marker 0到Marker 11的實際距離
  double origin_to_x_distance_;

  //Marker 0到Marker 11的比例校正
  double scale_;

  //低通濾波
  std::map<int, double> x_prev_;
  std::map<int, double> y_prev_;
  std::map<int, double> yaw_prev_;

  //穩定抓取的參數
  std::map<int, std::pair<int, double>> history_x; //position_[2] = {10.5, 20.3};
  std::map<int, std::pair<int, double>> history_y;
  std::map<int, std::pair<int, double>> history_yaw;

  double alpha_;
  double yaw_alpha_;
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<ArucoCameraNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}