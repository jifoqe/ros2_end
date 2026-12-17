#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

class PositionPublisher : public rclcpp::Node
{
public:
    PositionPublisher()
        : Node("test_position_publisher"),
          x_(10.0),
          y_(20.0),
          yaw_(45.0)
    {
        // Queue depth = 1
        publisher_ = this->create_publisher<std_msgs::msg::String>(
            "/web_position_data", 1);

        // auto qos = rclcpp::QoS(rclcpp::KeepLast(1));
        // qos.best_effort();
        // qos.durability_volatile();

        // publisher_ = this->create_publisher<std_msgs::msg::String>(
        //     "/web_position_data",
        //     qos
        // );

        // 30 Hz 
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(100),
            std::bind(&PositionPublisher::publish_position, this));

        RCLCPP_INFO(this->get_logger(), "Position publisher started");
    }

private:
    void publish_position()
    {
        auto msg = std_msgs::msg::String();

        char buf[100];

        snprintf(
            buf,
            sizeof(buf),
            "1,%.2f,%.2f,%.2f",
            x_,
            y_,
            yaw_
        );

        msg.data = buf;

        publisher_->publish(msg);

        RCLCPP_INFO(
            this->get_logger(),
            "發送: %s",
            msg.data.c_str()
        );

        // 每次增加 1
        x_ += 1.0;
        y_ += 1.0;
        yaw_ += 1.0;
    }

    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher_;
    rclcpp::TimerBase::SharedPtr timer_;

    double x_;
    double y_;
    double yaw_;
};


int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);

    auto node = std::make_shared<PositionPublisher>();

    rclcpp::spin(node);

    rclcpp::shutdown();

    return 0;
}