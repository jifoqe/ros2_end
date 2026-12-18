#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"
#include <nlohmann/json.hpp>
// #include "rclcpp/qos.hpp"
#include <algorithm>
#include <vector>
#include <nlohmann/json.hpp>

using json = nlohmann::json;
using std::placeholders::_1;

class ESP32Subscriber : public rclcpp::Node
{
public:
    ESP32Subscriber() : Node("micro_ros_receiver")
    {
        auto qos = rclcpp::QoS(rclcpp::KeepLast(10))
        .reliable()
        .transient_local();
        // ===== Subscriber =====
        esp32_subscription_3 = this->create_subscription<std_msgs::msg::String>(
            "esp32_topic",
            10,
            std::bind(&ESP32Subscriber::topic_esp32_data_3, this, _1)
        );

        // ===== Publisher =====
        move_pub_ = this->create_publisher<std_msgs::msg::String>("/move_data", 10);
        web_output_pub_ = this->create_publisher<std_msgs::msg::String>("/web_output", 10);
        // publisher_ = this->create_publisher<std_msgs::msg::String>("/web_input", 10);
        publisher_ = this->create_publisher<std_msgs::msg::String>("/web_input", qos);
    }

private:
    // ===== ESP32 callback =====
    void topic_esp32_data_3(const std_msgs::msg::String::SharedPtr msg)
    {
        char command[64];
        int index = 0;
        int number = 0;
        int battery = 0;
        int status = 0;
        RCLCPP_INFO(this->get_logger(), "ESP32: '%s'", msg->data.c_str());
        

        sscanf(msg->data.c_str(), "%d,%d,%s", &index, &number, command);
        RCLCPP_INFO(this->get_logger(),"index=%d,number=%d, command=%s",index, number, command);
        if (command[0] == '(') {
            if (sscanf(command, "(%d,%d)", &status, &battery) == 2) {
                publish_web_output(index, std::to_string(status) + "," + std::to_string(battery));
                // 車號/狀態/電量
            }
            return;   // 狀態訊息到這裡就結束，不要往下觸發同步移動
        }

        // publish_web_output(index, battery);

        if(index == 1 && strcmp(command, "accident") == 0){
            json control_main_data = {
                {"mode", 1},
                {"direction", 7},
                {"speed", 50},
                {"cars", {1, 2, 3, 4}},
                {"test_param", 0},
                {"start_time", 0},
                {"long", 50},
                {"width", 50}
            };
            std_msgs::msg::String msg;
            msg.data = control_main_data.dump();
            publisher_->publish(msg);
            RCLCPP_INFO(this->get_logger(),"Publish /web_input: %s", msg.data.c_str());
        }

        if(index == 1 && strcmp(command, "base_move_ok") == 0){
            state[index-1] = number;
        }else if(index == 2 && strcmp(command, "base_move_ok") == 0){
            state[index-1] = number;
        }else if(index == 3 && strcmp(command, "base_move_ok") == 0){
            state[index-1] = number;
        }else if(index == 4 && strcmp(command, "base_move_ok") == 0){
            state[index-1] = number;
        }

        int min_number = std::min({state[0],state[2],state[3]}); //這邊要記得改
        // int min_number = std::min({state[0], state[1], state[2]}); //這邊要記得改
        // int min_number = std::min({state[0], state[2]}); //這邊要記得改

        // if(number>min_number){
        //     return;
        // }sss

        if(index == 1 && strcmp(command, "end") == 0){
            state[index-1] = -1;
        }else if(index == 2 && strcmp(command, "end") == 0){
            state[index-1] = -1;
        }else if(index == 3 && strcmp(command, "end") == 0){
            state[index-1] = -1;
        }else if(index == 4 && strcmp(command, "end") == 0){
            state[index-1] = -1;
        }

        // state[2] == state[3] && state[2] != -1 && state[3] != -1 邏輯不對
        // number == min_number
        if(number == min_number){
            std_msgs::msg::String good;
            auto now = this->now();
            double start_time = now.seconds() + 0.2;
            good.data = std::to_string(min_number) + "," + std::to_string(start_time);
            
            // 瘋狂傳遞資料
            // RCLCPP_INFO(this->get_logger(),"index %d, 同步移動，開始時間 %.3f",index,start_time);
            rclcpp::sleep_for(std::chrono::milliseconds(100));
            move_pub_->publish(good);
        }else{
            // RCLCPP_INFO(this->get_logger(),"min_number %d  number %d",min_number, number);
        }
        
        // else if(strcmp(command, "base_move_ok") == 0){
        //     std_msgs::msg::String good;
        //     good.data = std::to_string(min_number);
            
        //     RCLCPP_INFO(this->get_logger(),"最慢的要跟上");
        //     for (int i = 0; i < 100; i++){
        //         move_pub_->publish(good);
        //         rclcpp::sleep_for(std::chrono::milliseconds(20)); // 間隔20ms
        //     }
        // }
    }

    // ===== publish function =====
    void publish_web_output(int index, const std::string &data)
    {
        std_msgs::msg::String msg;
        // msg.data = data;
        msg.data = std::to_string(index) + "," + data;
        RCLCPP_INFO(this->get_logger(), "%d send to web: '%s'",index, msg.data.c_str());
        web_output_pub_->publish(msg);
    }

    void total_move_check(){
        if(state[0] == 1 && state[1] == 1 && state[2] == 1 && state[3] == 1){
            RCLCPP_INFO(this->get_logger(), "所有動作完成，開始下一步");
            std_msgs::msg::String msg;
            msg.data = "1";
            move_pub_->publish(msg);
        }
    }

    // ===== Subscriber =====
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr esp32_subscription_3;

    // ===== Publisher =====
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr move_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr web_output_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher_;
    int state[4] = {-1, -1, -1, -1}; // -1未完成, 1完成

    // struct ControlMainData {
    //     int mode = 0;
    //     std::vector<int> direction;
    //     int speed = 50;
    //     std::vector<int> cars;
    //     int test_param = 0;
    //     int start_time = 0;
    //     int long_value = 50;
    //     int width = 50;
    // };
    // int min_number = 0;
};

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ESP32Subscriber>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}