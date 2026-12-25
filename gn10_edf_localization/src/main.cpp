#include <memory>
#include <rclcpp/rclcpp.hpp>

#include "gn10_edf_localization/localization_node.hpp"

int main(int argc, char const* argv[])
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<gn10::edf_localization::LocalizationNode>();
    rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 2);
    exec.add_node(node);
    exec.spin();
    rclcpp::shutdown();
    return 0;
}
