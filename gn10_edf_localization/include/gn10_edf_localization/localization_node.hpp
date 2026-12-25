#pragma once
#pragma once

#include <tf2/LinearMath/Transform.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include <array>
#include <cstdint>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <string>
#include <vector>

#include "gn10_edf_matcher/edf_map.hpp"
#include "gn10_edf_matcher/edf_matcher.hpp"
#include "gn10_motion_prior/motion_prior.hpp"
#include "gn10_motion_prior/scan_buffer.hpp"

namespace gn10::edf_localization {

class LocalizationNode : public rclcpp::Node
{
public:
    explicit LocalizationNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    ~LocalizationNode() override = default;

private:
    void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
    void imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg);
    void initialPoseCallback(const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg);
    void relocalizeService(
        const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
        std::shared_ptr<std_srvs::srv::Trigger::Response> response
    );

    bool lookupStaticTransform(
        const std::string& target_frame,
        const std::string& source_frame,
        tf2::Transform& out_transform
    );
    void publishPoseAndTf(
        const rclcpp::Time& stamp, const gn10::edf_matcher::MatchResult& match_result
    );

    // Core units (mutually independent, all operating in lidar frame)
    gn10::edf_matcher::EdfMap edf_map_;
    std::unique_ptr<gn10::edf_matcher::EdfMatcher> matcher_;
    std::unique_ptr<gn10::motion_prior::MotionPrior> motion_prior_;
    std::unique_ptr<gn10::motion_prior::ScanBuffer> scan_buffer_;

    // Parameters
    std::string map_frame_{"map"};
    std::string base_frame_{"base_link"};
    bool publish_tf_{true};
    bool use_3dof_{false};
    std::string timestamp_field_{"timestamp"};
    double timestamp_scale_{1e-9};
    bool timestamp_relative_{false};

    // Runtime state
    std::mutex cloud_mutex_;
    std::mutex imu_tf_mutex_;
    std::string lidar_frame_;
    tf2::Transform tf_base_lidar_{tf2::Transform::getIdentity()};
    bool lidar_tf_ready_{false};
    std::optional<gn10::motion_prior::Pose6D> pending_initial_base_pose_;
    std::int64_t last_cloud_stamp_ns_{0};
    std::vector<gn10::motion_prior::Point3f> deskewed_points_;
    std::vector<gn10::edf_matcher::Point3f> last_cloud_points_;
    std::array<float, 9> rot_lidar_imu_{1, 0, 0, 0, 1, 0, 0, 0, 1};
    bool imu_tf_ready_{false};

    // ROS 2 interfaces (callback groups separated for MultiThreadedExecutor)
    rclcpp::CallbackGroup::SharedPtr cb_group_cloud_;
    rclcpp::CallbackGroup::SharedPtr cb_group_imu_;
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_cloud_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;
    rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr
        sub_initial_pose_;
    rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pub_pose_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr srv_relocalize_;
};

}  // namespace gn10::edf_localization
