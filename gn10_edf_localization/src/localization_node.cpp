#include "gn10_edf_localization/localization_node.hpp"

#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <rclcpp_components/register_node_macro.hpp>

namespace gn10::edf_localization {

namespace {

inline gn10::edf_matcher::Pose6D toEdfPose(const gn10::motion_prior::Pose6D& pose)
{
    return {pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw};
}

inline gn10::motion_prior::Pose6D toMotionPose(const gn10::edf_matcher::Pose6D& pose)
{
    return {pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw};
}

tf2::Transform pose6DToTf2(const gn10::motion_prior::Pose6D& pose)
{
    tf2::Quaternion quaternion;
    quaternion.setRPY(pose.roll, pose.pitch, pose.yaw);
    return tf2::Transform(quaternion, tf2::Vector3(pose.x, pose.y, pose.z));
}

gn10::motion_prior::Pose6D tf2ToPose6D(const tf2::Transform& transform)
{
    double roll  = 0.0;
    double pitch = 0.0;
    double yaw   = 0.0;
    tf2::Matrix3x3(transform.getRotation()).getRPY(roll, pitch, yaw);
    return {
        static_cast<float>(transform.getOrigin().x()),
        static_cast<float>(transform.getOrigin().y()),
        static_cast<float>(transform.getOrigin().z()),
        static_cast<float>(roll),
        static_cast<float>(pitch),
        static_cast<float>(yaw)
    };
}

}  // namespace

LocalizationNode::LocalizationNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("gn10_edf_localization", options)
{
    // Declare namespaced parameters
    const auto edf_paths =
        declare_parameter<std::vector<std::string>>("edf_paths", std::vector<std::string>{});
    use_3dof_ = declare_parameter<bool>("use_3dof", false);

    const double accumulation_window_s =
        declare_parameter<double>("prior.accumulation_window_s", 0.0);

    map_frame_          = declare_parameter<std::string>("frames.map", "map");
    base_frame_         = declare_parameter<std::string>("frames.base", "base_link");
    publish_tf_         = declare_parameter<bool>("publish_tf", true);
    timestamp_field_    = declare_parameter<std::string>("pointcloud.timestamp_field", "timestamp");
    timestamp_scale_    = declare_parameter<double>("pointcloud.timestamp_scale", 1e-9);
    timestamp_relative_ = declare_parameter<bool>("pointcloud.timestamp_relative", false);

    gn10::edf_matcher::MatcherConfig matcher_config{};
    matcher_config.track.dof_mode =
        use_3dof_ ? gn10::edf_matcher::DofMode::Mode3DoF : gn10::edf_matcher::DofMode::Mode6DoF;
    matcher_config.preprocess.max_range_m =
        static_cast<float>(declare_parameter<double>("max_range_m", 25.0));
    matcher_config.preprocess.sensor_min_range_m =
        static_cast<float>(declare_parameter<double>("sensor_min_range_m", 0.15));
    matcher_config.preprocess.voxel_size_m =
        static_cast<float>(declare_parameter<double>("voxel_size_m", 0.0));

    gn10::motion_prior::PriorConfig prior_config{};
    prior_config.use_constant_velocity =
        declare_parameter<bool>("prior.use_constant_velocity", true);
    prior_config.use_imu_rotation = declare_parameter<bool>("prior.use_imu_rotation", false);

    // Load GPU EDF map (single path or coarse-to-fine pyramid via unified edf_paths)
    bool loaded = false;
    if (!edf_paths.empty()) {
        loaded = edf_map_.loadPyramid(edf_paths);
    }
    if (!loaded) {
        RCLCPP_WARN(
            get_logger(),
            "No valid EDF map loaded at startup (edf_paths size=%zu)",
            edf_paths.size()
        );
    } else {
        const auto metadata = edf_map_.metadata(edf_map_.numLevels() - 1);
        RCLCPP_INFO(
            get_logger(),
            "Loaded EDF (%zu level(s), finest res=%.3fm, VRAM=%.1f MiB)",
            edf_map_.numLevels(),
            metadata.resolution,
            edf_map_.totalVramBytes() / (1024.0 * 1024.0)
        );
    }

    // Construct independent core units
    matcher_      = std::make_unique<gn10::edf_matcher::EdfMatcher>(matcher_config);
    motion_prior_ = std::make_unique<gn10::motion_prior::MotionPrior>(prior_config);
    scan_buffer_  = std::make_unique<gn10::motion_prior::ScanBuffer>(accumulation_window_s);

    // Optional startup initial pose seed in base_link frame (applied once T_base_lidar is resolved)
    const bool set_initial_pose = declare_parameter<bool>("set_initial_pose", false);
    const float initial_x = static_cast<float>(declare_parameter<double>("initial_pose.x", 0.0));
    const float initial_y = static_cast<float>(declare_parameter<double>("initial_pose.y", 0.0));
    const float initial_z = static_cast<float>(declare_parameter<double>("initial_pose.z", 0.0));
    const float initial_yaw =
        static_cast<float>(declare_parameter<double>("initial_pose.yaw", 0.0));
    if (set_initial_pose) {
        pending_initial_base_pose_ =
            gn10::motion_prior::Pose6D{initial_x, initial_y, initial_z, 0.0f, 0.0f, initial_yaw};
    }

    // ROS 2 interfaces with separated callback groups
    tf_buffer_      = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_    = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    cb_group_cloud_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    cb_group_imu_   = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

    rclcpp::SubscriptionOptions cloud_sub_options;
    rclcpp::SubscriptionOptions imu_sub_options;
    cloud_sub_options.callback_group = cb_group_cloud_;
    imu_sub_options.callback_group   = cb_group_imu_;

    sub_cloud_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        "~/cloud",
        rclcpp::SensorDataQoS(),
        std::bind(&LocalizationNode::cloudCallback, this, std::placeholders::_1),
        cloud_sub_options
    );

    sub_imu_ = create_subscription<sensor_msgs::msg::Imu>(
        "~/imu",
        rclcpp::SensorDataQoS(),
        std::bind(&LocalizationNode::imuCallback, this, std::placeholders::_1),
        imu_sub_options
    );

    sub_initial_pose_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
        "/initialpose",
        10,
        std::bind(&LocalizationNode::initialPoseCallback, this, std::placeholders::_1),
        cloud_sub_options
    );

    pub_pose_       = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("~/pose", 10);
    srv_relocalize_ = create_service<std_srvs::srv::Trigger>(
        "~/relocalize",
        std::bind(
            &LocalizationNode::relocalizeService, this, std::placeholders::_1, std::placeholders::_2
        ),
        rmw_qos_profile_services_default,
        cb_group_cloud_
    );
}

bool LocalizationNode::lookupStaticTransform(
    const std::string& target_frame, const std::string& source_frame, tf2::Transform& out_transform
)
{
    if (source_frame.empty() || target_frame.empty() || source_frame == target_frame) {
        out_transform.setIdentity();
        return true;
    }
    try {
        const auto stamped = tf_buffer_->lookupTransform(
            target_frame, source_frame, tf2::TimePointZero, tf2::durationFromSec(0.02)
        );
        out_transform.setRotation(
            tf2::Quaternion(
                stamped.transform.rotation.x,
                stamped.transform.rotation.y,
                stamped.transform.rotation.z,
                stamped.transform.rotation.w
            )
        );
        out_transform.setOrigin(
            tf2::Vector3(
                stamped.transform.translation.x,
                stamped.transform.translation.y,
                stamped.transform.translation.z
            )
        );
        return true;
    } catch (const tf2::TransformException&) {
        return false;
    }
}

void LocalizationNode::imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg)
{
    std::string lidar_frame;
    {
        std::lock_guard<std::mutex> lock(imu_tf_mutex_);
        lidar_frame = lidar_frame_;
    }

    if (!imu_tf_ready_ && !lidar_frame.empty()) {
        tf2::Transform tf_lidar_imu;
        if (lookupStaticTransform(lidar_frame, msg->header.frame_id, tf_lidar_imu)) {
            const tf2::Matrix3x3 rotation(tf_lidar_imu.getRotation());
            rot_lidar_imu_ = {
                static_cast<float>(rotation[0][0]),
                static_cast<float>(rotation[0][1]),
                static_cast<float>(rotation[0][2]),
                static_cast<float>(rotation[1][0]),
                static_cast<float>(rotation[1][1]),
                static_cast<float>(rotation[1][2]),
                static_cast<float>(rotation[2][0]),
                static_cast<float>(rotation[2][1]),
                static_cast<float>(rotation[2][2])
            };
            imu_tf_ready_ = true;
        }
    }

    const float wx = static_cast<float>(msg->angular_velocity.x);
    const float wy = static_cast<float>(msg->angular_velocity.y);
    const float wz = static_cast<float>(msg->angular_velocity.z);

    gn10::motion_prior::ImuSample imu_sample{};
    imu_sample.stamp_ns = rclcpp::Time(msg->header.stamp).nanoseconds();
    imu_sample.wx       = rot_lidar_imu_[0] * wx + rot_lidar_imu_[1] * wy + rot_lidar_imu_[2] * wz;
    imu_sample.wy       = rot_lidar_imu_[3] * wx + rot_lidar_imu_[4] * wy + rot_lidar_imu_[5] * wz;
    imu_sample.wz       = rot_lidar_imu_[6] * wx + rot_lidar_imu_[7] * wy + rot_lidar_imu_[8] * wz;
    motion_prior_->pushImu(imu_sample);
}

void LocalizationNode::initialPoseCallback(
    const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg
)
{
    std::lock_guard<std::mutex> lock(cloud_mutex_);
    const tf2::Quaternion quaternion(
        msg->pose.pose.orientation.x,
        msg->pose.pose.orientation.y,
        msg->pose.pose.orientation.z,
        msg->pose.pose.orientation.w
    );
    double roll  = 0.0;
    double pitch = 0.0;
    double yaw   = 0.0;
    tf2::Matrix3x3(quaternion).getRPY(roll, pitch, yaw);

    const gn10::motion_prior::Pose6D base_pose{
        static_cast<float>(msg->pose.pose.position.x),
        static_cast<float>(msg->pose.pose.position.y),
        static_cast<float>(msg->pose.pose.position.z),
        static_cast<float>(roll),
        static_cast<float>(pitch),
        static_cast<float>(yaw)
    };

    if (!lidar_tf_ready_) {
        pending_initial_base_pose_ = base_pose;
        return;
    }

    const gn10::motion_prior::Pose6D lidar_pose =
        tf2ToPose6D(pose6DToTf2(base_pose) * tf_base_lidar_);
    const std::int64_t msg_stamp_ns = rclcpp::Time(msg->header.stamp).nanoseconds();
    const std::int64_t reset_stamp_ns =
        (msg_stamp_ns > 0)
            ? msg_stamp_ns
            : ((last_cloud_stamp_ns_ > 0) ? last_cloud_stamp_ns_ : now().nanoseconds());
    motion_prior_->resetPose(reset_stamp_ns, lidar_pose);
    RCLCPP_INFO(
        get_logger(),
        "Initial base pose reset to (%.2f, %.2f, %.2f, yaw=%.1f deg)",
        base_pose.x,
        base_pose.y,
        base_pose.z,
        base_pose.yaw * 180.0 / 3.14159265
    );
}

void LocalizationNode::cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
    if (!edf_map_.valid()) return;
    std::lock_guard<std::mutex> lock(cloud_mutex_);

    const rclcpp::Time stamp(msg->header.stamp);
    const std::int64_t stamp_ns = stamp.nanoseconds();
    last_cloud_stamp_ns_        = stamp_ns;

    if (!lidar_tf_ready_) {
        tf2::Transform tf_base_lidar;
        if (!lookupStaticTransform(base_frame_, msg->header.frame_id, tf_base_lidar)) return;
        tf_base_lidar_  = tf_base_lidar;
        lidar_tf_ready_ = true;
        {
            std::lock_guard<std::mutex> imu_lock(imu_tf_mutex_);
            lidar_frame_ = msg->header.frame_id;
        }
        // Apply deferred initial pose (or identity base pose -> T_base_lidar so tilted LiDAR starts
        // with exact roll/pitch/z).
        const gn10::motion_prior::Pose6D base_seed =
            pending_initial_base_pose_.value_or(gn10::motion_prior::Pose6D{});
        pending_initial_base_pose_.reset();
        motion_prior_->resetPose(stamp_ns, tf2ToPose6D(pose6DToTf2(base_seed) * tf_base_lidar_));
    }

    // Parse PointCloud2 XYZ (+ optional per-point timestamp) natively in lidar frame
    int offset_x                    = -1;
    int offset_y                    = -1;
    int offset_z                    = -1;
    int offset_timestamp            = -1;
    std::uint8_t timestamp_datatype = 0;
    for (const auto& field : msg->fields) {
        if (field.name == "x") {
            offset_x = static_cast<int>(field.offset);
        } else if (field.name == "y") {
            offset_y = static_cast<int>(field.offset);
        } else if (field.name == "z") {
            offset_z = static_cast<int>(field.offset);
        } else if (field.name == timestamp_field_) {
            offset_timestamp   = static_cast<int>(field.offset);
            timestamp_datatype = field.datatype;
        }
    }
    if (offset_x < 0 || offset_y < 0 || offset_z < 0) return;

    const std::size_t num_raw_points = static_cast<std::size_t>(msg->width) * msg->height;
    std::vector<gn10::motion_prior::TimedPoint> incoming_points;
    incoming_points.reserve(num_raw_points);
    const std::uint8_t* base_ptr = msg->data.data();
    for (std::size_t i = 0; i < num_raw_points; ++i) {
        const std::uint8_t* point_ptr = base_ptr + i * msg->point_step;
        float x                       = 0.0f;
        float y                       = 0.0f;
        float z                       = 0.0f;
        std::memcpy(&x, point_ptr + offset_x, sizeof(float));
        std::memcpy(&y, point_ptr + offset_y, sizeof(float));
        std::memcpy(&z, point_ptr + offset_z, sizeof(float));
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;

        std::int64_t point_stamp_ns = stamp_ns;
        if (offset_timestamp >= 0) {
            double raw_timestamp = 0.0;
            if (timestamp_datatype == sensor_msgs::msg::PointField::FLOAT64) {
                double value = 0.0;
                std::memcpy(&value, point_ptr + offset_timestamp, sizeof(double));
                raw_timestamp = value;
            } else if (timestamp_datatype == sensor_msgs::msg::PointField::FLOAT32) {
                float value = 0.0f;
                std::memcpy(&value, point_ptr + offset_timestamp, sizeof(float));
                raw_timestamp = static_cast<double>(value);
            } else if (timestamp_datatype == sensor_msgs::msg::PointField::UINT32) {
                std::uint32_t value = 0;
                std::memcpy(&value, point_ptr + offset_timestamp, sizeof(std::uint32_t));
                raw_timestamp = static_cast<double>(value);
            } else if (timestamp_datatype == sensor_msgs::msg::PointField::INT32) {
                std::int32_t value = 0;
                std::memcpy(&value, point_ptr + offset_timestamp, sizeof(std::int32_t));
                raw_timestamp = static_cast<double>(value);
            }
            const std::int64_t scaled_ns =
                static_cast<std::int64_t>(std::llround(raw_timestamp * timestamp_scale_ * 1e9));
            point_stamp_ns = timestamp_relative_ ? (stamp_ns + scaled_ns) : scaled_ns;
        }
        incoming_points.push_back({x, y, z, point_stamp_ns});
    }

    // Accumulate (no-op if accumulation_window_s == 0)
    const auto& window_points =
        scan_buffer_->pushAndGet(incoming_points.data(), incoming_points.size(), stamp_ns);
    if (window_points.empty()) return;

    // Predict prior lidar pose & SO(3) deskew
    const auto prior_lidar_pose = motion_prior_->predict(stamp_ns, use_3dof_);
    deskewed_points_.resize(window_points.size());
    motion_prior_->deskewToPoints(
        window_points.data(), window_points.size(), stamp_ns, deskewed_points_.data()
    );

    // GPU EDF matching in lidar frame
    last_cloud_points_.resize(deskewed_points_.size());
    for (std::size_t i = 0; i < deskewed_points_.size(); ++i) {
        last_cloud_points_[i] = {
            deskewed_points_[i].x, deskewed_points_[i].y, deskewed_points_[i].z
        };
    }
    const auto match_result = matcher_->match(
        edf_map_, last_cloud_points_.data(), last_cloud_points_.size(), toEdfPose(prior_lidar_pose)
    );
    if (!match_result) return;

    // Update motion prior & publish base_link pose/TF
    motion_prior_->update(stamp_ns, toMotionPose(match_result.pose));
    publishPoseAndTf(stamp, match_result);
}

void LocalizationNode::relocalizeService(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> /*request*/,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response
)
{
    std::lock_guard<std::mutex> lock(cloud_mutex_);
    if (!edf_map_.valid() || !lidar_tf_ready_ || last_cloud_points_.empty()) {
        response->success = false;
        response->message = "Map, TF, or cloud not ready";
        return;
    }
    const auto metadata  = edf_map_.metadata(0);
    const float span_x   = static_cast<float>(metadata.size_x) * metadata.resolution;
    const float span_y   = static_cast<float>(metadata.size_y) * metadata.resolution;
    const float margin_x = std::min(2.0f, 0.25f * span_x);
    const float margin_y = std::min(2.0f, 0.25f * span_y);

    const auto lidar_extrinsic = tf2ToPose6D(tf_base_lidar_);

    gn10::edf_matcher::GlobalSearchConfig search_config{};
    search_config.min_x_m    = metadata.min_x + margin_x;
    search_config.max_x_m    = metadata.min_x + span_x - margin_x;
    search_config.min_y_m    = metadata.min_y + margin_y;
    search_config.max_y_m    = metadata.min_y + span_y - margin_y;
    search_config.z_center_m = lidar_extrinsic.z;
    search_config.z_range_m  = use_3dof_ ? 0.0f : 1.0f;
    search_config.roll_rad   = lidar_extrinsic.roll;
    search_config.pitch_rad  = lidar_extrinsic.pitch;
    search_config.step_xy_m  = 2.5f;

    const auto search_result = matcher_->relocalize(
        edf_map_, last_cloud_points_.data(), last_cloud_points_.size(), search_config
    );
    if (search_result) {
        const std::int64_t reset_stamp_ns =
            (last_cloud_stamp_ns_ > 0) ? last_cloud_stamp_ns_ : now().nanoseconds();
        motion_prior_->resetPose(reset_stamp_ns, toMotionPose(search_result.pose));
        response->success = true;
        response->message = "Relocalized (cost=" + std::to_string(search_result.cost) + ")";
    } else {
        response->success = false;
        response->message = "Global search failed";
    }
}

void LocalizationNode::publishPoseAndTf(
    const rclcpp::Time& stamp, const gn10::edf_matcher::MatchResult& match_result
)
{
    // Convert matched lidar pose (map -> lidar) to base_link pose (map -> base_link)
    const tf2::Transform tf_map_lidar = pose6DToTf2(toMotionPose(match_result.pose));
    const tf2::Transform tf_map_base  = tf_map_lidar * tf_base_lidar_.inverse();
    const tf2::Quaternion quaternion  = tf_map_base.getRotation();

    geometry_msgs::msg::PoseWithCovarianceStamped pose_msg;
    pose_msg.header.stamp            = stamp;
    pose_msg.header.frame_id         = map_frame_;
    pose_msg.pose.pose.position.x    = tf_map_base.getOrigin().x();
    pose_msg.pose.pose.position.y    = tf_map_base.getOrigin().y();
    pose_msg.pose.pose.position.z    = tf_map_base.getOrigin().z();
    pose_msg.pose.pose.orientation.x = quaternion.x();
    pose_msg.pose.pose.orientation.y = quaternion.y();
    pose_msg.pose.pose.orientation.z = quaternion.z();
    pose_msg.pose.pose.orientation.w = quaternion.w();
    pub_pose_->publish(pose_msg);

    if (publish_tf_) {
        geometry_msgs::msg::TransformStamped transform_msg;
        transform_msg.header.stamp            = stamp;
        transform_msg.header.frame_id         = map_frame_;
        transform_msg.child_frame_id          = base_frame_;
        transform_msg.transform.translation.x = pose_msg.pose.pose.position.x;
        transform_msg.transform.translation.y = pose_msg.pose.pose.position.y;
        transform_msg.transform.translation.z = pose_msg.pose.pose.position.z;
        transform_msg.transform.rotation      = pose_msg.pose.pose.orientation;
        tf_broadcaster_->sendTransform(transform_msg);
    }
}

}  // namespace gn10::edf_localization

RCLCPP_COMPONENTS_REGISTER_NODE(gn10::edf_localization::LocalizationNode)
