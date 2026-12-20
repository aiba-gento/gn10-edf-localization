#pragma once

#include <cstdint>
#include <deque>
#include <mutex>

#include "gn10_motion_prior/types.hpp"

namespace gn10::motion_prior {

class MotionPrior
{
public:
    explicit MotionPrior(const PriorConfig& config = {});

    /**
     * @brief Push the IMU sample to deque buffer
     *
     * @param sample IMU sample
     */
    void pushImu(const ImuSample& sample);
    /**
     * @brief Update pose with matched pose
     *
     * @param stamp_ns Matched timestamp [ns]
     * @param matched_pose Matched pose
     */
    void update(std::int64_t stamp_ns, const Pose6D& matched_pose);

    /**
     * @brief Predict a pose at target time
     *
     * @param target_stamp_ns target timestamp [ns]
     * @param planar_3dof Is planar prediction
     * @return Pose6D Predicted pose
     */
    Pose6D predict(std::int64_t target_stamp_ns, bool planar_3dof = false) const;

    void deskewToPoints(
        const TimedPoint* points, std::size_t count, std::int64_t ref_stamp_ns, Point3f* out_points
    ) const;

    void reset();
    void resetPose(std::int64_t stamp_ns, const Pose6D& pose);

private:
    struct PoseStamp {
        std::int64_t stamp_ns{0};
        Pose6D pose{};
    };

    PriorConfig config_{};  // COnfiguration of motion prior

    mutable std::mutex mutex_;            // For thread safe
    std::deque<ImuSample> imu_buffer_;    // Sampled IMU buffer
    std::deque<PoseStamp> pose_history_;  // History of matched pose buffer
    Pose6D last_pose_{};
    std::int64_t last_stamp_ns_{0};
    bool has_pose_{false};

    // World coordinate velocity
    float vx_world_{0.0f}, vy_world_{0.0f}, vz_world_{0.0f};
    // Robot rotation velocity
    float vyaw_{0.0f};
    // Robot coordinate velocity
    float vx_local_{0.0f}, vy_local_{0.0f}, vz_local_{0.0f};
};

}  // namespace gn10::motion_prior