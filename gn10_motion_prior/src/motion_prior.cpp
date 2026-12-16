#include "gn10_motion_prior/motion_prior.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace gn10::motion_prior {

MotionPrior::MotionPrior(const PriorConfig& config) : config_(config) {}

void MotionPrior::pushImu(const ImuSample& sample) {}
void MotionPrior::update(int64_t stamp_ns, const Pose6D& matched_pose)
{
    if (has_pose_) {
        // The difference between the new position and the previous position.
        const float jump = std::hypot(matched_pose.x - last_pose_.x, matched_pose.y - last_pose_.y);
        // If the position jumps, reset the velocity prediction and position history.
        if (jump > config_.jump_reset_distance_m) {
            pose_histry_.clear();
            vx_world_ = vy_world_ = vz_world_ = vyaw_ = 0.0f;
            vx_local_ = vy_local_ = vz_local_ = 0.0f;
        }
    }
    last_pose_     = matched_pose;
    last_stamp_ns_ = stamp_ns;
    has_pose_      = true;

    pose_histry_.push_back({stamp_ns, matched_pose});
    const int64_t window_ns = static_cast<int64_t>(config_.velocity_window_s * 1e9);
    while (pose_histry_.size() > 2 && (stamp_ns - pose_histry_.front().stamp_ns) > window_ns) {
        pose_histry_.pop_front();
    }

    if (pose_histry_.size() >= 2) {
    }
}

Pose6D MotionPrior::predict(int64_t target_stamp_ns, bool planar_3dof = false) const {}

}  // namespace gn10::motion_prior