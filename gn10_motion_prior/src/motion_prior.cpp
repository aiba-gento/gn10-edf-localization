#include "gn10_motion_prior/motion_prior.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace gn10::motion_prior {

namespace {

constexpr int kDeskewLutBins = 128;  // 128 * 36 B = 4.6 KB

float normalizeAngle(float a)
{
    if (!std::isfinite(a)) return 0.0f;
    constexpr float kTwoPi = 6.28318530717958647692f;
    constexpr float kPi    = 3.14159265358979323846f;
    a                      = std::fmod(a + kPi, kTwoPi);
    if (a < 0.0f) a += kTwoPi;
    return a - kPi;
}

}  // namespace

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

    // Ensures a sufficient history exists
    if (pose_histry_.size() < 2) {
        return;
    }

    // Ensure that the duration is appropriate for speed estimation
    const double history_dt_s =
        static_cast<double>(pose_histry_.back().stamp_ns - pose_histry_.front().stamp_ns) * 1e-9;
    if (history_dt_s < config_.min_velocity_dt_s || history_dt_s > 1.0) {
        return;
    }

    // Estimate the speed of each axis
    float vx = static_cast<float>(
        (pose_histry_.back().pose.x - pose_histry_.front().pose.x) / history_dt_s
    );
    float vy = static_cast<float>(
        (pose_histry_.back().pose.y - pose_histry_.front().pose.y) / history_dt_s
    );
    float vz = static_cast<float>(
        (pose_histry_.back().pose.z - pose_histry_.front().pose.z) / history_dt_s
    );
    // World corrdinate
    vx_world_ = vx;
    vy_world_ = vy;
    vz_world_ = vz;
    // Local corrdinate
}

Pose6D MotionPrior::predict(int64_t target_stamp_ns, bool planar_3dof) const {}

}  // namespace gn10::motion_prior