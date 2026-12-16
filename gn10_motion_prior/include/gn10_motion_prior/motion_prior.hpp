#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>

#include "gn10_motion_prior/types.hpp"

namespace gn10::motion_prior {

class MotionPrior
{
public:
    explicit MotionPrior(const PriorConfig& config = {});

    void pushImu(const ImuSample& sample);
    void update(int64_t stamp_ns, const Pose6D& matched_pose);

    Pose6D predict(int64_t target_stamp_ns, bool planar_3dof = false) const;

private:
    struct PoseStamp {
        int64_t stamp_ns{0};
        Pose6D pose{};
    };

    PriorConfig config_{};

    mutable std::mutex mutex_;
    std::deque<ImuSample> imu_buffer_;
    std::deque<PoseStamp> pose_histry_;
    Pose6D last_pose_{};
    int64_t last_stamp_ns_{0};
    bool has_pose_{false};

    float vx_world_{0.0f}, vy_world_{0.0f}, vz_world_{0.0f};
    float vyaw_{0.0f};
    float vx_local_{0.0f}, vy_local_{0.0f}, vz_local_{0.0f};
};

}  // namespace gn10::motion_prior