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
    PriorConfig config_{};
};

}  // namespace gn10::motion_prior