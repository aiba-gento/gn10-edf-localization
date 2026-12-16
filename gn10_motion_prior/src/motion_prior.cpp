#include "gn10_motion_prior/motion_prior.hpp"

namespace gn10::motion_prior {

MotionPrior::MotionPrior(const PriorConfig& config) : config_(config) {}

void MotionPrior::pushImu(const ImuSample& sample) {}
void MotionPrior::update(int64_t stamp_ns, const Pose6D& matched_pose) {}

Pose6D MotionPrior::predict(int64_t target_stamp_ns, bool planar_3dof = false) const {}

}  // namespace gn10::motion_prior