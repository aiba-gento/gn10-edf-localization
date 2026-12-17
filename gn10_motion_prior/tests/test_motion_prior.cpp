#include <gtest/gtest.h>

#include <cmath>

#include "gn10_motion_prior/motion_prior.hpp"

using namespace gn10::motion_prior;

namespace {
constexpr float kPi        = 3.14159265358979323846f;
constexpr int64_t kSecToNs = 1'000'000'000LL;
}  // namespace

// Initially prior returns zero pose
TEST(MotionPriorTest, PredictWithoutPoseReturnsZero)
{
    MotionPrior prior;
    const Pose6D predicted_pose = prior.predict(1 * kSecToNs);
    EXPECT_FLOAT_EQ(predicted_pose.x, 0.0f);
    EXPECT_FLOAT_EQ(predicted_pose.y, 0.0f);
    EXPECT_FLOAT_EQ(predicted_pose.z, 0.0f);
    EXPECT_FLOAT_EQ(predicted_pose.pitch, 0.0f);
    EXPECT_FLOAT_EQ(predicted_pose.roll, 0.0f);
    EXPECT_FLOAT_EQ(predicted_pose.yaw, 0.0f);
}