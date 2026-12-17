#include <gtest/gtest.h>

#include <cmath>

#include "gn10_motion_prior/motion_prior.hpp"

using namespace gn10::motion_prior;

namespace {
constexpr float kPi        = 3.14159265358979323846f;
constexpr int64_t kMsToNs  = 1'000'000LL;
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

TEST(MotionPriorTest, PredictWithBothModesDisabledReturnsLastPose)
{
    PriorConfig config{};
    config.use_constant_velocity = false;
    config.use_imu_rotation      = false;
    MotionPrior prior(config);

    const Pose6D last_pose{1.0f, 2.0f, 3.0f, 0.1f, 0.2f, 0.3f};
    prior.update(0, Pose6D{});
    prior.update(200 * kMsToNs, last_pose);

    const Pose6D predicted = prior.predict(300 * kMsToNs);
    EXPECT_FLOAT_EQ(predicted.x, last_pose.x);
    EXPECT_FLOAT_EQ(predicted.y, last_pose.y);
    EXPECT_FLOAT_EQ(predicted.z, last_pose.z);
    EXPECT_FLOAT_EQ(predicted.roll, last_pose.roll);
    EXPECT_FLOAT_EQ(predicted.pitch, last_pose.pitch);
    EXPECT_FLOAT_EQ(predicted.yaw, last_pose.yaw);
}
