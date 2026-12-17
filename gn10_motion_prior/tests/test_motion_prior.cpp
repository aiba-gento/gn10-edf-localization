#include <gtest/gtest.h>

#include <cmath>

#include "gn10_motion_prior/motion_prior.hpp"

using namespace gn10::motion_prior;

namespace {
constexpr float kPi        = 3.14159265358979323846f;
constexpr float kDegToRad  = kPi / 180.0f;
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

TEST(MotionPriorTest, PredictWithInvalidDtReturnsLastPose)
{
    PriorConfig config{};
    config.use_constant_velocity = true;
    config.use_imu_rotation      = false;
    config.min_velocity_dt_s     = 0.05f;
    MotionPrior prior(config);

    const Pose6D last_pose{0.2f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    prior.update(1 * kSecToNs, Pose6D{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    prior.update(1 * kSecToNs + 200 * kMsToNs, last_pose);

    const Pose6D predicted_past = prior.predict(1 * kSecToNs + 100 * kMsToNs);
    const Pose6D predicted_same = prior.predict(1 * kSecToNs + 200 * kMsToNs);
    const Pose6D predicted_far  = prior.predict(1 * kSecToNs + 200 * kMsToNs + 2500 * kMsToNs);

    EXPECT_FLOAT_EQ(predicted_past.x, last_pose.x);
    EXPECT_FLOAT_EQ(predicted_same.x, last_pose.x);
    EXPECT_FLOAT_EQ(predicted_far.x, last_pose.x);
}

TEST(MotionPriorTest, UpdateBelowMinVelocityDtDoesNotExtrapolate)
{
    PriorConfig config{};
    config.use_constant_velocity = true;
    config.use_imu_rotation      = false;
    config.min_velocity_dt_s     = 0.10f;
    MotionPrior prior(config);

    prior.update(0, Pose6D{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    prior.update(50 * kMsToNs, Pose6D{0.05f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

    const Pose6D predicted = prior.predict(150 * kMsToNs);
    EXPECT_FLOAT_EQ(predicted.x, 0.05f);
}

// constant velocity & jump

TEST(MotionPriorTest, ConstantVelocityExtrapolates6DoFAndClampsZIn3DoF)
{
    PriorConfig config{};
    config.use_constant_velocity = true;
    config.use_imu_rotation      = false;
    config.min_velocity_dt_s     = 0.05f;
    MotionPrior prior(config);

    prior.update(0, Pose6D{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    prior.update(100 * kMsToNs, Pose6D{0.1f, 0.1f, 0.3f, 0.0f, 0.0f, 0.1f});

    const Pose6D predicted_6dof = prior.predict(200 * kMsToNs, false);
    EXPECT_NEAR(predicted_6dof.x, 0.2f, 1e-4f);
    EXPECT_NEAR(predicted_6dof.y, 0.2f, 1e-4f);
    EXPECT_NEAR(predicted_6dof.z, 0.6f, 1e-4f);
    EXPECT_NEAR(predicted_6dof.yaw, 0.2f, 1e-4f);

    const Pose6D predicted_3dof = prior.predict(200 * kMsToNs, true);
    EXPECT_NEAR(predicted_3dof.x, 0.2f, 1e-4f);
    EXPECT_NEAR(predicted_3dof.y, 0.2f, 1e-4f);
    EXPECT_FLOAT_EQ(predicted_3dof.z, 0.3f);
    EXPECT_NEAR(predicted_3dof.yaw, 0.2f, 1e-4f);
}

TEST(MotionPriorTest, ConstantVelocityHandlesYawWarpAround)
{
    PriorConfig config{};
    config.use_constant_velocity = true;
    config.use_imu_rotation      = false;
    config.min_velocity_dt_s     = 0.05f;
    MotionPrior prior(config);

    prior.update(0, Pose6D{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 175.0f * kDegToRad});
    prior.update(100 * kMsToNs, Pose6D{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -175.0f * kDegToRad});

    const Pose6D predicted = prior.predict(200 * kMsToNs);
    EXPECT_NEAR(predicted.yaw, -165.0f * kDegToRad, 1e-3f);
}

TEST(MotionPriorTest, LargePositionJumpResetsVelocity)
{
    PriorConfig config{};
    config.use_constant_velocity = true;
    config.use_imu_rotation      = false;
    config.min_velocity_dt_s     = 0.05f;
    config.jump_reset_distance_m = 0.20f;
    MotionPrior prior(config);

    prior.update(0, Pose6D{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    prior.update(100 * kMsToNs, Pose6D{0.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    prior.update(200 * kMsToNs, Pose6D{1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

    const Pose6D predicted = prior.predict(300 * kMsToNs);
    EXPECT_FLOAT_EQ(predicted.x, 1.0f);
}

// IMU SO(3)

TEST(MotionPriorTest, ImuSo3CouplingAtHighRoll)
{
    PriorConfig config{};
    config.use_constant_velocity = false;
    config.use_imu_rotation      = true;
    config.imu_yaw_only          = false;
    MotionPrior prior(config);

    const float init_roll = 42.0f * kDegToRad;
    prior.update(0, Pose6D{0.0f, 0.0f, 0.0f, init_roll, 0.0f, 0.0f});

    const float wz = -100.0f * kDegToRad;
    for (int i = 0; i < 11; i++) {
        ImuSample sample{};
        sample.stamp_ns = i * 10 * kMsToNs;
        sample.wz       = wz;
        prior.pushImu(sample);
    }

    const Pose6D predicted = prior.predict(100 * kMsToNs, false);

    const float expected_pitch = std::asin(std::sin(init_roll) * std::sin(10.0f * kDegToRad));
    EXPECT_NEAR(predicted.pitch, expected_pitch, 1e-3f);
}

TEST(MotionPriorTest, ImuMidpointSecondOrderAccuracy)
{
    PriorConfig config{};
    config.use_constant_velocity = false;
    config.use_imu_rotation      = true;
    config.imu_yaw_only          = false;
    MotionPrior prior(config);

    prior.update(0, Pose6D{});

    for (int i = 0; i < 11; i++) {
        ImuSample sample{};
        const float t_s = static_cast<float>(i) * 0.02f;
        sample.stamp_ns = i * 20 * kMsToNs;
        sample.wz       = 10.0f * t_s;
        prior.pushImu(sample);
    }

    const Pose6D predicted = prior.predict(100 * kMsToNs, false);
    EXPECT_NEAR(predicted.yaw, 0.05f, 1e-5f);
}

TEST(MotionPriorTest, ImuYawOnlyLeavesRollPitchUnchanged)
{
    PriorConfig config{};
    config.use_constant_velocity = false;
    config.use_imu_rotation      = true;
    config.imu_yaw_only          = true;
    MotionPrior prior(config);

    const Pose6D init_pose{0.0f, 0.0f, 0.0f, 0.1f, -0.2f, 0.0f};
    prior.update(0, init_pose);

    for (int i = 0; i <= 10; ++i) {
        ImuSample sample{};
        sample.stamp_ns = i * 10 * kMsToNs;
        sample.wx       = 1.0f;
        sample.wy       = 1.0f;
        sample.wz       = 1.0f;
        prior.pushImu(sample);
    }

    const Pose6D predicted = prior.predict(100 * kMsToNs, false);
    EXPECT_FLOAT_EQ(predicted.roll, init_pose.roll);
    EXPECT_FLOAT_EQ(predicted.pitch, init_pose.pitch);
    EXPECT_GT(predicted.yaw, 0.0f);
}

// IMU fallback

TEST(MotionPriorTest, ImuEnabledButEmptyFallsBackToConstantVelocityYaw)
{
    PriorConfig config{};
    config.use_constant_velocity = true;
    config.use_imu_rotation      = true;
    config.min_velocity_dt_s     = 0.05f;
    MotionPrior prior(config);

    prior.update(0, Pose6D{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    prior.update(100 * kMsToNs, Pose6D{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.1f});

    const Pose6D predicted = prior.predict(200 * kMsToNs);
    EXPECT_NEAR(predicted.yaw, 0.2f, 1e-4f);
}

TEST(MotionPriorTest, ImuGapExceedingMaxDtIsSkipped)
{
    PriorConfig config{};
    config.use_constant_velocity = false;
    config.use_imu_rotation      = true;
    config.imu_yaw_only          = false;
    MotionPrior prior(config);

    prior.update(0, Pose6D{});

    prior.pushImu(ImuSample{0, 0.0f, 0.0f, 1.0f});
    prior.pushImu(ImuSample{500 * kMsToNs, 0.0f, 0.0f, 1.0f});
    prior.pushImu(ImuSample{600 * kMsToNs, 0.0f, 0.0f, 1.0f});

    const Pose6D predicted = prior.predict(600 * kMsToNs, /*planar_3dof=*/false);
    EXPECT_NEAR(predicted.yaw, 0.1f, 1e-3f);
}

TEST(MotionPriorTest, ImuBufferRespectsMaxSize)
{
    PriorConfig config{};
    config.use_constant_velocity = false;
    config.use_imu_rotation      = true;
    config.imu_yaw_only          = false;
    config.imu_buffer_size       = 10;
    MotionPrior prior(config);

    for (int i = 0; i < 30; ++i) {
        ImuSample sample{};
        sample.stamp_ns = i * 10 * kMsToNs;
        sample.wz       = 1.0f;
        prior.pushImu(sample);
    }

    prior.update(200 * kMsToNs, Pose6D{});
    const Pose6D predicted = prior.predict(290 * kMsToNs, /*planar_3dof=*/false);
    EXPECT_NEAR(predicted.yaw, 0.09f, 1e-3f);
}