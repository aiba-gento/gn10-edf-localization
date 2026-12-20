#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "gn10_motion_prior/motion_prior.hpp"

using namespace gn10::motion_prior;

namespace {
constexpr float kPi            = 3.14159265358979323846f;
constexpr std::int64_t kMsToNs = 1'000'000LL;

TimedPoint makePoint(std::int64_t stamp_ns, float x, float y, float z)
{
    TimedPoint p{};
    p.x        = x;
    p.y        = y;
    p.z        = z;
    p.stamp_ns = stamp_ns;
    return p;
}
}  // namespace

TEST(MotionPriorDeskewTest, HandlesInvalidOrZeroSpanInput)
{
    MotionPrior prior;
    std::vector<TimedPoint> pts = {makePoint(100 * kMsToNs, 1.0f, 2.0f, 3.0f)};
    std::vector<Point3f> out(1);

    prior.deskewToPoints(nullptr, 1, 100 * kMsToNs, out.data());
    prior.deskewToPoints(pts.data(), 1, 100 * kMsToNs, nullptr);
    prior.deskewToPoints(pts.data(), 0, 100 * kMsToNs, out.data());

    prior.deskewToPoints(pts.data(), pts.size(), 100 * kMsToNs, out.data());
    EXPECT_FLOAT_EQ(out[0].x, 1.0f);
    EXPECT_FLOAT_EQ(out[0].y, 2.0f);
    EXPECT_FLOAT_EQ(out[0].z, 3.0f);
}

TEST(MotionPriorDeskewTest, LinearDeskewCorrectsForwardMotion)
{
    PriorConfig cfg{};
    cfg.use_constant_velocity = true;
    cfg.use_imu_rotation      = false;
    cfg.min_velocity_dt_s     = 0.05f;
    MotionPrior prior(cfg);

    // vx_local_ = 1.0 m/s
    prior.update(0, Pose6D{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    prior.update(100 * kMsToNs, Pose6D{0.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

    const std::vector<TimedPoint> scan = {
        makePoint(0, 10.0f, 0.0f, 0.0f),
        makePoint(100 * kMsToNs, 9.9f, 0.0f, 0.0f),
    };
    std::vector<Point3f> out(scan.size());

    prior.deskewToPoints(scan.data(), scan.size(), 0, out.data());
    EXPECT_NEAR(out[0].x, 10.0f, 1e-4f);
    EXPECT_NEAR(out[1].x, 10.0f, 1e-4f);

    prior.deskewToPoints(scan.data(), scan.size(), 100 * kMsToNs, out.data());
    EXPECT_NEAR(out[0].x, 9.9f, 1e-4f);
    EXPECT_NEAR(out[1].x, 9.9f, 1e-4f);
}

TEST(MotionPriorDeskewTest, AngularDeskewCorrectsYawRotation)
{
    PriorConfig cfg{};
    cfg.use_constant_velocity = false;
    cfg.use_imu_rotation      = true;
    MotionPrior prior(cfg);

    // wz = +pi/2 rad/s (90 deg/s)
    const float wz = 0.5f * kPi;
    for (int i = 0; i <= 10; ++i) {
        ImuSample sample{};
        sample.stamp_ns = i * 10 * kMsToNs;
        sample.wz       = wz;
        prior.pushImu(sample);
    }

    const float theta                  = wz * 0.1f;
    const std::vector<TimedPoint> scan = {
        makePoint(0, 1.0f, 0.0f, 0.0f),
        makePoint(100 * kMsToNs, std::cos(-theta), std::sin(-theta), 0.0f),
    };
    std::vector<Point3f> out(scan.size());

    prior.deskewToPoints(scan.data(), scan.size(), 0, out.data());
    EXPECT_NEAR(out[0].x, 1.0f, 1e-3f);
    EXPECT_NEAR(out[0].y, 0.0f, 1e-3f);
    EXPECT_NEAR(out[1].x, 1.0f, 1e-3f);
    EXPECT_NEAR(out[1].y, 0.0f, 1e-3f);
}

TEST(MotionPriorDeskewTest, ReverseIntegrationAtScanEndRefStamp)
{
    PriorConfig cfg{};
    cfg.use_constant_velocity = false;
    cfg.use_imu_rotation      = true;
    MotionPrior prior(cfg);

    const float wz = 0.5f * kPi;  // 90 deg/s
    for (int i = 0; i <= 10; ++i) {
        ImuSample sample{};
        sample.stamp_ns = i * 10 * kMsToNs;
        sample.wz       = wz;
        prior.pushImu(sample);
    }

    const float theta      = wz * 0.1f;
    const float expected_x = std::cos(-theta);
    const float expected_y = std::sin(-theta);

    const std::vector<TimedPoint> scan = {
        makePoint(0, 1.0f, 0.0f, 0.0f),
        makePoint(100 * kMsToNs, expected_x, expected_y, 0.0f),
    };
    std::vector<Point3f> out(scan.size());

    prior.deskewToPoints(scan.data(), scan.size(), 100 * kMsToNs, out.data());
    EXPECT_NEAR(out[0].x, expected_x, 1e-3f);
    EXPECT_NEAR(out[0].y, expected_y, 1e-3f);
    EXPECT_NEAR(out[1].x, expected_x, 1e-3f);
    EXPECT_NEAR(out[1].y, expected_y, 1e-3f);
}
