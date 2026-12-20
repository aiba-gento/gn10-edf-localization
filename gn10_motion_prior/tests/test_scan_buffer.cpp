#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "gn10_motion_prior/scan_buffer.hpp"

using namespace gn10::motion_prior;

namespace {
constexpr std::int64_t kMsToNs = 1'000'000LL;

TimedPoint makePoint(std::int64_t stamp_ns, float x)
{
    TimedPoint p{};
    p.x        = x;
    p.stamp_ns = stamp_ns;
    return p;
}
}  // namespace

TEST(ScanBufferTest, WindowZeroReplacesBuffer)
{
    ScanBuffer buffer(0.0, 10);

    const std::vector<TimedPoint> scan1 = {
        makePoint(100 * kMsToNs, 1.0f), makePoint(110 * kMsToNs, 2.0f)
    };
    const auto& out1 = buffer.pushAndGet(scan1.data(), scan1.size(), 110 * kMsToNs);
    ASSERT_EQ(out1.size(), 2u);
    EXPECT_FLOAT_EQ(out1[0].x, 1.0f);

    const std::vector<TimedPoint> scan2 = {makePoint(200 * kMsToNs, 3.0f)};
    const auto& out2 = buffer.pushAndGet(scan2.data(), scan2.size(), 200 * kMsToNs);
    ASSERT_EQ(out2.size(), 1u);
    EXPECT_FLOAT_EQ(out2[0].x, 3.0f);
}

TEST(ScanBufferTest, WindowZeroHandlesNullptrAndZeroCount)
{
    ScanBuffer buffer(0.0, 10);

    const std::vector<TimedPoint> scan = {makePoint(100 * kMsToNs, 1.0f)};
    buffer.pushAndGet(scan.data(), scan.size(), 100 * kMsToNs);

    EXPECT_TRUE(buffer.pushAndGet(nullptr, 5, 200 * kMsToNs).empty());
    EXPECT_TRUE(buffer.pushAndGet(scan.data(), 0, 200 * kMsToNs).empty());
}

TEST(ScanBufferTest, WindowZeroKeepsLatestWhenCountExceedsMaxPoints)
{
    ScanBuffer buffer(0.0, 3);

    const std::vector<TimedPoint> scan = {
        makePoint(10 * kMsToNs, 1.0f),
        makePoint(20 * kMsToNs, 2.0f),
        makePoint(30 * kMsToNs, 3.0f),
        makePoint(40 * kMsToNs, 4.0f),
        makePoint(50 * kMsToNs, 5.0f),
    };

    const auto& out = buffer.pushAndGet(scan.data(), scan.size(), 50 * kMsToNs);
    ASSERT_EQ(out.size(), 3u);
    EXPECT_FLOAT_EQ(out[0].x, 3.0f);
    EXPECT_FLOAT_EQ(out[1].x, 4.0f);
    EXPECT_FLOAT_EQ(out[2].x, 5.0f);
}

TEST(ScanBufferTest, TimeWindowEvictsExpiredPoints)
{
    ScanBuffer buffer(0.1, 100);

    const std::vector<TimedPoint> scan1 = {
        makePoint(50 * kMsToNs, 1.0f),
        makePoint(100 * kMsToNs, 2.0f),
        makePoint(150 * kMsToNs, 3.0f),
    };
    buffer.pushAndGet(scan1.data(), scan1.size(), 150 * kMsToNs);

    const std::vector<TimedPoint> scan2 = {makePoint(200 * kMsToNs, 4.0f)};
    const auto& out = buffer.pushAndGet(scan2.data(), scan2.size(), 200 * kMsToNs);

    ASSERT_EQ(out.size(), 3u);
    EXPECT_FLOAT_EQ(out[0].x, 2.0f);
    EXPECT_FLOAT_EQ(out[1].x, 3.0f);
    EXPECT_FLOAT_EQ(out[2].x, 4.0f);
}

TEST(ScanBufferTest, ExceedingMaxPointsEvictsOldestPoints)
{
    ScanBuffer buffer(1.0, 4);

    const std::vector<TimedPoint> scan1 = {
        makePoint(10 * kMsToNs, 1.0f),
        makePoint(20 * kMsToNs, 2.0f),
        makePoint(30 * kMsToNs, 3.0f),
    };
    buffer.pushAndGet(scan1.data(), scan1.size(), 30 * kMsToNs);

    const std::vector<TimedPoint> scan2 = {
        makePoint(40 * kMsToNs, 4.0f),
        makePoint(50 * kMsToNs, 5.0f),
        makePoint(60 * kMsToNs, 6.0f),
    };
    const auto& out = buffer.pushAndGet(scan2.data(), scan2.size(), 60 * kMsToNs);

    ASSERT_EQ(out.size(), 4u);
    EXPECT_FLOAT_EQ(out[0].x, 3.0f);
    EXPECT_FLOAT_EQ(out[1].x, 4.0f);
    EXPECT_FLOAT_EQ(out[2].x, 5.0f);
    EXPECT_FLOAT_EQ(out[3].x, 6.0f);
}

TEST(ScanBufferTest, IncomingAloneExceedingMaxPointsKeepsLatest)
{
    ScanBuffer buffer(1.0, 3);

    const std::vector<TimedPoint> scan1 = {makePoint(10 * kMsToNs, 1.0f)};
    buffer.pushAndGet(scan1.data(), scan1.size(), 10 * kMsToNs);

    const std::vector<TimedPoint> scan2 = {
        makePoint(20 * kMsToNs, 2.0f),
        makePoint(30 * kMsToNs, 3.0f),
        makePoint(40 * kMsToNs, 4.0f),
        makePoint(50 * kMsToNs, 5.0f),
    };
    const auto& out = buffer.pushAndGet(scan2.data(), scan2.size(), 50 * kMsToNs);

    ASSERT_EQ(out.size(), 3u);
    EXPECT_FLOAT_EQ(out[0].x, 3.0f);
    EXPECT_FLOAT_EQ(out[1].x, 4.0f);
    EXPECT_FLOAT_EQ(out[2].x, 5.0f);
}

TEST(ScanBufferTest, WindowModeNullptrStillEvictsExpired)
{
    ScanBuffer buffer(0.1, 10);

    const std::vector<TimedPoint> scan = {
        makePoint(50 * kMsToNs, 1.0f),
        makePoint(150 * kMsToNs, 2.0f),
    };
    buffer.pushAndGet(scan.data(), scan.size(), 150 * kMsToNs);

    const auto& out = buffer.pushAndGet(nullptr, 3, 200 * kMsToNs);
    ASSERT_EQ(out.size(), 1u);
    EXPECT_FLOAT_EQ(out[0].x, 2.0f);
}

TEST(ScanBufferTest, ClearAndSetWindowSeconds)
{
    ScanBuffer buffer(0.5, 10);
    EXPECT_DOUBLE_EQ(buffer.windowSeconds(), 0.5);

    buffer.setWindowSeconds(0.2);
    EXPECT_DOUBLE_EQ(buffer.windowSeconds(), 0.2);

    const std::vector<TimedPoint> scan = {makePoint(100 * kMsToNs, 1.0f)};
    buffer.pushAndGet(scan.data(), scan.size(), 100 * kMsToNs);
    buffer.clear();

    EXPECT_TRUE(buffer.pushAndGet(nullptr, 0, 100 * kMsToNs).empty());
}