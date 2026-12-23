#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "cloud_preprocessor.hpp"

namespace gn10::edf_matcher {
namespace {

std::uint32_t hostExpandBits10(std::uint32_t v) {
    v &= 0x000003ffU;
    v = (v | (v << 16)) & 0x030000ffU;
    v = (v | (v << 8))  & 0x0300f00fU;
    v = (v | (v << 4))  & 0x030c30c3U;
    v = (v | (v << 2))  & 0x09249249U;
    return v;
}

std::uint32_t hostMorton30(float x, float y, float z, float voxel, std::int32_t bias) {
    const auto ux = static_cast<std::uint32_t>(static_cast<std::int32_t>(std::floor(x / voxel)) + bias);
    const auto uy = static_cast<std::uint32_t>(static_cast<std::int32_t>(std::floor(y / voxel)) + bias);
    const auto uz = static_cast<std::uint32_t>(static_cast<std::int32_t>(std::floor(z / voxel)) + bias);
    return hostExpandBits10(ux) | (hostExpandBits10(uy) << 1) | (hostExpandBits10(uz) << 2);
}

std::vector<Point3f> downloadPoints(const CloudPreprocessor& preproc, int count) {
    std::vector<Point3f> out(static_cast<std::size_t>(count));
    if (count > 0) {
        EXPECT_EQ(
            cudaMemcpy(
                out.data(), preproc.pointsDevice(),
                static_cast<std::size_t>(count) * sizeof(Point3f), cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
    }
    return out;
}

TEST(CloudPreprocessorTest, FiltersOriginBeforeTfNonFiniteAndMaxRangeAndHandlesAllRejected) {
    CloudPreprocessor preproc(4096, nullptr);

    PreprocessConfig cfg{};
    cfg.max_range_m        = 10.0f;
    cfg.sensor_min_range_m = 0.05f;

    // Sensor mounted at (+2.0, 0.0, 0.0) in base_link: an unreturned (0.01, 0, 0) point would become
    // (2.01, 0, 0) and look like a valid obstacle if origin filtering happened AFTER TF!
    const float tf[12] = {
        1.0f, 0.0f, 0.0f, 2.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
    };

    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();

    const std::vector<Point3f> all_bad = {
        {nan_v, 1.0f, 1.0f},
        {1.0f, inf_v, 1.0f},
        {0.01f, 0.0f, 0.0f},    // sensor origin (< 0.05 m before TF) -> must be rejected!
        {9.50f, 0.0f, 0.0f},    // becomes (+11.50, 0, 0) > max_range 10.0 -> rejected!
    };

    double ms = 0.0;
    EXPECT_EQ(preproc.process(all_bad.data(), all_bad.size(), tf, cfg, 0.10f, ms), 0);

    // Add two valid points: one near base_link origin (valid obstacle), one further out.
    std::vector<Point3f> mixed = all_bad;
    mixed.push_back({-1.80f, 0.0f, 1.50f});  // base_link: (+0.20, 0.0, +1.50) -> kept!
    mixed.push_back({1.00f, -2.00f, 0.30f}); // base_link: (+3.00, -2.00, +0.30) -> kept!

    const int n_valid = preproc.process(mixed.data(), mixed.size(), tf, cfg, 0.10f, ms);
    ASSERT_EQ(n_valid, 2);
    const auto pts = downloadPoints(preproc, n_valid);

    // Verify both valid transformed points are present.
    bool saw_near_base = false;
    bool saw_obstacle  = false;
    for (const auto& p : pts) {
        if (std::fabs(p.x - 0.20f) < 1e-5f && std::fabs(p.y) < 1e-5f && std::fabs(p.z - 1.50f) < 1e-5f) {
            saw_near_base = true;
        }
        if (std::fabs(p.x - 3.00f) < 1e-5f && std::fabs(p.y + 2.00f) < 1e-5f && std::fabs(p.z - 0.30f) < 1e-5f) {
            saw_obstacle = true;
        }
    }
    EXPECT_TRUE(saw_near_base);
    EXPECT_TRUE(saw_obstacle);
}

TEST(CloudPreprocessorTest, ComputesExactCentroidsIn3DMortonOrderAndIsBitDeterministic) {
    CloudPreprocessor preproc(4096, nullptr);

    PreprocessConfig cfg{};
    cfg.max_range_m        = 25.0f;
    cfg.sensor_min_range_m = 0.05f;

    constexpr float kVoxel = 0.10f;
    std::vector<Point3f> input;

    // Voxel A around (-3.15, -2.05, -0.45): 3 points
    input.push_back({-3.19f, -2.09f, -0.49f});
    input.push_back({-3.15f, -2.05f, -0.45f});
    input.push_back({-3.11f, -2.01f, -0.41f});

    // Voxel B around (+4.25, +1.35, +0.85): 200 dense points (never drops even under extreme clustering)
    for (int k = 0; k < 200; ++k) {
        const float t = (static_cast<float>(k) + 0.5f) / 200.0f;  // (0, 1), mean = 0.5
        input.push_back({4.20f + 0.08f * t, 1.30f + 0.06f * t, 0.80f + 0.04f * t});
    }

    // Voxel C around (+1.05, -4.55, +2.15): 1 point
    input.push_back({1.07f, -4.53f, 2.18f});

    double ms1    = 0.0;
    double ms2    = 0.0;
    const int n1  = preproc.process(input.data(), input.size(), nullptr, cfg, kVoxel, ms1);
    ASSERT_EQ(n1, 3);
    EXPECT_EQ(preproc.lastAxisBits(), 9);  // 25.0m / 0.10m = 250 voxels/axis -> fits in 9 bits (<= 10)
    EXPECT_FALSE(preproc.used64BitMorton());
    const auto out1 = downloadPoints(preproc, n1);

    const int n2    = preproc.process(input.data(), input.size(), nullptr, cfg, kVoxel, ms2);
    ASSERT_EQ(n2, 3);
    const auto out2 = downloadPoints(preproc, n2);

    // Bit-identical across runs (0 non-deterministic atomicAdd float drift).
    EXPECT_EQ(std::memcmp(out1.data(), out2.data(), out1.size() * sizeof(Point3f)), 0);

    // Strict ascending 3D Morton Z-order check (25 m / 0.10 m -> axis_bits = 10 -> bias = 512).
    const std::uint32_t m0 = hostMorton30(out1[0].x, out1[0].y, out1[0].z, kVoxel, 512);
    const std::uint32_t m1 = hostMorton30(out1[1].x, out1[1].y, out1[1].z, kVoxel, 512);
    const std::uint32_t m2 = hostMorton30(out1[2].x, out1[2].y, out1[2].z, kVoxel, 512);
    EXPECT_LT(m0, m1);
    EXPECT_LT(m1, m2);

    // Verify exact arithmetic centroids.
    for (const auto& p : out1) {
        if (p.x < 0.0f) {
            EXPECT_NEAR(p.x, -3.15f, 1e-5f);
            EXPECT_NEAR(p.y, -2.05f, 1e-5f);
            EXPECT_NEAR(p.z, -0.45f, 1e-5f);
        } else if (p.x < 2.0f) {
            EXPECT_NEAR(p.x, 1.07f, 1e-5f);
            EXPECT_NEAR(p.y, -4.53f, 1e-5f);
            EXPECT_NEAR(p.z, 2.18f, 1e-5f);
        } else {
            EXPECT_NEAR(p.x, 4.24f, 1e-5f);
            EXPECT_NEAR(p.y, 1.33f, 1e-5f);
            EXPECT_NEAR(p.z, 0.82f, 1e-5f);
        }
    }
}

TEST(CloudPreprocessorTest, LargeCoordinateRangeExercises64BitMortonFallback) {
    CloudPreprocessor preproc(1024, nullptr);

    PreprocessConfig cfg{};
    cfg.max_range_m        = 250.0f;  // 250 m / 0.05 m = 5000 voxels/axis -> axis_bits = 14 (> 10 -> 64-bit path)
    cfg.sensor_min_range_m = 0.05f;

    const std::vector<Point3f> pts = {
        {-120.01f, 95.01f, -15.01f},
        {-120.03f, 95.03f, -15.03f},
        {110.02f, -80.04f, 20.01f},
    };

    double ms         = 0.0;
    const int n_valid = preproc.process(pts.data(), pts.size(), nullptr, cfg, 0.05f, ms);
    ASSERT_EQ(n_valid, 2);
    EXPECT_GT(preproc.lastAxisBits(), CloudPreprocessor::kFastMortonMaxAxisBits);
    EXPECT_TRUE(preproc.used64BitMorton());

    const auto out = downloadPoints(preproc, n_valid);
    EXPECT_NEAR(out[0].x, -120.02f, 1e-4f);
    EXPECT_NEAR(out[0].y, 95.02f, 1e-4f);
    EXPECT_NEAR(out[0].z, -15.02f, 1e-4f);
    EXPECT_NEAR(out[1].x, 110.02f, 1e-4f);
    EXPECT_NEAR(out[1].y, -80.04f, 1e-4f);
    EXPECT_NEAR(out[1].z, 20.01f, 1e-4f);
}

TEST(CloudPreprocessorTest, PinnedAndDeviceInputsMatchPageableBitForBit) {
    CloudPreprocessor preproc(1024, nullptr);

    PreprocessConfig cfg{};
    cfg.max_range_m        = 25.0f;
    cfg.sensor_min_range_m = 0.05f;

    const std::vector<Point3f> pts = {
        {1.01f, 2.01f, 0.51f},
        {1.03f, 2.03f, 0.53f},
        {-4.20f, 3.10f, 1.20f},
        {0.01f, 0.0f, 0.0f},  // origin filtered
    };

    double ms = 0.0;
    const int n_page = preproc.process(pts.data(), pts.size(), nullptr, cfg, 0.10f, ms, InputMemoryKind::HostPageable);
    ASSERT_EQ(n_page, 2);
    const auto out_page = downloadPoints(preproc, n_page);

    Point3f* h_pinned = nullptr;
    ASSERT_EQ(cudaMallocHost(&h_pinned, pts.size() * sizeof(Point3f)), cudaSuccess);
    std::memcpy(h_pinned, pts.data(), pts.size() * sizeof(Point3f));
    const int n_pin = preproc.process(h_pinned, pts.size(), nullptr, cfg, 0.10f, ms, InputMemoryKind::HostPinned);
    ASSERT_EQ(n_pin, n_page);
    const auto out_pin = downloadPoints(preproc, n_pin);
    EXPECT_EQ(std::memcmp(out_page.data(), out_pin.data(), out_page.size() * sizeof(Point3f)), 0);
    cudaFreeHost(h_pinned);

    Point3f* d_pts = nullptr;
    ASSERT_EQ(cudaMalloc(&d_pts, pts.size() * sizeof(Point3f)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_pts, pts.data(), pts.size() * sizeof(Point3f), cudaMemcpyHostToDevice), cudaSuccess);
    const int n_dev = preproc.process(d_pts, pts.size(), nullptr, cfg, 0.10f, ms, InputMemoryKind::DeviceOrManaged);
    ASSERT_EQ(n_dev, n_page);
    const auto out_dev = downloadPoints(preproc, n_dev);
    EXPECT_EQ(std::memcmp(out_page.data(), out_dev.data(), out_page.size() * sizeof(Point3f)), 0);
    cudaFree(d_pts);
}

}  // namespace
}  // namespace gn10::edf_matcher
