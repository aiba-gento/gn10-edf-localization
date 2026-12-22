#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "edf_io.hpp"
#include "gn10_edf_matcher/edf_builder.hpp"
#include "gn10_edf_matcher/types.hpp"

using namespace gn10::edf_matcher;

namespace {

struct VoxelCoord {
    int x;
    int y;
    int z;
};

float decodeDistanceMeters(const EdfUint8Volume& vol, int vx, int vy, int vz)
{
    const std::size_t idx = static_cast<std::size_t>(vx) +
                            static_cast<std::size_t>(vy) * vol.header.size_x +
                            static_cast<std::size_t>(vz) * vol.header.size_x * vol.header.size_y;
    return (static_cast<float>(vol.data[idx]) / 255.0f) * vol.header.max_dist;
}

int toVoxelIndex(float coord, float origin, float resolution_m)
{
    return static_cast<int>(std::floor((coord - origin) / resolution_m));
}

void expectMatchesBruteForce(
    const EdfUint8Volume& vol,
    const std::vector<VoxelCoord>& seeds,
    const EdfBuildConfig& cfg,
    bool require_clamped_max = true
)
{
    // One uint8 quantization step (0..255) plus a small margin for float rounding error.
    const float quant_tolerance_m = (cfg.max_dist_m / 255.0f) + 1e-4f;
    bool saw_clamped_max          = false;

    for (int vz = 0; vz < vol.header.size_z; ++vz) {
        for (int vy = 0; vy < vol.header.size_y; ++vy) {
            for (int vx = 0; vx < vol.header.size_x; ++vx) {
                float min_sq = std::numeric_limits<float>::max();
                for (const auto& s : seeds) {
                    const float dx = static_cast<float>(vx - s.x);
                    const float dy = static_cast<float>(vy - s.y);
                    const float dz = static_cast<float>(vz - s.z);
                    min_sq         = std::min(min_sq, dx * dx + dy * dy + dz * dz);
                }

                const float raw_dist_m = std::sqrt(min_sq) * cfg.resolution_m;
                const float expected   = std::min(raw_dist_m, cfg.max_dist_m);
                const float actual     = decodeDistanceMeters(vol, vx, vy, vz);
                EXPECT_NEAR(actual, expected, quant_tolerance_m);

                // Skip boundary voxels that may fall just below max_dist due to rounding.
                if (raw_dist_m > cfg.max_dist_m + cfg.resolution_m) {
                    saw_clamped_max = true;
                    EXPECT_FLOAT_EQ(actual, cfg.max_dist_m);
                }
            }
        }
    }

    if (require_clamped_max) {
        EXPECT_TRUE(saw_clamped_max);
    }
}

class EdfBuilderTest : public ::testing::Test
{
protected:
    std::string makeTempPath(const std::string& name)
    {
        const auto path = (std::filesystem::temp_directory_path() / name).string();
        temp_files_.push_back(path);
        return path;
    }

    void TearDown() override
    {
        for (const auto& path : temp_files_) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }

private:
    std::vector<std::string> temp_files_;
};

}  // namespace

TEST_F(EdfBuilderTest, InvalidInputsReturnFalse)
{
    const std::string out_path = makeTempPath("gn10_edf_builder_invalid.edf8");
    const Point3f valid_point{0.0f, 0.0f, 0.0f};
    EdfBuildConfig valid_cfg{};
    valid_cfg.resolution_m = 0.1f;
    valid_cfg.max_dist_m   = 1.0f;
    valid_cfg.padding_m    = 0.5f;

    EXPECT_FALSE(buildEdf(nullptr, 1, valid_cfg, out_path));
    EXPECT_FALSE(buildEdf(&valid_point, 0, valid_cfg, out_path));

    EdfBuildConfig bad_res = valid_cfg;
    bad_res.resolution_m   = 0.0f;
    EXPECT_FALSE(buildEdf(&valid_point, 1, bad_res, out_path));

    EdfBuildConfig bad_max_dist = valid_cfg;
    bad_max_dist.max_dist_m     = -1.0f;
    EXPECT_FALSE(buildEdf(&valid_point, 1, bad_max_dist, out_path));

    const float nan_val                   = std::numeric_limits<float>::quiet_NaN();
    const float inf_val                   = std::numeric_limits<float>::infinity();
    const std::vector<Point3f> non_finite = {
        {nan_val,    0.0f,     0.0f},
        {   0.0f, inf_val,     0.0f},
        {   0.0f,    0.0f, -inf_val},
    };
    // Fails when all input points are non-finite (no valid points remain).
    EXPECT_FALSE(buildEdf(non_finite.data(), non_finite.size(), valid_cfg, out_path));

    EXPECT_FALSE(buildEdf(&valid_point, 1, valid_cfg, "/nonexistent_gn10_dir/out.edf8"));
}

TEST_F(EdfBuilderTest, SinglePointMatchesExact3DEuclideanDistanceAndClampsAtMaxDist)
{
    const std::string out_path = makeTempPath("gn10_edf_builder_single.edf8");
    const Point3f seed{0.5f, -0.3f, 0.2f};
    EdfBuildConfig cfg{};
    cfg.resolution_m = 0.1f;
    cfg.max_dist_m   = 0.6f;
    cfg.padding_m    = 0.8f;

    ASSERT_TRUE(buildEdf(&seed, 1, cfg, out_path));

    EdfUint8Volume vol;
    ASSERT_TRUE(loadEdfUint8Binary(out_path, vol));
    EXPECT_FLOAT_EQ(vol.header.resolution, cfg.resolution_m);
    EXPECT_FLOAT_EQ(vol.header.max_dist, cfg.max_dist_m);

    const int seed_x = toVoxelIndex(seed.x, vol.header.min_x, cfg.resolution_m);
    const int seed_y = toVoxelIndex(seed.y, vol.header.min_y, cfg.resolution_m);
    const int seed_z = toVoxelIndex(seed.z, vol.header.min_z, cfg.resolution_m);
    ASSERT_GE(seed_x, 0);
    ASSERT_LT(seed_x, vol.header.size_x);
    ASSERT_GE(seed_y, 0);
    ASSERT_LT(seed_y, vol.header.size_y);
    ASSERT_GE(seed_z, 0);
    ASSERT_LT(seed_z, vol.header.size_z);

    EXPECT_FLOAT_EQ(decodeDistanceMeters(vol, seed_x, seed_y, seed_z), 0.0f);

    const std::vector<VoxelCoord> seeds{
        {seed_x, seed_y, seed_z}
    };
    expectMatchesBruteForce(vol, seeds, cfg);
}

TEST_F(EdfBuilderTest, NonCubicMultiPointMatchesBruteForceAndExercisesEnvelope)
{
    const std::string out_path        = makeTempPath("gn10_edf_builder_noncubic.edf8");
    const std::vector<Point3f> points = {
        {0.0f, 0.0f, 0.0f},
        {0.9f, 0.0f, 0.0f},
        {0.3f, 0.5f, 0.2f},
        {0.6f, 0.2f, 0.2f},
    };
    EdfBuildConfig cfg{};
    cfg.resolution_m = 0.1f;
    cfg.max_dist_m   = 1.5f;
    cfg.padding_m    = 0.2f;

    ASSERT_TRUE(buildEdf(points.data(), points.size(), cfg, out_path));

    EdfUint8Volume vol;
    ASSERT_TRUE(loadEdfUint8Binary(out_path, vol));
    // Require distinct axis sizes to catch stride or axis mix-ups.
    ASSERT_NE(vol.header.size_x, vol.header.size_y);
    ASSERT_NE(vol.header.size_y, vol.header.size_z);
    ASSERT_NE(vol.header.size_x, vol.header.size_z);

    std::vector<VoxelCoord> seeds;
    seeds.reserve(points.size());
    for (const auto& p : points) {
        seeds.push_back({
            toVoxelIndex(p.x, vol.header.min_x, cfg.resolution_m),
            toVoxelIndex(p.y, vol.header.min_y, cfg.resolution_m),
            toVoxelIndex(p.z, vol.header.min_z, cfg.resolution_m),
        });
    }

    expectMatchesBruteForce(vol, seeds, cfg, false);
}

TEST_F(EdfBuilderTest, IgnoresNonFinitePointsInInput)
{
    const std::string clean_path = makeTempPath("gn10_edf_builder_clean.edf8");
    const std::string dirty_path = makeTempPath("gn10_edf_builder_dirty.edf8");

    EdfBuildConfig cfg{};
    cfg.resolution_m = 0.1f;
    cfg.max_dist_m   = 1.0f;
    cfg.padding_m    = 0.3f;

    const std::vector<Point3f> clean_points = {
        {0.0f, 0.0f, 0.0f},
        {0.4f, 0.2f, 0.1f},
    };

    // Inject non-finite values on each axis so missing per-axis checks are caught.
    constexpr float kNan              = std::numeric_limits<float>::quiet_NaN();
    constexpr float kInf              = std::numeric_limits<float>::infinity();
    std::vector<Point3f> dirty_points = clean_points;
    dirty_points.push_back({kNan, 1.0f, 2.0f});
    dirty_points.push_back({1.0f, kInf, 2.0f});
    dirty_points.push_back({1.0f, 2.0f, -kInf});

    ASSERT_TRUE(buildEdf(clean_points.data(), clean_points.size(), cfg, clean_path));
    ASSERT_TRUE(buildEdf(dirty_points.data(), dirty_points.size(), cfg, dirty_path));

    EdfUint8Volume clean_vol;
    EdfUint8Volume dirty_vol;
    ASSERT_TRUE(loadEdfUint8Binary(clean_path, clean_vol));
    ASSERT_TRUE(loadEdfUint8Binary(dirty_path, dirty_vol));

    // Verify both AABB sizing (CPU) and splatted distance data (GPU) match identically.
    EXPECT_EQ(dirty_vol.header.size_x, clean_vol.header.size_x);
    EXPECT_EQ(dirty_vol.header.size_y, clean_vol.header.size_y);
    EXPECT_EQ(dirty_vol.header.size_z, clean_vol.header.size_z);
    EXPECT_FLOAT_EQ(dirty_vol.header.min_x, clean_vol.header.min_x);
    EXPECT_FLOAT_EQ(dirty_vol.header.min_y, clean_vol.header.min_y);
    EXPECT_FLOAT_EQ(dirty_vol.header.min_z, clean_vol.header.min_z);
    EXPECT_EQ(dirty_vol.data, clean_vol.data);
}

TEST_F(EdfBuilderTest, MultiBatchGridMatchesExactDistanceAcrossBatchBoundaries)
{
    const std::string out_path = makeTempPath("gn10_edf_builder_multibatch.edf8");

    // 30 m x 30 m x 0.1 m slab at 0.1 m resolution -> ~305 x 305 x 5 (~465k voxels, ~93k Z-lines),
    // which exceeds the 96 MiB workspace batch limit (~27k lines/batch) and exercises multiple
    // batches including a partial tail batch.
    const std::vector<Point3f> points = {
        { 0.0f,  0.0f, 0.0f},
        {30.0f, 30.0f, 0.1f},
    };

    EdfBuildConfig cfg{};
    cfg.resolution_m = 0.1f;
    cfg.max_dist_m   = 2.0f;
    cfg.padding_m    = 0.2f;

    ASSERT_TRUE(buildEdf(points.data(), points.size(), cfg, out_path));

    EdfUint8Volume vol;
    ASSERT_TRUE(loadEdfUint8Binary(out_path, vol));
    ASSERT_GT(vol.header.size_x * vol.header.size_y, 80000);

    std::vector<VoxelCoord> seeds;
    seeds.reserve(points.size());
    for (const auto& p : points) {
        seeds.push_back({
            toVoxelIndex(p.x, vol.header.min_x, cfg.resolution_m),
            toVoxelIndex(p.y, vol.header.min_y, cfg.resolution_m),
            toVoxelIndex(p.z, vol.header.min_z, cfg.resolution_m),
        });
    }

    expectMatchesBruteForce(vol, seeds, cfg);
}