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
    const EdfBuildConfig valid_cfg{0.1f, 1.0f, 0.5f};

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
    EXPECT_FALSE(buildEdf(non_finite.data(), non_finite.size(), valid_cfg, out_path));

    EXPECT_FALSE(buildEdf(&valid_point, 1, valid_cfg, "/nonexistent_gn10_dir/out.edf8"));
}