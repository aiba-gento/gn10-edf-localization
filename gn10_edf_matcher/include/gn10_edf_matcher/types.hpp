#pragma once

#include <cstddef>
#include <cstdint>

namespace gn10::edf_matcher {

struct Point3f {
    float x{0.0f};
    float y{0.0f};
    float z{0.0f};
};

struct Pose6D {
    float x{0.0f};
    float y{0.0f};
    float z{0.0f};
    float roll{0.0f};
    float pitch{0.0f};
    float yaw{0.0f};
};

enum class DofMode : std::uint8_t {
    Mode3DoF = 0,
    Mode6DoF = 1,
};

enum class Status : std::uint8_t {
    Ok           = 0,
    InvalidMap   = 1,
    EmptyCloud   = 2,
    TooFewPoints = 3,
    MatchFailed  = 4,
};

#pragma pack(push, 1)
struct EdfMetadata {
    float resolution{0.05f};
    std::int32_t size_x{0};
    std::int32_t size_y{0};
    std::int32_t size_z{0};
    float min_x{0.0f};
    float min_y{0.0f};
    float min_z{0.0f};
    float max_dist{0.5f};
};
#pragma pack(pop)
static_assert(sizeof(EdfMetadata) == 32, "EdfMetadata must be exactly 32 bytes for .edf8 format");

struct PreprocessConfig {
    float max_range_m{25.0f};
    // Filter sensor-frame (0,0,0) non-returns [m]
    float sensor_min_range_m{0.15f};
    // <= 0 => auto-match EDF resolution [m]
    float voxel_size_m{0.0f};
    std::size_t max_points{200000};
};

struct TrackConfig {
    DofMode dof_mode{DofMode::Mode6DoF};
    // Distance decay w = 1 / (1 + (r / r0)^2); <= 0 disables [m]
    float distance_weight_r0_m{10.0f};
    // Clipped L1 saturation threshold [m] (capped at edf.max_dist)
    float max_dist_thresh_m{0.25f};
    // Post-Level-0 Fine Inlier Gating (Trimmed-EDF, Clipped L1)
    bool fine_inlier_gating{true};
    // Cap Coarse points for real-time budget
    std::size_t coarse_max_points{4000};

    // Coarse search half-ranges (grid step = range / half_steps)
    float coarse_range_xy_m{0.36f};
    float coarse_range_z_m{0.20f};
    float coarse_range_yaw_rad{0.18f};
    // Initial Roll/Pitch half-range for 6DoF fine cascade [rad]
    float fine_range_rp_rad{0.06f};
    // Number of fine refinement cascade levels (tune for GPU budget vs accuracy)
    std::size_t fine_levels{3};
};

struct MatcherConfig {
    PreprocessConfig preprocess{};
    TrackConfig track{};
};

struct MatchResult {
    Status status{Status::MatchFailed};
    Pose6D pose{};
    float cost{1e9f};
    float inlier_ratio{0.0f};
    bool fallback_triggered{false};
    std::size_t input_points{0};
    std::size_t used_points{0};
    double preprocess_ms{0.0};
    double match_ms{0.0};
    double total_ms{0.0};

    explicit operator bool() const
    {
        return status == Status::Ok;
    }
};

struct GlobalSearchConfig {
    float min_x_m{-15.0f};
    float max_x_m{15.0f};
    float min_y_m{-15.0f};
    float max_y_m{15.0f};
    float z_center_m{0.0f};
    float z_range_m{0.0f};
    float z_step_m{0.5f};
    float roll_rad{0.0f};
    float pitch_rad{0.0f};
    float step_xy_m{2.0f};
    float step_yaw_rad{0.15f};
    std::size_t top_k{8};
};

struct GlobalSearchResult {
    Status status{Status::MatchFailed};
    Pose6D pose{};
    float cost{1e9f};
    float second_cost{1e9f};
    double coarse_ms{0.0};
    double refine_ms{0.0};
    double total_ms{0.0};
    std::size_t total_candidates{0};

    explicit operator bool() const
    {
        return status == Status::Ok;
    }
};

struct EdfBuildConfig {
    float resolution_m{0.10f};
    float max_dist_m{1.0f};
    float padding_m{2.0f};
};

}  // namespace gn10::edf_matcher
