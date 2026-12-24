#include "local_tracker.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

#include "edf_texture.hpp"
#include "grid_evaluator.hpp"
#include "math_utils.hpp"

namespace gn10::edf_matcher {

namespace {

constexpr int kMinValidTrackPoints   = 20;
constexpr float kCoarseHalfStepsXy   = 6.0f;  // (kCoarseHalfStepsXy * 2 + 1)^2 each grid
constexpr float kCoarseHalfStepsZ    = 2.0f;  // (kCoarseHalfStepsZ * 2 + 1) Z grid (6DoF)
constexpr float kCoarseHalfStepsYaw  = 6.0f;  // (kCoarseHalfStepsYaw * 2 + 1) Yaw grid
constexpr float kFallbackCostRatio   = 0.65f;
constexpr float kFallbackExpandXyYaw = 2.0f;
constexpr float kFallbackExpandZ     = 1.5f;
constexpr float kFineHalfSteps       = 2.0f;  // (kFineHalfSteps * 2 + 1)^(config_.fine_levels)
constexpr float kFineShrinkXyYaw     = 5.0f;  // exact 5-way zoom per level
constexpr float kFineShrinkZRp       = 2.5f;  // overlap margin for coupled 6DoF axes
constexpr float kMinFineZRangeM      = 0.05f;

}  // namespace

MatchResult LocalTracker::track(
    GridEvaluator& evaluator,
    const EdfTexture& edf,
    const float* d_points,
    int num_points,
    const Pose6D& prior_pose
)
{
    MatchResult result{};
    result.used_points = static_cast<std::size_t>(std::max(0, num_points));
    if (!edf.valid()) {
        result.status = Status::InvalidMap;
        return result;
    }
    if (num_points < kMinValidTrackPoints) {
        result.status = Status::TooFewPoints;
        return result;
    }

    const auto t_start = std::chrono::steady_clock::now();

    const float max_dist_thresh_m =
        std::min(edf.metadata().max_dist, std::max(0.01f, config_.max_dist_thresh_m));
    const float coarse_range_xy_m = std::max(0.0f, config_.coarse_range_xy_m);
    const float coarse_step_xy_m  = coarse_range_xy_m / kCoarseHalfStepsXy;
    const float coarse_range_z_m =
        (config_.dof_mode == DofMode::Mode6DoF) ? std::max(0.0f, config_.coarse_range_z_m) : 0.0f;
    const float coarse_step_z_m           = coarse_range_z_m / kCoarseHalfStepsZ;
    const float coarse_range_yaw_rad      = std::max(0.0f, config_.coarse_range_yaw_rad);
    const float coarse_step_yaw_rad       = coarse_range_yaw_rad / kCoarseHalfStepsYaw;
    const float initial_fine_range_rp_rad = std::max(0.0f, config_.fine_range_rp_rad);
    const std::size_t fine_levels         = config_.fine_levels;

    const int point_stride =
        (config_.coarse_max_points > 0 &&
         static_cast<std::size_t>(num_points) > config_.coarse_max_points)
            ? std::max(
                  1,
                  static_cast<int>(
                      (static_cast<std::size_t>(num_points) + config_.coarse_max_points / 2) /
                      config_.coarse_max_points
                  )
              )
            : 1;

    Pose6D current_pose = prior_pose;
    float current_cost  = std::numeric_limits<float>::max();
    if (config_.dof_mode == DofMode::Mode3DoF) {
        current_pose.roll  = 0.0f;
        current_pose.pitch = 0.0f;
    }

    // Stage 1: Coarse parallel grid
    GridSpec coarse_grid{};
    coarse_grid.center               = current_pose;
    coarse_grid.range_x_m            = coarse_range_xy_m;
    coarse_grid.range_y_m            = coarse_range_xy_m;
    coarse_grid.step_xy_m            = coarse_step_xy_m;
    coarse_grid.range_z_m            = coarse_range_z_m;
    coarse_grid.step_z_m             = coarse_step_z_m;
    coarse_grid.range_yaw_rad        = coarse_range_yaw_rad;
    coarse_grid.step_yaw_rad         = coarse_step_yaw_rad;
    coarse_grid.max_dist_thresh_m    = max_dist_thresh_m;
    coarse_grid.distance_weight_r0_m = config_.distance_weight_r0_m;
    coarse_grid.point_stride         = point_stride;

    Pose6D best_coarse_pose = current_pose;
    float best_coarse_cost  = std::numeric_limits<float>::max();
    bool succeeded          = evaluator.evaluate(
        edf, d_points, num_points, coarse_grid, best_coarse_pose, best_coarse_cost
    );
    if (!succeeded) {
        result.status = Status::MatchFailed;
        return result;
    }

    // Adaptive Fallback: compare UNGATED coarse costs before Fine gating
    const float delta_x_m     = std::abs(best_coarse_pose.x - prior_pose.x);
    const float delta_y_m     = std::abs(best_coarse_pose.y - prior_pose.y);
    const float delta_yaw_rad = std::abs(normalizeAngle(best_coarse_pose.yaw - prior_pose.yaw));
    const bool hit_search_boundary =
        (delta_x_m >= coarse_range_xy_m - 0.5f * coarse_step_xy_m) ||
        (delta_y_m >= coarse_range_xy_m - 0.5f * coarse_step_xy_m) ||
        (delta_yaw_rad >= coarse_range_yaw_rad - 0.5f * coarse_step_yaw_rad);

    float selected_step_xy_m    = coarse_step_xy_m;
    float selected_step_yaw_rad = coarse_step_yaw_rad;
    float selected_step_z_m     = coarse_step_z_m;

    if (hit_search_boundary || best_coarse_cost > kFallbackCostRatio * max_dist_thresh_m) {
        GridSpec fallback_grid      = coarse_grid;
        fallback_grid.step_xy_m     = coarse_step_xy_m * kFallbackExpandXyYaw;
        fallback_grid.range_x_m     = coarse_range_xy_m * kFallbackExpandXyYaw;
        fallback_grid.range_y_m     = coarse_range_xy_m * kFallbackExpandXyYaw;
        fallback_grid.step_yaw_rad  = coarse_step_yaw_rad * kFallbackExpandXyYaw;
        fallback_grid.range_yaw_rad = coarse_range_yaw_rad * kFallbackExpandXyYaw;
        fallback_grid.step_z_m      = coarse_step_z_m * kFallbackExpandZ;
        fallback_grid.range_z_m     = coarse_range_z_m * kFallbackExpandZ;

        Pose6D fallback_pose = current_pose;
        float fallback_cost  = std::numeric_limits<float>::max();
        if (evaluator.evaluate(
                edf, d_points, num_points, fallback_grid, fallback_pose, fallback_cost
            ) &&
            fallback_cost < best_coarse_cost) {
            best_coarse_pose          = fallback_pose;
            best_coarse_cost          = fallback_cost;
            selected_step_xy_m        = fallback_grid.step_xy_m;
            selected_step_yaw_rad     = fallback_grid.step_yaw_rad;
            selected_step_z_m         = fallback_grid.step_z_m;
            result.fallback_triggered = true;
        }
    }

    // Stage 2: Zero-Sync GPU-Resident Alternating SplitGrid Cascade
    current_pose = best_coarse_pose;
    current_cost = best_coarse_cost;
    if (!evaluator.beginPipeline(
            d_points, num_points, config_.distance_weight_r0_m, current_pose, current_cost
        )) {
        result.status = Status::MatchFailed;
        return result;
    }

    if (config_.dof_mode == DofMode::Mode3DoF) {
        if (config_.fine_inlier_gating) {
            succeeded = evaluator.enqueueInlierGate(edf, max_dist_thresh_m);
        }
        float fine_step_xy_m    = selected_step_xy_m;
        float fine_step_yaw_rad = selected_step_yaw_rad;
        for (std::size_t level = 0; level < fine_levels && succeeded; ++level) {
            fine_step_xy_m /= kFineShrinkXyYaw;
            fine_step_yaw_rad /= kFineShrinkXyYaw;
            GridSpec fine_grid_xy_yaw{};
            fine_grid_xy_yaw.range_x_m         = kFineHalfSteps * fine_step_xy_m;
            fine_grid_xy_yaw.range_y_m         = kFineHalfSteps * fine_step_xy_m;
            fine_grid_xy_yaw.step_xy_m         = fine_step_xy_m;
            fine_grid_xy_yaw.range_yaw_rad     = kFineHalfSteps * fine_step_yaw_rad;
            fine_grid_xy_yaw.step_yaw_rad      = fine_step_yaw_rad;
            fine_grid_xy_yaw.max_dist_thresh_m = max_dist_thresh_m;
            succeeded                          = evaluator.enqueueStage(edf, fine_grid_xy_yaw);
        }
    } else {
        float fine_step_xy_m    = selected_step_xy_m;
        float fine_step_yaw_rad = selected_step_yaw_rad;
        float fine_range_z_m    = std::max(kMinFineZRangeM, selected_step_z_m);
        float fine_range_rp_rad = initial_fine_range_rp_rad;
        for (std::size_t level = 0; level < fine_levels && succeeded; ++level) {
            const float level_step_z_m    = fine_range_z_m / kFineShrinkZRp;
            const float level_step_rp_rad = fine_range_rp_rad / kFineShrinkZRp;
            GridSpec fine_grid_z_rp{};
            fine_grid_z_rp.range_z_m         = kFineHalfSteps * level_step_z_m;
            fine_grid_z_rp.step_z_m          = level_step_z_m;
            fine_grid_z_rp.range_rp_rad      = kFineHalfSteps * level_step_rp_rad;
            fine_grid_z_rp.step_rp_rad       = level_step_rp_rad;
            fine_grid_z_rp.max_dist_thresh_m = max_dist_thresh_m;
            succeeded                        = evaluator.enqueueStage(edf, fine_grid_z_rp);

            if (level == 0 && succeeded && config_.fine_inlier_gating) {
                succeeded = evaluator.enqueueInlierGate(edf, max_dist_thresh_m);
            }

            fine_step_xy_m /= kFineShrinkXyYaw;
            fine_step_yaw_rad /= kFineShrinkXyYaw;
            if (succeeded) {
                GridSpec fine_grid_xy_yaw{};
                fine_grid_xy_yaw.range_x_m         = kFineHalfSteps * fine_step_xy_m;
                fine_grid_xy_yaw.range_y_m         = kFineHalfSteps * fine_step_xy_m;
                fine_grid_xy_yaw.step_xy_m         = fine_step_xy_m;
                fine_grid_xy_yaw.range_yaw_rad     = kFineHalfSteps * fine_step_yaw_rad;
                fine_grid_xy_yaw.step_yaw_rad      = fine_step_yaw_rad;
                fine_grid_xy_yaw.max_dist_thresh_m = max_dist_thresh_m;
                succeeded                          = evaluator.enqueueStage(edf, fine_grid_xy_yaw);
            }
            fine_range_z_m    = level_step_z_m;
            fine_range_rp_rad = level_step_rp_rad;
        }
    }

    int inlier_count = num_points;
    if (succeeded) {
        succeeded = evaluator.finishPipeline(current_pose, current_cost, inlier_count);
    }

    const auto t_end = std::chrono::steady_clock::now();
    result.match_ms  = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    result.pose      = current_pose;
    result.cost      = current_cost;
    result.inlier_ratio =
        static_cast<float>(inlier_count) / static_cast<float>(std::max(1, num_points));
    result.status = succeeded ? Status::Ok : Status::MatchFailed;
    return result;
}

}  // namespace gn10::edf_matcher
