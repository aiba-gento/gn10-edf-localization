#include "global_searcher.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "edf_texture.hpp"
#include "grid_evaluator.hpp"
#include "local_tracker.hpp"
#include "math_utils.hpp"

namespace gn10::edf_matcher {

namespace {

constexpr int kMinValidGlobalSearchPoints    = 20;
constexpr int kGlobalSearchTargetPoints      = 1000;
constexpr float kPi                          = 3.14159265f;
constexpr float kMinNmsDistanceXyM           = 1.5f;
constexpr float kNmsDistanceStepScale        = 1.2f;
constexpr float kNmsAngleYawRad              = 0.45f;
constexpr float kIntermediateStepXyScale     = 0.35f;
constexpr float kMinIntermediateStepYawRad   = 0.05f;
constexpr float kIntermediateStepYawScale    = 0.5f;

std::vector<Pose6D> extractTopKNms(
    const GridSpec& spec,
    const std::vector<float>& costs,
    std::size_t top_k,
    float nms_dist_xy_m,
    float nms_angle_yaw_rad
)
{
    std::vector<int> sorted_indices(costs.size());
    std::iota(sorted_indices.begin(), sorted_indices.end(), 0);
    std::sort(
        sorted_indices.begin(),
        sorted_indices.end(),
        [&costs](int a, int b) { return costs[a] < costs[b]; }
    );

    std::vector<Pose6D> selected_poses;
    selected_poses.reserve(top_k);
    for (int flat_index : sorted_indices) {
        if (!std::isfinite(costs[static_cast<std::size_t>(flat_index)])) continue;
        const Pose6D candidate = GridEvaluator::indexToPose(spec, flat_index);
        bool suppressed        = false;
        for (const auto& selected : selected_poses) {
            if (std::hypot(candidate.x - selected.x, candidate.y - selected.y) < nms_dist_xy_m &&
                std::abs(normalizeAngle(candidate.yaw - selected.yaw)) < nms_angle_yaw_rad) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            selected_poses.push_back(candidate);
            if (selected_poses.size() >= top_k) break;
        }
    }
    return selected_poses;
}

}  // namespace

GlobalSearchResult GlobalSearcher::relocalize(
    GridEvaluator& evaluator,
    LocalTracker& tracker,
    const std::vector<EdfTexture>& levels,
    const float* d_points,
    int num_points,
    const GlobalSearchConfig& search_config
)
{
    GlobalSearchResult result{};
    if (levels.empty()) {
        result.status = Status::InvalidMap;
        return result;
    }
    if (num_points < kMinValidGlobalSearchPoints) {
        result.status = Status::TooFewPoints;
        return result;
    }

    const auto t_start = std::chrono::steady_clock::now();
    const int point_stride =
        (num_points > kGlobalSearchTargetPoints)
            ? std::max(
                  1,
                  (num_points + kGlobalSearchTargetPoints / 2) / kGlobalSearchTargetPoints
              )
            : 1;

    const EdfTexture& coarsest_edf = levels.front();
    GridSpec coarsest_grid{};
    coarsest_grid.center.x             = 0.5f * (search_config.min_x_m + search_config.max_x_m);
    coarsest_grid.center.y             = 0.5f * (search_config.min_y_m + search_config.max_y_m);
    coarsest_grid.center.z             = search_config.z_center_m;
    coarsest_grid.range_x_m            = 0.5f * (search_config.max_x_m - search_config.min_x_m);
    coarsest_grid.range_y_m            = 0.5f * (search_config.max_y_m - search_config.min_y_m);
    coarsest_grid.step_xy_m            = search_config.step_xy_m;
    coarsest_grid.range_z_m            = search_config.z_range_m;
    coarsest_grid.step_z_m             = (search_config.z_range_m > 1e-4f) ? search_config.z_step_m : 1.0f;
    coarsest_grid.range_yaw_rad        = kPi;
    coarsest_grid.step_yaw_rad         = search_config.step_yaw_rad;
    coarsest_grid.max_dist_thresh_m    = coarsest_edf.metadata().max_dist;
    coarsest_grid.distance_weight_r0_m = config_.distance_weight_r0_m;
    coarsest_grid.point_stride         = point_stride;

    std::vector<float> all_costs;
    Pose6D coarsest_best_pose{};
    float coarsest_best_cost = std::numeric_limits<float>::max();
    const bool coarsest_ok   = evaluator.evaluate(
        coarsest_edf,
        d_points,
        num_points,
        coarsest_grid,
        coarsest_best_pose,
        coarsest_best_cost,
        &all_costs
    );
    result.total_candidates = all_costs.size();

    const auto t_coarse = std::chrono::steady_clock::now();
    result.coarse_ms    = std::chrono::duration<double, std::milli>(t_coarse - t_start).count();
    if (!coarsest_ok || all_costs.empty()) {
        result.status = Status::MatchFailed;
        return result;
    }

    const float nms_dist_xy_m =
        std::max(kMinNmsDistanceXyM, search_config.step_xy_m * kNmsDistanceStepScale);
    const std::size_t initial_top_k =
        (levels.size() > 1) ? (search_config.top_k * 2) : search_config.top_k;
    std::vector<Pose6D> candidates =
        extractTopKNms(coarsest_grid, all_costs, initial_top_k, nms_dist_xy_m, kNmsAngleYawRad);

    // Intermediate pyramid levels
    float prev_step_xy_m    = search_config.step_xy_m;
    float prev_step_yaw_rad = search_config.step_yaw_rad;
    for (std::size_t level = 1; level + 1 < levels.size(); ++level) {
        const EdfTexture& level_edf = levels[level];
        const float level_step_xy_m =
            std::max(level_edf.metadata().resolution, prev_step_xy_m * kIntermediateStepXyScale);
        const float level_step_yaw_rad =
            std::max(kMinIntermediateStepYawRad, prev_step_yaw_rad * kIntermediateStepYawScale);

        std::vector<std::pair<Pose6D, float>> level_scored_poses;
        for (const auto& candidate_pose : candidates) {
            GridSpec level_grid{};
            level_grid.center    = candidate_pose;
            level_grid.range_x_m = prev_step_xy_m;
            level_grid.range_y_m = prev_step_xy_m;
            level_grid.step_xy_m = level_step_xy_m;
            level_grid.range_z_m =
                (search_config.z_range_m > 1e-4f) ? search_config.z_step_m : 0.0f;
            level_grid.step_z_m =
                (search_config.z_range_m > 1e-4f) ? (0.5f * search_config.z_step_m) : 1.0f;
            level_grid.range_yaw_rad        = prev_step_yaw_rad;
            level_grid.step_yaw_rad         = level_step_yaw_rad;
            level_grid.max_dist_thresh_m    = level_edf.metadata().max_dist;
            level_grid.distance_weight_r0_m = config_.distance_weight_r0_m;
            level_grid.point_stride         = point_stride;

            Pose6D refined_pose{};
            float refined_cost = std::numeric_limits<float>::max();
            if (evaluator.evaluate(
                    level_edf, d_points, num_points, level_grid, refined_pose, refined_cost
                )) {
                level_scored_poses.push_back({refined_pose, refined_cost});
            }
        }
        std::sort(
            level_scored_poses.begin(),
            level_scored_poses.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; }
        );
        candidates.clear();
        const std::size_t keep_count = std::min(level_scored_poses.size(), search_config.top_k);
        for (std::size_t i = 0; i < keep_count; ++i) {
            candidates.push_back(level_scored_poses[i].first);
        }
        prev_step_xy_m    = level_step_xy_m;
        prev_step_yaw_rad = level_step_yaw_rad;
    }

    // Finest level refinement
    const EdfTexture& finest_edf = levels.back();
    std::vector<std::pair<Pose6D, float>> refined_poses;
    for (const auto& candidate_pose : candidates) {
        const MatchResult match_result =
            tracker.track(evaluator, finest_edf, d_points, num_points, candidate_pose);
        if (match_result) {
            refined_poses.push_back({match_result.pose, match_result.cost});
        }
    }
    std::sort(
        refined_poses.begin(),
        refined_poses.end(),
        [](const auto& a, const auto& b) { return a.second < b.second; }
    );

    const auto t_end = std::chrono::steady_clock::now();
    result.refine_ms = std::chrono::duration<double, std::milli>(t_end - t_coarse).count();
    result.total_ms  = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (!refined_poses.empty()) {
        result.pose        = refined_poses[0].first;
        result.cost        = refined_poses[0].second;
        result.second_cost = (refined_poses.size() >= 2) ? refined_poses[1].second : 1e9f;
        result.status      = Status::Ok;
    }
    return result;
}

}  // namespace gn10::edf_matcher
