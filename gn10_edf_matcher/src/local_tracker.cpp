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
    MatchResult res{};
    res.used_points = num_points;
    if (!edf.valid()) {
        res.status = Status::InvalidMap;
        return res;
    }
    if (num_points < kMinValidTrackPoints) {
        res.status = Status::TooFewPoints;
        return res;
    }

    const auto t_start = std::chrono::steady_clock::now();

    const float eff_m =
        std::min(edf.metadata().max_dist, std::max(0.01f, config_.max_dist_thresh_m));
    const float eff_range_xy = std::max(0.0f, config_.coarse_range_xy_m);
    const float eff_step_xy  = eff_range_xy / kCoarseHalfStepsXy;
    const float eff_range_z =
        (config_.dof_mode == DofMode::Mode6DoF) ? std::max(0.0f, config_.coarse_range_z_m) : 0.0f;
    const float eff_step_z        = eff_range_z / kCoarseHalfStepsZ;
    const float eff_range_yaw     = std::max(0.0f, config_.coarse_range_yaw_rad);
    const float eff_step_yaw      = eff_range_yaw / kCoarseHalfStepsYaw;
    const float eff_rp_init       = std::max(0.0f, config_.fine_range_rp_rad);
    const std::size_t fine_levels = config_.fine_levels;

    const int stride =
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

    // Coarse parallel grid
    GridSpec coarse{};
    coarse.center               = current_pose;
    coarse.range_x_m            = eff_range_xy;
    coarse.range_y_m            = eff_range_xy;
    coarse.step_xy_m            = eff_step_xy;
    coarse.range_z_m            = eff_range_z;
    coarse.step_z_m             = eff_step_z;
    coarse.range_yaw_rad        = eff_range_yaw;
    coarse.step_yaw_rad         = eff_step_yaw;
    coarse.max_dist_thresh_m    = eff_m;
    coarse.distance_weight_r0_m = config_.distance_weight_r0_m;
    coarse.point_stride         = stride;

    Pose6D best_coarse     = current_pose;
    float best_coarse_cost = std::numeric_limits<float>::max();
    bool ok = evaluator.evaluate(edf, d_points, num_points, coarse, best_coarse, best_coarse_cost);
    if (!ok) {
        res.status = Status::MatchFailed;
        return res;
    }

    // Compare UNGATED coarse costs before Fine gating
    const float dx_hit   = std::abs(best_coarse.x - prior_pose.x);
    const float dy_hit   = std::abs(best_coarse.y - prior_pose.y);
    const float dyaw_hit = std::abs(normalizeAngle(best_coarse.yaw - prior_pose.yaw));
    const bool hit_bound = (dx_hit >= eff_range_xy - 0.5f * eff_step_xy) ||
                           (dy_hit >= eff_range_xy - 0.5f * eff_step_xy) ||
                           (dyaw_hit >= eff_range_yaw - 0.5f * eff_step_yaw);

    float chosen_sxy  = eff_step_xy;
    float chosen_syaw = eff_step_yaw;
    float chosen_sz   = eff_step_z;

    if (hit_bound || best_coarse_cost > kFallbackCostRatio * eff_m) {
        GridSpec fb      = coarse;
        fb.step_xy_m     = eff_step_xy * kFallbackExpandXyYaw;
        fb.range_x_m     = eff_range_xy * kFallbackExpandXyYaw;
        fb.range_y_m     = eff_range_xy * kFallbackExpandXyYaw;
        fb.step_yaw_rad  = eff_step_yaw * kFallbackExpandXyYaw;
        fb.range_yaw_rad = eff_range_yaw * kFallbackExpandXyYaw;
        fb.step_z_m      = eff_step_z * kFallbackExpandZ;
        fb.range_z_m     = eff_range_z * kFallbackExpandZ;

        Pose6D fb_pose = current_pose;
        float fb_cost  = std::numeric_limits<float>::max();
        if (evaluator.evaluate(edf, d_points, num_points, fb, fb_pose, fb_cost) &&
            fb_cost < best_coarse_cost) {
            best_coarse            = fb_pose;
            best_coarse_cost       = fb_cost;
            chosen_sxy             = fb.step_xy_m;
            chosen_syaw            = fb.step_yaw_rad;
            chosen_sz              = fb.step_z_m;
            res.fallback_triggered = true;
        }
    }

    // Zero-Sync GPU-Resident Alternating SplitGrid Cascade
    current_pose = best_coarse;
    current_cost = best_coarse_cost;
    if (!evaluator.beginPipeline(
            d_points, num_points, config_.distance_weight_r0_m, current_pose, current_cost
        )) {
        res.status = Status::MatchFailed;
        return res;
    }

    if (config_.dof_mode == DofMode::Mode3DoF) {
        if (config_.fine_inlier_gating) {
            ok = evaluator.enqueueInlierGate(edf, eff_m);
        }
        float fxy = chosen_sxy, fyaw = chosen_syaw;
        for (std::size_t lv = 0; lv < fine_levels && ok; ++lv) {
            fxy /= kFineShrinkXyYaw;
            fyaw /= kFineShrinkXyYaw;
            GridSpec gs{};
            gs.range_x_m         = kFineHalfSteps * fxy;
            gs.range_y_m         = kFineHalfSteps * fxy;
            gs.step_xy_m         = fxy;
            gs.range_yaw_rad     = kFineHalfSteps * fyaw;
            gs.step_yaw_rad      = fyaw;
            gs.max_dist_thresh_m = eff_m;
            ok                   = evaluator.enqueueStage(edf, gs);
        }
    } else {
        float fxy = chosen_sxy, fyaw = chosen_syaw;
        float fz  = std::max(kMinFineZRangeM, chosen_sz);
        float frp = eff_rp_init;
        for (std::size_t lv = 0; lv < fine_levels && ok; ++lv) {
            const float sz_lv  = fz / kFineShrinkZRp;
            const float srp_lv = frp / kFineShrinkZRp;
            GridSpec g_zrp{};
            g_zrp.range_z_m         = kFineHalfSteps * sz_lv;
            g_zrp.step_z_m          = sz_lv;
            g_zrp.range_rp_rad      = kFineHalfSteps * srp_lv;
            g_zrp.step_rp_rad       = srp_lv;
            g_zrp.max_dist_thresh_m = eff_m;
            ok                      = evaluator.enqueueStage(edf, g_zrp);

            if (lv == 0 && ok && config_.fine_inlier_gating) {
                ok = evaluator.enqueueInlierGate(edf, eff_m);
            }

            fxy /= kFineShrinkXyYaw;
            fyaw /= kFineShrinkXyYaw;
            if (ok) {
                GridSpec g_xyw{};
                g_xyw.range_x_m         = kFineHalfSteps * fxy;
                g_xyw.range_y_m         = kFineHalfSteps * fxy;
                g_xyw.step_xy_m         = fxy;
                g_xyw.range_yaw_rad     = kFineHalfSteps * fyaw;
                g_xyw.step_yaw_rad      = fyaw;
                g_xyw.max_dist_thresh_m = eff_m;
                ok                      = evaluator.enqueueStage(edf, g_xyw);
            }
            fz  = sz_lv;
            frp = srp_lv;
        }
    }

    int n_inliers = num_points;
    if (ok) {
        ok = evaluator.finishPipeline(current_pose, current_cost, n_inliers);
    }

    const auto t_end = std::chrono::steady_clock::now();
    res.match_ms     = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    res.pose         = current_pose;
    res.cost         = current_cost;
    res.inlier_ratio = static_cast<float>(n_inliers) / static_cast<float>(std::max(1, num_points));
    res.status       = ok ? Status::Ok : Status::MatchFailed;
    return res;
}

}  // namespace gn10::edf_matcher
