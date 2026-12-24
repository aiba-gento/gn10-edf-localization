#pragma once

#include "gn10_edf_matcher/types.hpp"

namespace gn10::edf_matcher {

class EdfTexture;
class GridEvaluator;

class LocalTracker
{
public:
    explicit LocalTracker(const TrackConfig& config) : config_(config) {}
    void setConfig(const TrackConfig& config)
    {
        config_ = config;
    }

    /**
     * @brief Estimate the 6-DoF pose by matching a point cloud against the EDF.
     *
     * Runs a coarse-to-fine grid search:
     *   1. Auto-scaled coarse grid search around @p prior_pose.
     *   2. Adaptive fallback search if the initial match is poor or invalid.
     *   3. Multi-level alternating split-grid refinement.
     *
     * @param evaluator GPU grid evaluator bound to the caller's CUDA stream.
     * @param edf Finest-level GPU EDF texture.
     * @param d_points Device pointer to preprocessed XYZ points (3 floats/pt).
     * @param num_points Number of preprocessed points.
     * @param prior_pose Initial pose estimate in map frame.
     * @return MatchResult with status, refined pose, cost, inlier ratio, and fallback flag.
     */
    MatchResult track(
        GridEvaluator& evaluator,
        const EdfTexture& edf,
        const float* d_points,
        int num_points,
        const Pose6D& prior_pose
    );

private:
    TrackConfig config_{};
};

}  // namespace gn10::edf_matcher
