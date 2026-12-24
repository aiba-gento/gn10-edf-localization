#pragma once

#include <vector>

#include "gn10_edf_matcher/types.hpp"

namespace gn10::edf_matcher {

class EdfTexture;
class GridEvaluator;
class LocalTracker;

class GlobalSearcher
{
public:
    explicit GlobalSearcher(const TrackConfig& config) : config_(config) {}
    void setConfig(const TrackConfig& config)
    {
        config_ = config;
    }

    /**
     * @brief Run exhaustive coarse-to-fine pyramid global search with NMS and Top-K local refinement.
     * @param evaluator GPU grid evaluator bound to the caller's CUDA stream.
     * @param tracker LocalTracker used to refine Top-K candidates on the finest level.
     * @param levels Coarse-to-fine vector of uploaded GPU EDF textures.
     * @param d_points Device pointer to preprocessed XYZ points (3 floats/pt).
     * @param num_points Number of preprocessed points.
     * @param search_config Global search spatial bounds, grid steps, and Top-K count.
     * @return GlobalSearchResult with status, best pose, cost, candidate count, and timings.
     */
    GlobalSearchResult relocalize(
        GridEvaluator& evaluator,
        LocalTracker& tracker,
        const std::vector<EdfTexture>& levels,
        const float* d_points,
        int num_points,
        const GlobalSearchConfig& search_config
    );

private:
    TrackConfig config_{};
};

}  // namespace gn10::edf_matcher
