#pragma once

#include <cstddef>
#include <string>

#include "gn10_edf_matcher/types.hpp"

namespace gn10::edf_matcher {

/**
 * @brief Build a 3D Euclidean Distance Field on GPU using batched in-place Felzenszwalb EDT
 * (4 B/voxel build VRAM) and save directly to .esdf8 (uint8).
 */
bool buildEdf(
    const Point3f* map_points,
    std::size_t num_points,
    const EdfBuildConfig& config,
    const std::string& output_path
);

}  // namespace gn10::edf_matcher
