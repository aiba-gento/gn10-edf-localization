#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

#include "edf_io.hpp"
#include "gn10_edf_matcher/edf_builder.hpp"

namespace gn10::edf_matcher {

namespace {

constexpr float kInf          = 1e20f;  // No occupied points yet
constexpr float kInfThreshold = kInf * 0.5f;

__global__ void fillInfKernel(float* __restrict__ grid, std::size_t num_elements)
{
    // Global thread ID (Avoid overflow)
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    // Filter out writes that fall outside the range of the final surplus thread.
    if (i < num_elements) grid[i] = kInf;
}

__global__ void splatPointsKernel(
    const Point3f* __restrict__ points,
    int num_points,
    float min_x,
    float min_y,
    float min_z,
    float inv_resolution,
    int nx,
    int ny,
    int nz,
    float* __restrict__ grid
)
{
    // Global thread ID
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_points) return;
    const Point3f p = points[i];

    // Convert world coordinates to grid index.
    const int ix = static_cast<int>(floorf((p.x - min_x) * inv_resolution));
    const int iy = static_cast<int>(floorf((p.y - min_y) * inv_resolution));
    const int iz = static_cast<int>(floorf((p.z - min_z) * inv_resolution));

    // Check if grid index is within bounds.
    if (ix >= 0 && ix < nx && iy >= 0 && iy < ny && iz >= 0 && iz < nz) {
        // Convert 3D index to linear array index.
        const std::size_t idx = static_cast<std::size_t>(ix) + static_cast<std::size_t>(iy) * nx +
                                static_cast<std::size_t>(iz) * nx * ny;
        // Mark cell as occupied.
        grid[idx] = 0.0f;
    }
}

__device__ void edt1d(
    const float* __restrict__ input_sq_distances,
    float* __restrict__ output_sq_distances,
    int length,
    std::size_t output_stride,
    int* __restrict__ parabola_indices,
    float* __restrict__ envelope_bounds
)
{
    // Build the lower envelope of parabolas.
    int top             = 0;
    parabola_indices[0] = 0;
    envelope_bounds[0]  = -kInf;
    envelope_bounds[1]  = kInf;

    for (int pos = 1; pos < length; ++pos) {
        const float current_sq_distance = input_sq_distances[pos];
        if (current_sq_distance >= kInfThreshold) continue;

        const float pos_f = static_cast<float>(pos);

        while (true) {
            const int top_pos       = parabola_indices[top];
            const float top_sq_dist = input_sq_distances[top_pos];

            // Discard the top parabola if it has infinite distance.
            if (top_sq_dist >= kInfThreshold) {
                if (top == 0) {
                    parabola_indices[0] = pos;
                    envelope_bounds[0]  = -kInf;
                    envelope_bounds[1]  = kInf;
                    break;
                }
                --top;
                continue;
            }

            // Compute x-coordinate of the intersection between parabolas at pos and top_pos.
            const float top_pos_f = static_cast<float>(top_pos);
            const float intersect =
                ((current_sq_distance + pos_f * pos_f) - (top_sq_dist + top_pos_f * top_pos_f)) /
                (2.0f * (pos_f - top_pos_f));

            if (intersect <= envelope_bounds[top]) {
                // Previous parabola is completely hidden; pop it and re-check.
                --top;
                if (top < 0) {
                    top                 = 0;
                    parabola_indices[0] = pos;
                    envelope_bounds[0]  = -kInf;
                    envelope_bounds[1]  = kInf;
                    break;
                }
            } else {
                // Push the new parabola onto the envelope stack.
                ++top;
                parabola_indices[top]    = pos;
                envelope_bounds[top]     = intersect;
                envelope_bounds[top + 1] = kInf;
                break;
            }
        }
    }

    // Sample the lower envelope to fill in output squared distances.
    int envelope_index = 0;
    for (int pos = 0; pos < length; ++pos) {
        const float pos_f = static_cast<float>(pos);
        while (envelope_bounds[envelope_index + 1] < pos_f) {
            ++envelope_index;
        }

        const int seed_pos             = parabola_indices[envelope_index];
        const float seed_sq_dist       = input_sq_distances[seed_pos];
        const std::size_t output_index = static_cast<std::size_t>(pos) * output_stride;

        if (seed_sq_dist >= kInfThreshold) {
            output_sq_distances[output_index] = kInf;
        } else {
            const float diff                  = pos_f - static_cast<float>(seed_pos);
            output_sq_distances[output_index] = diff * diff + seed_sq_dist;
        }
    }
}

}  // namespace

bool buildEdf(
    const Point3f* map_points,
    std::size_t num_points,
    const EdfBuildConfig& config,
    const std::string& output_path
)
{
}

}  // namespace gn10::edf_matcher