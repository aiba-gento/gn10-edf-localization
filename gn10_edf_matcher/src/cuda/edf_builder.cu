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

constexpr float kInf                    = 1e20f;  // No occupied points yet
constexpr float kInfThreshold           = kInf * 0.5f;
constexpr int kThreadsPerBlock          = 256;
constexpr std::size_t kWorkspaceBytes   = 96ULL * 1024ULL * 1024ULL;  // 96MB
constexpr std::size_t kQuantizeChunkLen = 16ULL * 1024ULL * 1024ULL;

struct AxisSliceLayout {
    int line_length;
    int inner_line_count;
    int total_lines;
    std::size_t element_stride;
    std::size_t inner_stride;
    std::size_t outer_stride;
};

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
    std::size_t workspace_stride,
    int* __restrict__ parabola_indices,
    float* __restrict__ envelope_bounds
)
{
    // Build the lower envelope of parabolas.
    int top                           = 0;
    parabola_indices[0]               = 0;
    envelope_bounds[0]                = -kInf;
    envelope_bounds[workspace_stride] = kInf;

    for (int pos = 1; pos < length; ++pos) {
        const float current_sq_distance =
            input_sq_distances[static_cast<std::size_t>(pos) * workspace_stride];
        if (current_sq_distance >= kInfThreshold) continue;

        const float pos_f = static_cast<float>(pos);

        while (true) {
            const int top_pos = parabola_indices[static_cast<std::size_t>(top) * workspace_stride];
            const float top_sq_dist =
                input_sq_distances[static_cast<std::size_t>(top_pos) * workspace_stride];

            // Discard the top parabola if it has infinite distance.
            if (top_sq_dist >= kInfThreshold) {
                if (top == 0) {
                    parabola_indices[0]               = pos;
                    envelope_bounds[0]                = -kInf;
                    envelope_bounds[workspace_stride] = kInf;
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

            if (intersect <= envelope_bounds[static_cast<std::size_t>(top) * workspace_stride]) {
                // Previous parabola is completely hidden; pop it and re-check.
                --top;
                if (top < 0) {
                    top                               = 0;
                    parabola_indices[0]               = pos;
                    envelope_bounds[0]                = -kInf;
                    envelope_bounds[workspace_stride] = kInf;
                    break;
                }
            } else {
                // Push the new parabola onto the envelope stack.
                ++top;
                parabola_indices[static_cast<std::size_t>(top) * workspace_stride]    = pos;
                envelope_bounds[static_cast<std::size_t>(top) * workspace_stride]     = intersect;
                envelope_bounds[static_cast<std::size_t>(top + 1) * workspace_stride] = kInf;
                break;
            }
        }
    }

    // Sample the lower envelope to fill in output squared distances.
    int envelope_index = 0;
    for (int pos = 0; pos < length; ++pos) {
        const float pos_f = static_cast<float>(pos);
        while (envelope_bounds[static_cast<std::size_t>(envelope_index + 1) * workspace_stride] <
               pos_f) {
            ++envelope_index;
        }

        const int seed_pos =
            parabola_indices[static_cast<std::size_t>(envelope_index) * workspace_stride];
        const float seed_sq_dist =
            input_sq_distances[static_cast<std::size_t>(seed_pos) * workspace_stride];
        const std::size_t output_index = static_cast<std::size_t>(pos) * output_stride;

        if (seed_sq_dist >= kInfThreshold) {
            output_sq_distances[output_index] = kInf;
        } else {
            const float diff                  = pos_f - static_cast<float>(seed_pos);
            output_sq_distances[output_index] = diff * diff + seed_sq_dist;
        }
    }
}

__global__ void edtBatchKernel(
    float* __restrict__ grid,
    AxisSliceLayout layout,
    int line_offset,
    int batch_lines,
    int* __restrict__ parabola_indices_buffer,
    float* __restrict__ envelope_bounds_buffer,
    float* __restrict__ line_copy_buffer
)
{
    const int batch_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_index >= batch_lines) return;

    const int line_index = line_offset + batch_index;
    if (line_index >= layout.total_lines) return;

    const int inner_index         = line_index % layout.inner_line_count;
    const int outer_index         = line_index / layout.inner_line_count;
    const std::size_t base_offset = static_cast<std::size_t>(inner_index) * layout.inner_stride +
                                    static_cast<std::size_t>(outer_index) * layout.outer_stride;

    const std::size_t workspace_stride = static_cast<std::size_t>(batch_lines);
    float* line_origin                 = grid + base_offset;
    float* line_copy                   = line_copy_buffer + static_cast<std::size_t>(batch_index);

    for (int pos = 0; pos < layout.line_length; ++pos) {
        line_copy[static_cast<std::size_t>(pos) * workspace_stride] =
            line_origin[static_cast<std::size_t>(pos) * layout.element_stride];
    }

    edt1d(
        line_copy,
        line_origin,
        layout.line_length,
        layout.element_stride,
        workspace_stride,
        parabola_indices_buffer + static_cast<std::size_t>(batch_index),
        envelope_bounds_buffer + static_cast<std::size_t>(batch_index)
    );
}

__global__ void quantizeSliceKernel(
    const float* __restrict__ grid,
    std::size_t offset,
    std::size_t count,
    float resolution_m,
    float max_dist_m,
    std::uint8_t* __restrict__ out_quantized
)
{
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        const float sq_voxel_dist = grid[offset + index];
        const float distance_m    = (sq_voxel_dist >= kInfThreshold)
                                        ? max_dist_m
                                        : fminf(sqrtf(sq_voxel_dist) * resolution_m, max_dist_m);
        const float normalized    = fmaxf(0.0f, fminf(1.0f, distance_m / max_dist_m));
        out_quantized[index]      = static_cast<std::uint8_t>(rintf(normalized * 255.0f));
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
    if (!map_points || num_points == 0 || config.resolution_m <= 1e-4f ||
        config.max_dist_m <= 1e-4f) {
        return false;
    }

    // Initialize inverted AABB bounds so the first point always overwrites them.
    float min_x = std::numeric_limits<float>::max();
    float min_y = min_x;
    float min_z = min_x;
    float max_x = -min_x;
    float max_y = -min_x;
    float max_z = -min_x;

    for (std::size_t i = 0; i < num_points; ++i) {
        const Point3f& point = map_points[i];
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
            continue;
        }
        min_x = std::min(min_x, point.x);
        max_x = std::max(max_x, point.x);
        min_y = std::min(min_y, point.y);
        max_y = std::max(max_y, point.y);
        min_z = std::min(min_z, point.z);
        max_z = std::max(max_z, point.z);
    }
    if (min_x > max_x || min_y > max_y || min_z > max_z) return false;

    min_x -= config.padding_m;
    min_y -= config.padding_m;
    min_z -= config.padding_m;
    max_x += config.padding_m;
    max_y += config.padding_m;
    max_z += config.padding_m;

    // Add 1 to include both min and max boundary voxels.
    const int size_x = static_cast<int>(std::ceil((max_x - min_x) / config.resolution_m)) + 1;
    const int size_y = static_cast<int>(std::ceil((max_y - min_y) / config.resolution_m)) + 1;
    const int size_z = static_cast<int>(std::ceil((max_z - min_z) / config.resolution_m)) + 1;
    const std::size_t total_voxels = static_cast<std::size_t>(size_x) * size_y * size_z;

    float* device_grid     = nullptr;
    Point3f* device_points = nullptr;

    if (cudaMalloc(&device_grid, total_voxels * sizeof(float)) != cudaSuccess) {
        std::cerr << "[buildEdf] OOM allocating grid: "
                  << (total_voxels * sizeof(float) / (1024.0 * 1024.0)) << " MiB\n";
        return false;
    }

    if (cudaMalloc(&device_points, num_points * sizeof(Point3f)) != cudaSuccess) {
        std::cerr << "[buildEdf] OOM allocating points: "
                  << (num_points * sizeof(Point3f) / (1024.0 * 1024.0)) << " MiB\n";
        cudaFree(device_grid);
        return false;
    }

    if (cudaMemcpy(
            device_points, map_points, num_points * sizeof(Point3f), cudaMemcpyHostToDevice
        ) != cudaSuccess) {
        std::cerr << "[buildEdf] cudaMemcpy H2D failed\n";
        cudaFree(device_points);
        cudaFree(device_grid);
        return false;
    }

    const auto fill_blocks =
        static_cast<unsigned int>((total_voxels + kThreadsPerBlock - 1) / kThreadsPerBlock);
    const auto splat_blocks =
        static_cast<unsigned int>((num_points + kThreadsPerBlock - 1) / kThreadsPerBlock);

    fillInfKernel<<<fill_blocks, kThreadsPerBlock>>>(device_grid, total_voxels);
    splatPointsKernel<<<splat_blocks, kThreadsPerBlock>>>(
        device_points,
        static_cast<int>(num_points),
        min_x,
        min_y,
        min_z,
        1.0f / config.resolution_m,
        size_x,
        size_y,
        size_z,
        device_grid
    );
    cudaFree(device_points);

    // Fixed workspace for batched in-place 1D EDT (keeps total build VRAM ~4 B/voxel).
    const int max_axis_length = std::max({size_x, size_y, size_z});
    const std::size_t bytes_per_line =
        static_cast<std::size_t>(max_axis_length) * (sizeof(int) + 2 * sizeof(float)) +
        sizeof(float);
    const int batch_lines = std::max(256, static_cast<int>(kWorkspaceBytes / bytes_per_line));

    int* device_parabola_indices   = nullptr;
    float* device_envelope_bounds  = nullptr;
    float* device_line_copy_buffer = nullptr;
    cudaMalloc(
        &device_parabola_indices,
        static_cast<std::size_t>(batch_lines) * max_axis_length * sizeof(int)
    );
    cudaMalloc(
        &device_envelope_bounds,
        static_cast<std::size_t>(batch_lines) * (max_axis_length + 1) * sizeof(float)
    );
    cudaMalloc(
        &device_line_copy_buffer,
        static_cast<std::size_t>(batch_lines) * max_axis_length * sizeof(float)
    );

    const std::size_t stride_x = 1;
    const std::size_t stride_y = static_cast<std::size_t>(size_x);
    const std::size_t stride_z = static_cast<std::size_t>(size_x) * size_y;

    const AxisSliceLayout axis_layouts[3] = {
        {size_x, size_y, size_y * size_z, stride_x, stride_y, stride_z}, // X-axis
        {size_y, size_x, size_x * size_z, stride_y, stride_x, stride_z}, // Y-axis
        {size_z, size_x, size_x * size_y, stride_z, stride_x, stride_y}, // Z-axis
    };

    for (const AxisSliceLayout& layout : axis_layouts) {
        for (int line_offset = 0; line_offset < layout.total_lines; line_offset += batch_lines) {
            const int active_lines = std::min(batch_lines, layout.total_lines - line_offset);
            const auto batch_blocks =
                static_cast<unsigned int>((active_lines + kThreadsPerBlock - 1) / kThreadsPerBlock);
            edtBatchKernel<<<batch_blocks, kThreadsPerBlock>>>(
                device_grid,
                layout,
                line_offset,
                active_lines,
                device_parabola_indices,
                device_envelope_bounds,
                device_line_copy_buffer
            );
        }
    }
    cudaDeviceSynchronize();
    cudaFree(device_parabola_indices);
    cudaFree(device_envelope_bounds);
    cudaFree(device_line_copy_buffer);

    EdfUint8Volume volume;
    volume.header = EdfMetadata{
        config.resolution_m, size_x, size_y, size_z, min_x, min_y, min_z, config.max_dist_m
    };
    volume.data.resize(total_voxels);

    std::uint8_t* device_quantized_chunk = nullptr;
    cudaMalloc(&device_quantized_chunk, std::min(total_voxels, kQuantizeChunkLen));
    for (std::size_t offset = 0; offset < total_voxels; offset += kQuantizeChunkLen) {
        const std::size_t chunk_size = std::min(kQuantizeChunkLen, total_voxels - offset);
        const auto chunk_blocks =
            static_cast<unsigned int>((chunk_size + kThreadsPerBlock - 1) / kThreadsPerBlock);
        quantizeSliceKernel<<<chunk_blocks, kThreadsPerBlock>>>(
            device_grid,
            offset,
            chunk_size,
            config.resolution_m,
            config.max_dist_m,
            device_quantized_chunk
        );
        cudaMemcpy(
            volume.data.data() + offset, device_quantized_chunk, chunk_size, cudaMemcpyDeviceToHost
        );
    }
    cudaFree(device_quantized_chunk);
    cudaFree(device_grid);

    return saveEdfUint8Binary(output_path, volume);
}

}  // namespace gn10::edf_matcher