#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "cuda_buffer.hpp"
#include "gn10_edf_matcher/types.hpp"

namespace gn10::edf_matcher {

/**
 * @brief Memory residency of input Point3f* passed to CloudPreprocessor::process().
 *
 * Allows callers that already hold pinned host memory (cudaMallocHost) or
 * unified/device memory (cudaMallocManaged / cudaMalloc, common on Jetson Orin Nano)
 * to bypass redundant CPU std::memcpy and/or PCIe host-to-device staging copies.
 */
enum class InputMemoryKind : std::uint8_t {
  HostPageable = 0,     ///< Standard CPU memory (std::memcpy -> pinned -> cudaMemcpyAsync H2D)
  HostPinned = 1,       ///< Page-locked host memory (skip std::memcpy; cudaMemcpyAsync H2D)
  DeviceOrManaged = 2,  ///< GPU device or CUDA unified/managed memory (skip memcpy & H2D copy)
};

/**
 * @brief Hash-free, deterministic GPU preprocessor and 3D Morton (Z-order) voxelizer.
 *
 * Replaces open-addressing hash tables, atomicCAS probing, and large per-frame memsets with:
 *   1. Single filter + TF + 3D Morton key kernel (32-bit key fast-path up to +-508 voxels/axis)
 *   2. Bit-bounded cub::DeviceRadixSort::SortPairs on compact (KeyT, std::uint32_t index) pairs
 *   3. Fused cub::DeviceReduce::ReduceByKey writing centroids directly to d_points_ in 3D Z-order
 */
class CloudPreprocessor
{
public:
    CloudPreprocessor(int max_points, cudaStream_t stream);
    ~CloudPreprocessor() = default;

    CloudPreprocessor(const CloudPreprocessor&)            = delete;
    CloudPreprocessor& operator=(const CloudPreprocessor&) = delete;

    /**
     * @brief Upload, filter, and optionally voxelize an XYZ point cloud into GPU-resident memory.
     * @param points Input XYZ point array (12 B/pt).
     * @param count Number of input points.
     * @param tf_base_sensor_3x4 Optional row-major 3x4 extrinsic transform (sensor -> base_link),
     * or nullptr.
     * @param config Preprocessing parameters (max range, sensor minimum range, voxel size).
     * @param effective_voxel_size Effective voxel size in meters (<= 0 disables voxelization).
     * @param out_ms Output elapsed GPU+H2D preprocessing time in milliseconds.
     * @param memory_kind Memory residency of points (defaults to HostPageable).
     * @return Number of valid output points stored in pointsDevice() (sorted in 3D Morton Z-order).
     */
    int process(
        const Point3f* points,
        std::size_t count,
        const float* tf_base_sensor_3x4,
        const PreprocessConfig& config,
        float effective_voxel_size,
        double& out_ms,
        InputMemoryKind memory_kind = InputMemoryKind::HostPageable
    );

    /**
     * @brief Return device pointer to preprocessed XYZ points (3 floats per point).
     * @return Read-only device pointer valid until the next process() call.
     */
    const float* pointsDevice() const noexcept
    {
        return d_points_.data();
    }

    // Maximum axis bit-width that fits in the 32-bit Morton fast-path (3 * 10 = 30 bits).
    static constexpr int kFastMortonMaxAxisBits = 10;

    /**
     * @brief Compute the active Morton axis bit-width required for (max_range_m, voxel_size_m).
     * @param max_range_m Maximum sensor range in meters.
     * @param voxel_size_m Voxel edge length in meters.
     * @return Required bit-width per axis in [4, 21], or 0 if voxelization is disabled.
     */
    static int computeActiveAxisBits(float max_range_m, float voxel_size_m) noexcept;

    /**
     * @brief Return axis bit-width used by the most recent voxelized process() call.
     * @return Bit-width per axis, or 0 if not yet called or voxelization was disabled.
     */
    int lastAxisBits() const noexcept
    {
        return last_axis_bits_;
    }

    /**
     * @brief Return whether the most recent voxelized call fell back to 64-bit Morton keys.
     * @return true if lastAxisBits() > kFastMortonMaxAxisBits.
     */
    bool used64BitMorton() const noexcept
    {
        return last_axis_bits_ > kFastMortonMaxAxisBits;
    }

private:
    bool ensureSortReduceWorkspace(int max_point_count);
    void warnIfExceedsFastMorton10Bit(int axis_bits, float max_range_m, float effective_voxel_size);

    int max_points_{200000};
    std::size_t workspace_points_{0};
    int last_axis_bits_{0};
    int last_warned_axis_bits_{0};
    float last_warned_max_range_m_{0.0f};
    float last_warned_voxel_size_m_{0.0f};
    cudaStream_t stream_{nullptr};

    DeviceBuffer<Point3f> d_input_;
    PinnedHostBuffer<Point3f> h_input_pinned_;
    DeviceBuffer<float> d_points_;
    // [0]: num_unique or raw_count, [1]: has_invalid_run
    DeviceBuffer<int> d_counts_;
    PinnedHostBuffer<int> h_counts_pinned_;

    DeviceBuffer<std::uint8_t> d_keys_in_;
    DeviceBuffer<std::uint8_t> d_keys_sorted_;
    DeviceBuffer<std::uint32_t> d_indices_in_;
    DeviceBuffer<std::uint32_t> d_indices_sorted_;
    DeviceBuffer<float4> d_transformed_;
    DeviceBuffer<std::uint8_t> d_cub_temp_;
};

}  // namespace gn10::edf_matcher
