#include "cloud_preprocessor.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>

// CUDA 13 (CCCL 3.0+) removes cub::DiscardOutputIterator in favor of thrust::discard_iterator;
// CUDA 12.6's cub::DeviceReduce::ReduceByKey requires value_type=void (cub::DiscardOutputIterator).
#if (defined(CCCL_MAJOR_VERSION) && (CCCL_MAJOR_VERSION >= 3)) || \
    (defined(CUDART_VERSION) && (CUDART_VERSION >= 13000))
#include <thrust/iterator/discard_iterator.h>
#else
#include <cub/iterator/discard_output_iterator.cuh>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace gn10::edf_matcher {

namespace {

static_assert(sizeof(Point3f) == 3 * sizeof(float), "Point3f must be tightly packed float[3]");

constexpr int kThreadsPerBlock             = 256;
constexpr std::uint32_t kInvalidPointIndex = 0xffffffffU;

inline auto makeDiscardKeyIterator()
{
#if (defined(CCCL_MAJOR_VERSION) && (CCCL_MAJOR_VERSION >= 3)) || \
    (defined(CUDART_VERSION) && (CUDART_VERSION >= 13000))
    return thrust::make_discard_iterator();
#else
    return cub::DiscardOutputIterator<>{};
#endif
}

// Row-major 3x4 rigid extrinsic transform (sensor_frame -> base_link).
// Passed by value as a kernel argument so CUDA stores it in constant memory without extra VRAM allocation.
struct SensorToBaseTransform {
    float r00, r01, r02, tx;
    float r10, r11, r12, ty;
    float r20, r21, r22, tz;

    static SensorToBaseTransform identity() noexcept
    {
        return SensorToBaseTransform{
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
        };
    }

    static SensorToBaseTransform fromRowMajor3x4(const float* matrix_3x4) noexcept
    {
        if (!matrix_3x4) return identity();
        return SensorToBaseTransform{
            matrix_3x4[0], matrix_3x4[1], matrix_3x4[2],  matrix_3x4[3],
            matrix_3x4[4], matrix_3x4[5], matrix_3x4[6],  matrix_3x4[7],
            matrix_3x4[8], matrix_3x4[9], matrix_3x4[10], matrix_3x4[11],
        };
    }

    __device__ __forceinline__ Point3f apply(const Point3f& sensor_point) const
    {
        return Point3f{
            r00 * sensor_point.x + r01 * sensor_point.y + r02 * sensor_point.z + tx,
            r10 * sensor_point.x + r11 * sensor_point.y + r12 * sensor_point.z + ty,
            r20 * sensor_point.x + r21 * sensor_point.y + r22 * sensor_point.z + tz,
        };
    }
};

// Running sum of coordinates and point count within a single voxel for ReduceByKey centroid computation.
struct alignas(16) VoxelAccumulator {
    float sum_x;
    float sum_y;
    float sum_z;
    float point_count;
};

struct SumVoxelAccumulators {
    __host__ __device__ __forceinline__ VoxelAccumulator operator()(
        const VoxelAccumulator& lhs, const VoxelAccumulator& rhs
    ) const
    {
        return VoxelAccumulator{
            lhs.sum_x + rhs.sum_x,
            lhs.sum_y + rhs.sum_y,
            lhs.sum_z + rhs.sum_z,
            lhs.point_count + rhs.point_count,
        };
    }
};

// Input transform functor for ReduceByKey: fetches a transformed point by its sorted index via RO cache.
struct FetchTransformedPointAsVoxel {
    const float4* transformed_points;

    __host__ __device__ __forceinline__ VoxelAccumulator operator()(std::uint32_t point_index) const
    {
        if (point_index == kInvalidPointIndex) {
            return VoxelAccumulator{0.0f, 0.0f, 0.0f, 0.0f};
        }
#ifdef __CUDA_ARCH__
        const float4 point = __ldg(&transformed_points[point_index]);
#else
        const float4 point = transformed_points[point_index];
#endif
        return VoxelAccumulator{point.x, point.y, point.z, 1.0f};
    }
};

// Output transform functor for ReduceByKey: divides each voxel sum by its count to emit the centroid.
struct FinalizeVoxelCentroid {
    int* d_has_invalid_run;

    __host__ __device__ __forceinline__ Point3f operator()(const VoxelAccumulator& accumulator) const
    {
        if (accumulator.point_count > 0.0f) {
            const float inv_count = 1.0f / accumulator.point_count;
            return Point3f{
                accumulator.sum_x * inv_count,
                accumulator.sum_y * inv_count,
                accumulator.sum_z * inv_count,
            };
        }
        *d_has_invalid_run = 1;
        return Point3f{0.0f, 0.0f, 0.0f};
    }
};

__device__ __forceinline__ bool filterAndTransformPoint(
    const Point3f& sensor_point,
    const SensorToBaseTransform& sensor_to_base,
    float sensor_min_range_sq,
    float range_max_sq,
    Point3f& out_base_point
)
{
    if (!isfinite(sensor_point.x) || !isfinite(sensor_point.y) || !isfinite(sensor_point.z)) {
        return false;
    }

    const float sensor_range_sq = sensor_point.x * sensor_point.x +
                                  sensor_point.y * sensor_point.y +
                                  sensor_point.z * sensor_point.z;
    if (sensor_range_sq <= sensor_min_range_sq) return false;

    out_base_point = sensor_to_base.apply(sensor_point);

    const float range_sq = out_base_point.x * out_base_point.x +
                           out_base_point.y * out_base_point.y +
                           out_base_point.z * out_base_point.z;
    return range_sq <= range_max_sq;
}

// Spread 10 bits into every 3rd bit of a 30-bit integer for 3D Morton Z-order interleaving.
__device__ __forceinline__ std::uint32_t dilate10BitsForMorton3D(std::uint32_t value)
{
    value &= 0x000003ffU;
    value = (value | (value << 16)) & 0x030000ffU;
    value = (value | (value << 8)) & 0x0300f00fU;
    value = (value | (value << 4)) & 0x030c30c3U;
    value = (value | (value << 2)) & 0x09249249U;
    return value;
}

// Spread 21 bits into every 3rd bit of a 63-bit integer for 3D Morton Z-order interleaving.
__device__ __forceinline__ std::uint64_t dilate21BitsForMorton3D(std::uint64_t value)
{
    value &= 0x1fffffULL;
    value = (value | (value << 32)) & 0x001f00000000ffffULL;
    value = (value | (value << 16)) & 0x001f0000ff0000ffULL;
    value = (value | (value << 8)) & 0x100f00f00f00f00fULL;
    value = (value | (value << 4)) & 0x10c30c30c30c30c3ULL;
    value = (value | (value << 2)) & 0x1249249249249249ULL;
    return value;
}

template <typename KeyT>
__device__ __forceinline__ KeyT encodeMortonKey(
    std::uint32_t voxel_x, std::uint32_t voxel_y, std::uint32_t voxel_z
);

template <>
__device__ __forceinline__ std::uint32_t encodeMortonKey<std::uint32_t>(
    std::uint32_t voxel_x, std::uint32_t voxel_y, std::uint32_t voxel_z
)
{
    return dilate10BitsForMorton3D(voxel_x) |
           (dilate10BitsForMorton3D(voxel_y) << 1) |
           (dilate10BitsForMorton3D(voxel_z) << 2);
}

template <>
__device__ __forceinline__ std::uint64_t encodeMortonKey<std::uint64_t>(
    std::uint32_t voxel_x, std::uint32_t voxel_y, std::uint32_t voxel_z
)
{
    return dilate21BitsForMorton3D(voxel_x) |
           (dilate21BitsForMorton3D(voxel_y) << 1) |
           (dilate21BitsForMorton3D(voxel_z) << 2);
}

template <typename KeyT>
__global__ void encodeMortonPointsKernel(
    const Point3f* __restrict__ input_points,
    int num_points,
    SensorToBaseTransform sensor_to_base,
    float range_max_sq,
    float sensor_min_range_sq,
    float inv_voxel_size,
    std::int32_t coord_bias,
    std::int32_t max_biased_coord,
    KeyT invalid_key,
    int* __restrict__ d_has_invalid_run,
    KeyT* __restrict__ out_keys,
    std::uint32_t* __restrict__ out_indices,
    float4* __restrict__ out_transformed
)
{
    const int point_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_index == 0) {
        *d_has_invalid_run = 0;
    }
    if (point_index >= num_points) return;

    Point3f base_point{};
    if (!filterAndTransformPoint(
            input_points[point_index],
            sensor_to_base,
            sensor_min_range_sq,
            range_max_sq,
            base_point
        )) {
        out_keys[point_index]    = invalid_key;
        out_indices[point_index] = kInvalidPointIndex;
        return;
    }

    const std::int32_t voxel_x = max(
        0, min(max_biased_coord, static_cast<std::int32_t>(floorf(base_point.x * inv_voxel_size)) + coord_bias)
    );
    const std::int32_t voxel_y = max(
        0, min(max_biased_coord, static_cast<std::int32_t>(floorf(base_point.y * inv_voxel_size)) + coord_bias)
    );
    const std::int32_t voxel_z = max(
        0, min(max_biased_coord, static_cast<std::int32_t>(floorf(base_point.z * inv_voxel_size)) + coord_bias)
    );

    out_keys[point_index] = encodeMortonKey<KeyT>(
        static_cast<std::uint32_t>(voxel_x),
        static_cast<std::uint32_t>(voxel_y),
        static_cast<std::uint32_t>(voxel_z)
    );
    out_indices[point_index]     = static_cast<std::uint32_t>(point_index);
    out_transformed[point_index] = make_float4(base_point.x, base_point.y, base_point.z, 1.0f);
}

__global__ void filterPointsWithoutVoxelizationKernel(
    const Point3f* __restrict__ input_points,
    int num_points,
    SensorToBaseTransform sensor_to_base,
    float range_max_sq,
    float sensor_min_range_sq,
    float* __restrict__ out_points,
    int max_points,
    int* __restrict__ out_count
)
{
    const int point_index = blockIdx.x * blockDim.x + threadIdx.x;
    Point3f base_point{};
    const bool valid =
        (point_index < num_points) &&
        filterAndTransformPoint(
            input_points[point_index],
            sensor_to_base,
            sensor_min_range_sq,
            range_max_sq,
            base_point
        );

    // Warp-aggregated atomicAdd: only 1 leader lane per warp touches out_count.
    // Safe because kThreadsPerBlock (256) is a multiple of 32 so all lanes reach __ballot_sync.
    const unsigned valid_mask = __ballot_sync(0xffffffffU, valid);
    if (!valid) return;

    const int lane_id = threadIdx.x & 31;
    const int leader  = __ffs(valid_mask) - 1;
    int warp_base     = 0;
    if (lane_id == leader) {
        warp_base = atomicAdd(out_count, __popc(valid_mask));
    }
    warp_base = __shfl_sync(valid_mask, warp_base, leader);

    const int offset_in_warp = __popc(valid_mask & ((1U << lane_id) - 1U));
    const int output_index   = warp_base + offset_in_warp;
    if (output_index < max_points) {
        out_points[output_index * 3 + 0] = base_point.x;
        out_points[output_index * 3 + 1] = base_point.y;
        out_points[output_index * 3 + 2] = base_point.z;
    }
}

}  // namespace

int CloudPreprocessor::computeActiveAxisBits(float max_range_m, float voxel_size_m) noexcept
{
    if (!(voxel_size_m > 1e-4f) || !(max_range_m > 0.0f)) return 0;
    const double max_coord =
        std::ceil(static_cast<double>(max_range_m) / static_cast<double>(voxel_size_m)) + 2.0;
    int bits = 4;
    while (bits < 21 && static_cast<double>((1 << (bits - 1)) - 2) < max_coord) {
        ++bits;
    }
    return bits;
}

void CloudPreprocessor::warnIfExceedsFastMorton10Bit(
    int axis_bits, float max_range_m, float effective_voxel_size
)
{
    if (axis_bits <= kFastMortonMaxAxisBits) return;
    if (axis_bits == last_warned_axis_bits_ &&
        std::fabs(max_range_m - last_warned_max_range_m_) < 1e-3f &&
        std::fabs(effective_voxel_size - last_warned_voxel_size_m_) < 1e-4f) {
        return;
    }
    last_warned_axis_bits_    = axis_bits;
    last_warned_max_range_m_  = max_range_m;
    last_warned_voxel_size_m_ = effective_voxel_size;

    constexpr double kMaxVoxels10Bit = 508.0;  // (1 << 9) - 2 - 2 margin voxels
    const double safe_max_range_m    = kMaxVoxels10Bit * static_cast<double>(effective_voxel_size);
    const double safe_min_voxel_m    = static_cast<double>(max_range_m) / kMaxVoxels10Bit;
    std::fprintf(
        stderr,
        "[gn10_edf_matcher] Note: Morton voxelizer using 64-bit keys (axis_bits=%d > 10) "
        "for max_range_m=%.2f m, voxel_size=%.4f m. To stay on the 32-bit fast-path "
        "(half key bandwidth & fewer radix passes), set max_range_m <= %.2f m OR voxel_size >= %.4f m.\n",
        axis_bits,
        max_range_m,
        effective_voxel_size,
        safe_max_range_m,
        safe_min_voxel_m
    );
}

CloudPreprocessor::CloudPreprocessor(int max_points, cudaStream_t stream)
    : max_points_(std::max(1024, max_points)), stream_(stream)
{
    d_input_.allocate(static_cast<std::size_t>(max_points_));
    h_input_pinned_.allocate(static_cast<std::size_t>(max_points_));
    d_points_.allocate(static_cast<std::size_t>(max_points_) * 3);
    d_counts_.allocate(2);
    h_counts_pinned_.allocate(2);
    ensureSortReduceWorkspace(max_points_);
}

bool CloudPreprocessor::ensureSortReduceWorkspace(int max_point_count)
{
    const std::size_t capacity = static_cast<std::size_t>(std::max(1, max_point_count));
    if (capacity <= workspace_points_) return true;

    if (!d_keys_in_.reserve(capacity * sizeof(std::uint64_t)) ||
        !d_keys_sorted_.reserve(capacity * sizeof(std::uint64_t)) ||
        !d_indices_in_.reserve(capacity) ||
        !d_indices_sorted_.reserve(capacity) ||
        !d_transformed_.reserve(capacity)) {
        return false;
    }

    auto* keys64_in     = reinterpret_cast<std::uint64_t*>(d_keys_in_.data());
    auto* keys64_sorted = reinterpret_cast<std::uint64_t*>(d_keys_sorted_.data());
    auto* keys32_in     = reinterpret_cast<std::uint32_t*>(d_keys_in_.data());
    auto* keys32_sorted = reinterpret_cast<std::uint32_t*>(d_keys_sorted_.data());

    auto gather_iterator = thrust::make_transform_iterator(
        d_indices_sorted_.data(), FetchTransformedPointAsVoxel{d_transformed_.data()}
    );
    auto out_iterator = thrust::make_transform_output_iterator(
        reinterpret_cast<Point3f*>(d_points_.data()), FinalizeVoxelCentroid{d_counts_.data() + 1}
    );
    auto discard_keys = makeDiscardKeyIterator();

    std::size_t sort64_bytes   = 0;
    std::size_t reduce64_bytes = 0;
    std::size_t sort32_bytes   = 0;
    std::size_t reduce32_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr,
        sort64_bytes,
        keys64_in,
        keys64_sorted,
        d_indices_in_.data(),
        d_indices_sorted_.data(),
        max_point_count,
        0,
        63,
        stream_
    );
    cub::DeviceReduce::ReduceByKey(
        nullptr,
        reduce64_bytes,
        keys64_sorted,
        discard_keys,
        gather_iterator,
        out_iterator,
        d_counts_.data(),
        SumVoxelAccumulators{},
        max_point_count,
        stream_
    );
    cub::DeviceRadixSort::SortPairs(
        nullptr,
        sort32_bytes,
        keys32_in,
        keys32_sorted,
        d_indices_in_.data(),
        d_indices_sorted_.data(),
        max_point_count,
        0,
        30,
        stream_
    );
    cub::DeviceReduce::ReduceByKey(
        nullptr,
        reduce32_bytes,
        keys32_sorted,
        discard_keys,
        gather_iterator,
        out_iterator,
        d_counts_.data(),
        SumVoxelAccumulators{},
        max_point_count,
        stream_
    );

    if (!d_cub_temp_.reserve(std::max({sort64_bytes, reduce64_bytes, sort32_bytes, reduce32_bytes}))) {
        return false;
    }
    workspace_points_ = capacity;
    return true;
}

int CloudPreprocessor::process(
    const Point3f* points,
    std::size_t count,
    const float* tf_base_sensor_3x4,
    const PreprocessConfig& config,
    float effective_voxel_size,
    double& out_ms,
    InputMemoryKind memory_kind
)
{
    out_ms = 0.0;
    if (!points || count == 0) return 0;

    const auto t_start = std::chrono::steady_clock::now();
    const std::size_t capacity_limit = static_cast<std::size_t>(max_points_);
    const std::size_t effective_limit =
        (config.max_points > 0) ? std::min(capacity_limit, config.max_points) : capacity_limit;
    const int num_input = static_cast<int>(std::min(count, effective_limit));

    const Point3f* d_source = d_input_.data();
    if (memory_kind == InputMemoryKind::DeviceOrManaged) {
        // Zero-copy path: read directly from caller's device or unified memory pointer.
        d_source = points;
    } else if (memory_kind == InputMemoryKind::HostPinned) {
        // Skip CPU staging std::memcpy; DMA directly from caller's pinned buffer.
        if (cudaMemcpyAsync(
                d_input_.data(),
                points,
                static_cast<std::size_t>(num_input) * sizeof(Point3f),
                cudaMemcpyHostToDevice,
                stream_
            ) != cudaSuccess) {
            return 0;
        }
    } else {
        std::memcpy(
            h_input_pinned_.data(), points, static_cast<std::size_t>(num_input) * sizeof(Point3f)
        );
        if (cudaMemcpyAsync(
                d_input_.data(),
                h_input_pinned_.data(),
                static_cast<std::size_t>(num_input) * sizeof(Point3f),
                cudaMemcpyHostToDevice,
                stream_
            ) != cudaSuccess) {
            return 0;
        }
    }

    const SensorToBaseTransform sensor_to_base =
        SensorToBaseTransform::fromRowMajor3x4(tf_base_sensor_3x4);

    const float range_max_sq  = config.max_range_m * config.max_range_m;
    const float sensor_min_sq = config.sensor_min_range_m * config.sensor_min_range_m;
    const int input_blocks    = (num_input + kThreadsPerBlock - 1) / kThreadsPerBlock;

    if (effective_voxel_size > 1e-4f) {
        if (!ensureSortReduceWorkspace(num_input)) return 0;

        const int axis_bits = computeActiveAxisBits(config.max_range_m, effective_voxel_size);
        last_axis_bits_     = axis_bits;
        warnIfExceedsFastMorton10Bit(axis_bits, config.max_range_m, effective_voxel_size);
        const int end_bit                   = 3 * axis_bits;
        const std::int32_t coord_bias       = 1 << (axis_bits - 1);
        const std::int32_t max_biased_coord = (1 << axis_bits) - 2;

        auto gather_iterator = thrust::make_transform_iterator(
            d_indices_sorted_.data(), FetchTransformedPointAsVoxel{d_transformed_.data()}
        );
        auto out_iterator = thrust::make_transform_output_iterator(
            reinterpret_cast<Point3f*>(d_points_.data()), FinalizeVoxelCentroid{d_counts_.data() + 1}
        );
        auto discard_keys = makeDiscardKeyIterator();

        auto launchSortAndReduce = [&](auto* keys_in, auto* keys_sorted, auto invalid_key) -> bool {
            using KeyT = std::remove_pointer_t<decltype(keys_in)>;
            encodeMortonPointsKernel<KeyT><<<input_blocks, kThreadsPerBlock, 0, stream_>>>(
                d_source,
                num_input,
                sensor_to_base,
                range_max_sq,
                sensor_min_sq,
                1.0f / effective_voxel_size,
                coord_bias,
                max_biased_coord,
                invalid_key,
                d_counts_.data() + 1,
                keys_in,
                d_indices_in_.data(),
                d_transformed_.data()
            );
            if (cudaGetLastError() != cudaSuccess) return false;
            std::size_t temp_bytes     = d_cub_temp_.capacity();
            const cudaError_t sort_err = cub::DeviceRadixSort::SortPairs(
                d_cub_temp_.data(),
                temp_bytes,
                keys_in,
                keys_sorted,
                d_indices_in_.data(),
                d_indices_sorted_.data(),
                num_input,
                0,
                end_bit,
                stream_
            );
            if (sort_err != cudaSuccess) return false;

            temp_bytes                    = d_cub_temp_.capacity();
            const cudaError_t reduce_err = cub::DeviceReduce::ReduceByKey(
                d_cub_temp_.data(),
                temp_bytes,
                keys_sorted,
                discard_keys,
                gather_iterator,
                out_iterator,
                d_counts_.data(),
                SumVoxelAccumulators{},
                num_input,
                stream_
            );
            return reduce_err == cudaSuccess;
        };

        bool cub_ok = false;
        if (axis_bits <= kFastMortonMaxAxisBits) {
            const std::uint32_t invalid_key = (1U << end_bit) - 1U;
            cub_ok                          = launchSortAndReduce(
                reinterpret_cast<std::uint32_t*>(d_keys_in_.data()),
                reinterpret_cast<std::uint32_t*>(d_keys_sorted_.data()),
                invalid_key
            );
        } else {
            const std::uint64_t invalid_key = (end_bit >= 64) ? ~0ULL : ((1ULL << end_bit) - 1ULL);
            cub_ok                          = launchSortAndReduce(
                reinterpret_cast<std::uint64_t*>(d_keys_in_.data()),
                reinterpret_cast<std::uint64_t*>(d_keys_sorted_.data()),
                invalid_key
            );
        }
        if (!cub_ok) return 0;
    } else {
        last_axis_bits_ = 0;
        if (cudaMemsetAsync(d_counts_.data(), 0, 2 * sizeof(int), stream_) != cudaSuccess) {
            return 0;
        }
        filterPointsWithoutVoxelizationKernel<<<input_blocks, kThreadsPerBlock, 0, stream_>>>(
            d_source,
            num_input,
            sensor_to_base,
            range_max_sq,
            sensor_min_sq,
            d_points_.data(),
            max_points_,
            d_counts_.data()
        );
        if (cudaGetLastError() != cudaSuccess) return 0;
    }

    if (cudaMemcpyAsync(
            h_counts_pinned_.data(), d_counts_.data(), 2 * sizeof(int), cudaMemcpyDeviceToHost, stream_
        ) != cudaSuccess) {
        return 0;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return 0;

    const int raw_count   = h_counts_pinned_.data()[0];
    const int has_invalid = (effective_voxel_size > 1e-4f) ? h_counts_pinned_.data()[1] : 0;
    const int num_valid   = std::min(std::max(0, raw_count - has_invalid), max_points_);
    const auto t_end      = std::chrono::steady_clock::now();
    out_ms                = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return num_valid;
}

}  // namespace gn10::edf_matcher
