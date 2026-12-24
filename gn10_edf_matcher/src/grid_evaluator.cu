#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cub/device/device_reduce.cuh>
#include <limits>

#include "edf_texture.hpp"
#include "grid_evaluator.hpp"
#include "math_utils.hpp"

namespace gn10::edf_matcher {

namespace {

constexpr int kPackThreads      = 256;
constexpr int kPoseBlockThreads = 128;
constexpr int kPointTileSize    = 128;
constexpr int kTargetGpuBlocks  = 64;
constexpr int kWarpSize         = 32;

struct EdfQueryParams {
    cudaTextureObject_t texture;
    float min_x, min_y, min_z;
    float inv_resolution;
    float max_dist;
    float inv_max_dist;
};

EdfQueryParams makeEdfQueryParams(const EdfTexture& edf)
{
    const EdfMetadata& metadata = edf.metadata();
    return EdfQueryParams{
        edf.textureObject(),
        metadata.min_x,
        metadata.min_y,
        metadata.min_z,
        1.0f / metadata.resolution,
        metadata.max_dist,
        1.0f / metadata.max_dist,
    };
}

struct RigidTransform3D {
    float r00, r01, r02;
    float r10, r11, r12;
    float r20, r21, r22;
    float tx, ty, tz;

    // Pre-bake EDF grid scaling (inv_resolution) and origin offset (-min_x/y/z) into the
    // 3x4 transform once per pose so the inner point loop directly yields texture coordinates.
    __host__ __device__ static RigidTransform3D fromPoseToEdfGrid(
        const Pose6D& pose, const EdfQueryParams& edf
    )
    {
        const float cos_roll  = cosf(pose.roll);
        const float sin_roll  = sinf(pose.roll);
        const float cos_pitch = cosf(pose.pitch);
        const float sin_pitch = sinf(pose.pitch);
        const float cos_yaw   = cosf(pose.yaw);
        const float sin_yaw   = sinf(pose.yaw);
        const float scale     = edf.inv_resolution;
        return RigidTransform3D{
            (cos_yaw * cos_pitch) * scale,
            (cos_yaw * sin_pitch * sin_roll - sin_yaw * cos_roll) * scale,
            (cos_yaw * sin_pitch * cos_roll + sin_yaw * sin_roll) * scale,
            (sin_yaw * cos_pitch) * scale,
            (sin_yaw * sin_pitch * sin_roll + cos_yaw * cos_roll) * scale,
            (sin_yaw * sin_pitch * cos_roll - cos_yaw * sin_roll) * scale,
            (-sin_pitch) * scale,
            (cos_pitch * sin_roll) * scale,
            (cos_pitch * cos_roll) * scale,
            (pose.x - edf.min_x) * scale,
            (pose.y - edf.min_y) * scale,
            (pose.z - edf.min_z) * scale,
        };
    }
};

// Center-agnostic 6DoF grid axes: works identically with Host-passed or Device-resident center
// Pose6D, and guarantees zero floating-point drift at the center index (index_x == half_steps_x =>
// offset == 0.0f).
struct GridAxes6D {
    int half_steps_x, half_steps_y, half_steps_z, half_steps_rp, half_steps_yaw;
    int count_x, count_y, count_z, count_roll, count_pitch, count_yaw;
    float step_xy_m, step_z_m, step_rp_rad, step_yaw_rad;

    __host__ __device__ std::int64_t total() const
    {
        return static_cast<std::int64_t>(count_x) * count_y * count_z * count_roll * count_pitch *
               count_yaw;
    }

    __host__ __device__ Pose6D indexToPose(const Pose6D& center, int flat_index) const
    {
        const int index_x = flat_index % count_x;
        flat_index /= count_x;
        const int index_y = flat_index % count_y;
        flat_index /= count_y;
        const int index_z = flat_index % count_z;
        flat_index /= count_z;
        const int index_roll = flat_index % count_roll;
        flat_index /= count_roll;
        const int index_pitch = flat_index % count_pitch;
        flat_index /= count_pitch;
        const int index_yaw = flat_index;
        return Pose6D{
            center.x + static_cast<float>(index_x - half_steps_x) * step_xy_m,
            center.y + static_cast<float>(index_y - half_steps_y) * step_xy_m,
            center.z + static_cast<float>(index_z - half_steps_z) * step_z_m,
            center.roll + static_cast<float>(index_roll - half_steps_rp) * step_rp_rad,
            center.pitch + static_cast<float>(index_pitch - half_steps_rp) * step_rp_rad,
            center.yaw + static_cast<float>(index_yaw - half_steps_yaw) * step_yaw_rad,
        };
    }
};

GridAxes6D buildGridAxes6D(const GridSpec& spec)
{
    auto computeHalfSteps = [](float range, float step) -> int {
        return (range > 1e-6f && step > 1e-6f) ? static_cast<int>(std::floor(range / step + 1e-4f))
                                               : 0;
    };
    GridAxes6D axes{};
    axes.half_steps_x   = computeHalfSteps(spec.range_x_m, spec.step_xy_m);
    axes.half_steps_y   = computeHalfSteps(spec.range_y_m, spec.step_xy_m);
    axes.half_steps_z   = computeHalfSteps(spec.range_z_m, spec.step_z_m);
    axes.half_steps_rp  = computeHalfSteps(spec.range_rp_rad, spec.step_rp_rad);
    axes.half_steps_yaw = computeHalfSteps(spec.range_yaw_rad, spec.step_yaw_rad);

    axes.count_x      = 2 * axes.half_steps_x + 1;
    axes.count_y      = 2 * axes.half_steps_y + 1;
    axes.count_z      = 2 * axes.half_steps_z + 1;
    axes.count_roll   = 2 * axes.half_steps_rp + 1;
    axes.count_pitch  = 2 * axes.half_steps_rp + 1;
    axes.count_yaw    = 2 * axes.half_steps_yaw + 1;
    axes.step_xy_m    = spec.step_xy_m;
    axes.step_z_m     = spec.step_z_m;
    axes.step_rp_rad  = spec.step_rp_rad;
    axes.step_yaw_rad = spec.step_yaw_rad;
    return axes;
}

struct PipelineResult {
    Pose6D pose;
    float cost;
    int inlier_count;
};

struct DevicePipelineState {
    Pose6D pose;
    float cost;
    int inlier_count;
    const float4* active_points;
    int active_count;
    const float* active_weight_sum;
};

__device__ __forceinline__ float normalizeAngleDevice(float angle)
{
    constexpr float kTwoPi = 6.28318530717958647692f;
    return remainderf(angle, kTwoPi);
}

__device__ __forceinline__ float warpReduceSum(float value)
{
    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

// Packs strided 3-float points into contiguous 16B-aligned float4 {x, y, z, w} and sums weights in
// 1 pass.
__global__ void packWeightedPointsKernel(
    const float* __restrict__ src_points,
    int num_sampled,
    int stride,
    float inv_weight_r0_sq,
    float4* __restrict__ dst_weighted_points,
    float* __restrict__ out_weight_sum
)
{
    constexpr int kWarps = kPackThreads / kWarpSize;
    __shared__ float shared_warp_weight[kWarps];

    const int sample_index = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane_id      = threadIdx.x & (kWarpSize - 1);
    const int warp_id      = threadIdx.x >> 5;

    float weight = 0.0f;
    if (sample_index < num_sampled) {
        const int src_index = sample_index * stride;
        const float local_x = src_points[src_index * 3 + 0];
        const float local_y = src_points[src_index * 3 + 1];
        const float local_z = src_points[src_index * 3 + 2];
        const float dist_sq = local_x * local_x + local_y * local_y + local_z * local_z;
        weight = (inv_weight_r0_sq > 0.0f) ? (1.0f / (1.0f + dist_sq * inv_weight_r0_sq)) : 1.0f;
        dst_weighted_points[sample_index] = make_float4(local_x, local_y, local_z, weight);
    }

    weight = warpReduceSum(weight);
    if (lane_id == 0) shared_warp_weight[warp_id] = weight;
    __syncthreads();

    if (warp_id == 0) {
        float block_weight = (lane_id < kWarps) ? shared_warp_weight[lane_id] : 0.0f;
        block_weight       = warpReduceSum(block_weight);
        if (lane_id == 0 && block_weight > 0.0f) {
            atomicAdd(out_weight_sum, block_weight);
        }
    }
}

// Core 2D Pose-Tiled evaluation body shared between Host-centered and Device-centered launches.
__device__ __forceinline__ void evaluatePoseTile2DBody(
    const EdfQueryParams& edf,
    const float4* __restrict__ weighted_points,
    int num_points,
    const float* __restrict__ d_weight_sum,
    const Pose6D& center,
    const GridAxes6D& axes,
    int total_poses,
    float max_dist_thresh_m,
    float4* shared_points,
    float* __restrict__ out_costs
)
{
    const int pose_index  = blockIdx.x * kPoseBlockThreads + threadIdx.x;
    const bool valid_pose = (pose_index < total_poses);

    const float total_weight = *d_weight_sum;
    if (num_points <= 0 || total_weight <= 1e-6f) {
        if (blockIdx.y == 0 && valid_pose) {
            out_costs[pose_index] = max_dist_thresh_m;
        }
        return;
    }

    const int points_per_split = (num_points + gridDim.y - 1) / gridDim.y;
    const int point_begin      = blockIdx.y * points_per_split;
    const int point_end        = min(num_points, point_begin + points_per_split);
    if (point_begin >= point_end) return;

    RigidTransform3D grid_transform{};
    if (valid_pose) {
        grid_transform =
            RigidTransform3D::fromPoseToEdfGrid(axes.indexToPose(center, pose_index), edf);
    }

    const float normalized_thresh = max_dist_thresh_m * edf.inv_max_dist;
    float cost_sum                = 0.0f;
    for (int tile_begin = point_begin; tile_begin < point_end; tile_begin += kPointTileSize) {
        const int tile_count = min(kPointTileSize, point_end - tile_begin);
        for (int k = threadIdx.x; k < tile_count; k += kPoseBlockThreads) {
            shared_points[k] = weighted_points[tile_begin + k];
        }
        __syncthreads();

        if (valid_pose) {
#pragma unroll 8
            for (int k = 0; k < tile_count; ++k) {
                const float4 point = shared_points[k];
                const float grid_x = grid_transform.r00 * point.x + grid_transform.r01 * point.y +
                                     grid_transform.r02 * point.z + grid_transform.tx;
                const float grid_y = grid_transform.r10 * point.x + grid_transform.r11 * point.y +
                                     grid_transform.r12 * point.z + grid_transform.ty;
                const float grid_z = grid_transform.r20 * point.x + grid_transform.r21 * point.y +
                                     grid_transform.r22 * point.z + grid_transform.tz;
                cost_sum +=
                    point.w *
                    fminf(tex3D<float>(edf.texture, grid_x, grid_y, grid_z), normalized_thresh);
            }
        }
        __syncthreads();
    }

    if (valid_pose) {
        const float normalized_cost = (cost_sum * edf.max_dist) / total_weight;
        if (gridDim.y == 1) {
            out_costs[pose_index] = normalized_cost;
        } else {
            atomicAdd(&out_costs[pose_index], normalized_cost);
        }
    }
}

__global__ void evaluateGrid2DKernel(
    EdfQueryParams edf,
    const float4* __restrict__ weighted_points,
    int num_points,
    const float* __restrict__ d_weight_sum,
    Pose6D center,
    GridAxes6D axes,
    int total_poses,
    float max_dist_thresh_m,
    float* __restrict__ out_costs
)
{
    __shared__ float4 shared_points[kPointTileSize];
    evaluatePoseTile2DBody(
        edf,
        weighted_points,
        num_points,
        d_weight_sum,
        center,
        axes,
        total_poses,
        max_dist_thresh_m,
        shared_points,
        out_costs
    );
}

__global__ void initPipelineStateKernel(
    DevicePipelineState* state,
    Pose6D initial_pose,
    float initial_cost,
    const float4* full_points,
    int num_points,
    const float* full_weight_sum
)
{
    state->pose              = initial_pose;
    state->cost              = initial_cost;
    state->inlier_count      = num_points;
    state->active_points     = full_points;
    state->active_count      = num_points;
    state->active_weight_sum = full_weight_sum;
}

__global__ void evaluateDeviceCenteredGrid2DKernel(
    EdfQueryParams edf,
    const DevicePipelineState* __restrict__ state,
    GridAxes6D axes,
    int total_poses,
    float max_dist_thresh_m,
    float* __restrict__ out_costs
)
{
    __shared__ float4 shared_points[kPointTileSize];
    evaluatePoseTile2DBody(
        edf,
        state->active_points,
        state->active_count,
        state->active_weight_sum,
        state->pose,
        axes,
        total_poses,
        max_dist_thresh_m,
        shared_points,
        out_costs
    );
}

// Single-block deterministic ArgMin that updates DevicePipelineState directly on GPU (zero CPU
// sync).
__global__ void selectBestDevicePoseKernel(
    const float* __restrict__ costs,
    int total_poses,
    GridAxes6D axes,
    DevicePipelineState* __restrict__ state
)
{
    constexpr int kThreads = 256;
    constexpr int kWarps   = kThreads / kWarpSize;
    __shared__ float shared_best_cost[kWarps];
    __shared__ int shared_best_index[kWarps];

    const int thread_id = threadIdx.x;
    const int lane_id   = thread_id & (kWarpSize - 1);
    const int warp_id   = thread_id >> 5;

    float best_cost = 1e30f;
    int best_index  = 0;
    for (int i = thread_id; i < total_poses; i += kThreads) {
        const float candidate_cost = costs[i];
        if (candidate_cost < best_cost) {
            best_cost  = candidate_cost;
            best_index = i;
        }
    }

    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        const float other_cost = __shfl_down_sync(0xffffffffu, best_cost, offset);
        const int other_index  = __shfl_down_sync(0xffffffffu, best_index, offset);
        if (other_cost < best_cost || (other_cost == best_cost && other_index < best_index)) {
            best_cost  = other_cost;
            best_index = other_index;
        }
    }
    if (lane_id == 0) {
        shared_best_cost[warp_id]  = best_cost;
        shared_best_index[warp_id] = best_index;
    }
    __syncthreads();

    if (warp_id == 0) {
        best_cost  = (lane_id < kWarps) ? shared_best_cost[lane_id] : 1e30f;
        best_index = (lane_id < kWarps) ? shared_best_index[lane_id] : 0;
        for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
            const float other_cost = __shfl_down_sync(0xffffffffu, best_cost, offset);
            const int other_index  = __shfl_down_sync(0xffffffffu, best_index, offset);
            if (other_cost < best_cost || (other_cost == best_cost && other_index < best_index)) {
                best_cost  = other_cost;
                best_index = other_index;
            }
        }
        if (lane_id == 0) {
            Pose6D next_pose = axes.indexToPose(state->pose, best_index);
            next_pose.yaw    = normalizeAngleDevice(next_pose.yaw);
            state->pose      = next_pose;
            state->cost      = best_cost;
        }
    }
}

__global__ void filterInliersAtDevicePoseKernel(
    EdfQueryParams edf,
    const float4* __restrict__ full_points,
    int num_points,
    const DevicePipelineState* __restrict__ state,
    float gate_dist_m,
    float4* __restrict__ out_inlier_points,
    int max_out_points,
    int* __restrict__ out_inlier_count,
    float* __restrict__ out_weight_sum
)
{
    constexpr int kWarps = kPackThreads / kWarpSize;
    __shared__ RigidTransform3D shared_transform;
    __shared__ float shared_warp_weight[kWarps];

    if (threadIdx.x == 0) {
        shared_transform = RigidTransform3D::fromPoseToEdfGrid(state->pose, edf);
    }
    __syncthreads();

    const RigidTransform3D grid_transform = shared_transform;
    const float normalized_gate           = gate_dist_m * edf.inv_max_dist;
    const int point_index                 = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane_id                     = threadIdx.x & (kWarpSize - 1);
    const int warp_id                     = threadIdx.x >> 5;

    float accepted_weight = 0.0f;
    if (point_index < num_points) {
        const float4 point = full_points[point_index];
        const float grid_x = grid_transform.r00 * point.x + grid_transform.r01 * point.y +
                             grid_transform.r02 * point.z + grid_transform.tx;
        const float grid_y = grid_transform.r10 * point.x + grid_transform.r11 * point.y +
                             grid_transform.r12 * point.z + grid_transform.ty;
        const float grid_z = grid_transform.r20 * point.x + grid_transform.r21 * point.y +
                             grid_transform.r22 * point.z + grid_transform.tz;
        if (tex3D<float>(edf.texture, grid_x, grid_y, grid_z) <= normalized_gate) {
            const int write_index = atomicAdd(out_inlier_count, 1);
            if (write_index < max_out_points) {
                out_inlier_points[write_index] = point;
                accepted_weight                = point.w;
            }
        }
    }

    accepted_weight = warpReduceSum(accepted_weight);
    if (lane_id == 0) shared_warp_weight[warp_id] = accepted_weight;
    __syncthreads();

    if (warp_id == 0) {
        float block_weight = (lane_id < kWarps) ? shared_warp_weight[lane_id] : 0.0f;
        block_weight       = warpReduceSum(block_weight);
        if (lane_id == 0 && block_weight > 0.0f) {
            atomicAdd(out_weight_sum, block_weight);
        }
    }
}

__global__ void commitInlierGateKernel(
    DevicePipelineState* __restrict__ state,
    const int* __restrict__ d_inlier_count,
    int max_out_points,
    int min_inliers,
    const float4* inlier_points,
    const float* inlier_weight_sum
)
{
    const int inlier_count = min(*d_inlier_count, max_out_points);
    state->inlier_count    = inlier_count;
    if (inlier_count >= min_inliers) {
        state->active_points     = inlier_points;
        state->active_count      = inlier_count;
        state->active_weight_sum = inlier_weight_sum;
    }
}

__global__ void exportPipelineResultKernel(
    const DevicePipelineState* __restrict__ state, PipelineResult* __restrict__ out_result
)
{
    out_result->pose         = state->pose;
    out_result->cost         = state->cost;
    out_result->inlier_count = state->inlier_count;
}

int choosePointSplits(int pose_blocks, int active_points)
{
    if (pose_blocks >= kTargetGpuBlocks || active_points <= 256) return 1;
    const int max_splits_by_points = std::max(1, active_points / 256);
    const int needed_splits        = std::max(1, kTargetGpuBlocks / std::max(1, pose_blocks));
    return std::min(needed_splits, max_splits_by_points);
}

}  // namespace

GridEvaluator::GridEvaluator(cudaStream_t stream) : stream_(stream)
{
    d_inlier_count_.allocate(1);
    d_weight_sums_.allocate(2);
    d_argmin_result_.allocate(sizeof(cub::KeyValuePair<int, float>));
    h_argmin_result_.allocate(sizeof(cub::KeyValuePair<int, float>));
    d_pipeline_state_.allocate(sizeof(DevicePipelineState) + sizeof(PipelineResult));
    h_pipeline_result_.allocate(sizeof(PipelineResult));
}

bool GridEvaluator::ensurePointCapacity(int num_points)
{
    const std::size_t required_points = static_cast<std::size_t>(std::max(1, num_points));
    if (required_points > d_weighted_points_.capacity()) {
        const std::size_t new_capacity = std::max<std::size_t>(
            required_points, std::max<std::size_t>(16384, d_weighted_points_.capacity() * 2)
        );
        if (!d_weighted_points_.allocate(new_capacity) ||
            !d_inlier_points_.allocate(new_capacity)) {
            return false;
        }
    }
    return true;
}

bool GridEvaluator::ensureCostCapacity(int num_candidates)
{
    if (static_cast<std::size_t>(num_candidates) <= d_costs_.capacity()) return true;

    const std::size_t new_cost_capacity =
        std::max<std::size_t>(num_candidates, std::max<std::size_t>(1024, d_costs_.capacity() * 2));
    if (!d_costs_.allocate(new_cost_capacity)) return false;

    std::size_t required_temp_bytes = 0;
    cub::DeviceReduce::ArgMin(
        nullptr,
        required_temp_bytes,
        d_costs_.data(),
        reinterpret_cast<cub::KeyValuePair<int, float>*>(d_argmin_result_.data()),
        static_cast<int>(new_cost_capacity),
        stream_
    );
    return d_argmin_temp_.reserve(required_temp_bytes);
}

Pose6D GridEvaluator::indexToPose(const GridSpec& spec, int flat_index)
{
    return buildGridAxes6D(spec).indexToPose(spec.center, flat_index);
}

bool GridEvaluator::evaluate(
    const EdfTexture& edf,
    const float* d_points,
    int num_points,
    const GridSpec& spec,
    Pose6D& out_best_pose,
    float& out_best_cost,
    std::vector<float>* out_all_costs
)
{
    if (!edf.valid() || num_points <= 0) return false;
    const GridAxes6D axes            = buildGridAxes6D(spec);
    const std::int64_t total_poses64 = axes.total();
    if (total_poses64 <= 0 || total_poses64 > std::numeric_limits<int>::max()) return false;
    const int total_poses = static_cast<int>(total_poses64);

    const int stride      = std::max(1, spec.point_stride);
    const int num_sampled = (num_points + stride - 1) / stride;
    if (num_sampled <= 0) return false;

    if (!ensureCostCapacity(total_poses) || !ensurePointCapacity(num_sampled)) return false;

    const float inv_weight_r0_sq =
        (spec.distance_weight_r0_m > 1e-4f)
            ? (1.0f / (spec.distance_weight_r0_m * spec.distance_weight_r0_m))
            : 0.0f;

    cudaMemsetAsync(d_weight_sums_.data(), 0, sizeof(float), stream_);
    const int pack_blocks = (num_sampled + kPackThreads - 1) / kPackThreads;
    packWeightedPointsKernel<<<pack_blocks, kPackThreads, 0, stream_>>>(
        d_points,
        num_sampled,
        stride,
        inv_weight_r0_sq,
        d_weighted_points_.data(),
        d_weight_sums_.data()
    );

    const int pose_blocks  = (total_poses + kPoseBlockThreads - 1) / kPoseBlockThreads;
    const int point_splits = choosePointSplits(pose_blocks, num_sampled);
    if (point_splits > 1) {
        cudaMemsetAsync(
            d_costs_.data(), 0, static_cast<std::size_t>(total_poses) * sizeof(float), stream_
        );
    }

    evaluateGrid2DKernel<<<dim3(pose_blocks, point_splits), kPoseBlockThreads, 0, stream_>>>(
        makeEdfQueryParams(edf),
        d_weighted_points_.data(),
        num_sampled,
        d_weight_sums_.data(),
        spec.center,
        axes,
        total_poses,
        spec.max_dist_thresh_m,
        d_costs_.data()
    );

    if (out_all_costs) {
        out_all_costs->resize(static_cast<std::size_t>(total_poses));
        cudaMemcpyAsync(
            out_all_costs->data(),
            d_costs_.data(),
            static_cast<std::size_t>(total_poses) * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream_
        );
    }

    auto* d_argmin_pair = reinterpret_cast<cub::KeyValuePair<int, float>*>(d_argmin_result_.data());
    std::size_t temp_bytes = d_argmin_temp_.capacity();
    cub::DeviceReduce::ArgMin(
        d_argmin_temp_.data(), temp_bytes, d_costs_.data(), d_argmin_pair, total_poses, stream_
    );

    cudaMemcpyAsync(
        h_argmin_result_.data(),
        d_argmin_pair,
        sizeof(cub::KeyValuePair<int, float>),
        cudaMemcpyDeviceToHost,
        stream_
    );
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;

    const auto& argmin_result =
        *reinterpret_cast<const cub::KeyValuePair<int, float>*>(h_argmin_result_.data());
    if (argmin_result.key < 0 || argmin_result.key >= total_poses ||
        !std::isfinite(argmin_result.value)) {
        return false;
    }

    out_best_pose     = axes.indexToPose(spec.center, argmin_result.key);
    out_best_pose.yaw = normalizeAngle(out_best_pose.yaw);
    out_best_cost     = argmin_result.value;
    return true;
}

bool GridEvaluator::beginPipeline(
    const float* d_points,
    int num_points,
    float distance_weight_r0_m,
    const Pose6D& initial_pose,
    float initial_cost
)
{
    if (!d_points || num_points <= 0) return false;
    if (!ensurePointCapacity(num_points)) return false;
    pipeline_max_points_ = num_points;

    const float inv_weight_r0_sq = (distance_weight_r0_m > 1e-4f)
                                       ? (1.0f / (distance_weight_r0_m * distance_weight_r0_m))
                                       : 0.0f;

    cudaMemsetAsync(d_weight_sums_.data(), 0, sizeof(float), stream_);
    const int pack_blocks = (num_points + kPackThreads - 1) / kPackThreads;
    packWeightedPointsKernel<<<pack_blocks, kPackThreads, 0, stream_>>>(
        d_points, num_points, 1, inv_weight_r0_sq, d_weighted_points_.data(), d_weight_sums_.data()
    );

    auto* d_state = reinterpret_cast<DevicePipelineState*>(d_pipeline_state_.data());
    initPipelineStateKernel<<<1, 1, 0, stream_>>>(
        d_state,
        initial_pose,
        initial_cost,
        d_weighted_points_.data(),
        num_points,
        d_weight_sums_.data()
    );
    return true;
}

bool GridEvaluator::enqueueStage(const EdfTexture& edf, const GridSpec& relative_spec)
{
    if (!edf.valid() || pipeline_max_points_ <= 0) return false;
    const GridAxes6D axes            = buildGridAxes6D(relative_spec);
    const std::int64_t total_poses64 = axes.total();
    if (total_poses64 <= 0 || total_poses64 > std::numeric_limits<int>::max()) return false;
    const int total_poses = static_cast<int>(total_poses64);

    if (!ensureCostCapacity(total_poses)) return false;

    const int pose_blocks  = (total_poses + kPoseBlockThreads - 1) / kPoseBlockThreads;
    const int point_splits = choosePointSplits(pose_blocks, pipeline_max_points_);
    if (point_splits > 1) {
        cudaMemsetAsync(
            d_costs_.data(), 0, static_cast<std::size_t>(total_poses) * sizeof(float), stream_
        );
    }

    auto* d_state = reinterpret_cast<DevicePipelineState*>(d_pipeline_state_.data());
    evaluateDeviceCenteredGrid2DKernel<<<
        dim3(pose_blocks, point_splits),
        kPoseBlockThreads,
        0,
        stream_>>>(
        makeEdfQueryParams(edf),
        d_state,
        axes,
        total_poses,
        relative_spec.max_dist_thresh_m,
        d_costs_.data()
    );
    selectBestDevicePoseKernel<<<1, 256, 0, stream_>>>(d_costs_.data(), total_poses, axes, d_state);
    return true;
}

bool GridEvaluator::enqueueInlierGate(const EdfTexture& edf, float gate_dist_m, int min_inliers)
{
    if (!edf.valid() || pipeline_max_points_ <= 0) return false;

    cudaMemsetAsync(d_inlier_count_.data(), 0, sizeof(int), stream_);
    cudaMemsetAsync(d_weight_sums_.data() + 1, 0, sizeof(float), stream_);

    auto* d_state            = reinterpret_cast<DevicePipelineState*>(d_pipeline_state_.data());
    const int max_out_points = static_cast<int>(d_inlier_points_.capacity());
    const int blocks         = (pipeline_max_points_ + kPackThreads - 1) / kPackThreads;
    filterInliersAtDevicePoseKernel<<<blocks, kPackThreads, 0, stream_>>>(
        makeEdfQueryParams(edf),
        d_weighted_points_.data(),
        pipeline_max_points_,
        d_state,
        gate_dist_m,
        d_inlier_points_.data(),
        max_out_points,
        d_inlier_count_.data(),
        d_weight_sums_.data() + 1
    );
    commitInlierGateKernel<<<1, 1, 0, stream_>>>(
        d_state,
        d_inlier_count_.data(),
        max_out_points,
        min_inliers,
        d_inlier_points_.data(),
        d_weight_sums_.data() + 1
    );
    return true;
}

bool GridEvaluator::finishPipeline(Pose6D& out_pose, float& out_cost, int& out_inlier_count)
{
    auto* d_state = reinterpret_cast<const DevicePipelineState*>(d_pipeline_state_.data());
    auto* d_pipeline_result =
        reinterpret_cast<PipelineResult*>(d_pipeline_state_.data() + sizeof(DevicePipelineState));

    exportPipelineResultKernel<<<1, 1, 0, stream_>>>(d_state, d_pipeline_result);
    cudaMemcpyAsync(
        h_pipeline_result_.data(),
        d_pipeline_result,
        sizeof(PipelineResult),
        cudaMemcpyDeviceToHost,
        stream_
    );
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;

    const auto& pipeline_result =
        *reinterpret_cast<const PipelineResult*>(h_pipeline_result_.data());
    if (!std::isfinite(pipeline_result.cost)) return false;

    out_pose         = pipeline_result.pose;
    out_pose.yaw     = normalizeAngle(out_pose.yaw);
    out_cost         = pipeline_result.cost;
    out_inlier_count = pipeline_result.inlier_count;
    return true;
}

}  // namespace gn10::edf_matcher
