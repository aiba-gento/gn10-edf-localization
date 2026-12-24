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
    const EdfMetadata& m = edf.metadata();
    return EdfQueryParams{
        edf.textureObject(),
        m.min_x,
        m.min_y,
        m.min_z,
        1.0f / m.resolution,
        m.max_dist,
        1.0f / m.max_dist,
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
        const float cr = cosf(pose.roll), sr = sinf(pose.roll);
        const float cp = cosf(pose.pitch), sp = sinf(pose.pitch);
        const float cy = cosf(pose.yaw), sy = sinf(pose.yaw);
        const float s = edf.inv_resolution;
        return RigidTransform3D{
            (cy * cp) * s,
            (cy * sp * sr - sy * cr) * s,
            (cy * sp * cr + sy * sr) * s,
            (sy * cp) * s,
            (sy * sp * sr + cy * cr) * s,
            (sy * sp * cr - cy * sr) * s,
            (-sp) * s,
            (cp * sr) * s,
            (cp * cr) * s,
            (pose.x - edf.min_x) * s,
            (pose.y - edf.min_y) * s,
            (pose.z - edf.min_z) * s,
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
    const float4* active_pts;
    int active_count;
    const float* active_weight_sum;
};

__device__ __forceinline__ float normalizeAngleDevice(float angle)
{
    constexpr float kTwoPi = 6.28318530717958647692f;
    return remainderf(angle, kTwoPi);
}

__device__ __forceinline__ float warpReduceSum(float val)
{
    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Packs strided 3-float points into contiguous 16B-aligned float4 {x, y, z, w} and sums weights in
// 1 pass.
__global__ void packWeightedPointsKernel(
    const float* __restrict__ src_pts,
    int num_sampled,
    int stride,
    float inv_r0_sq,
    float4* __restrict__ dst_f4,
    float* __restrict__ out_weight_sum
)
{
    constexpr int kWarps = kPackThreads / kWarpSize;
    __shared__ float s_warp_w[kWarps];

    const int k       = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane_id = threadIdx.x & (kWarpSize - 1);
    const int warp_id = threadIdx.x >> 5;

    float w = 0.0f;
    if (k < num_sampled) {
        const int src_i = k * stride;
        const float lx  = src_pts[src_i * 3 + 0];
        const float ly  = src_pts[src_i * 3 + 1];
        const float lz  = src_pts[src_i * 3 + 2];
        w = (inv_r0_sq > 0.0f) ? (1.0f / (1.0f + (lx * lx + ly * ly + lz * lz) * inv_r0_sq)) : 1.0f;
        dst_f4[k] = make_float4(lx, ly, lz, w);
    }

    w = warpReduceSum(w);
    if (lane_id == 0) s_warp_w[warp_id] = w;
    __syncthreads();

    if (warp_id == 0) {
        float block_w = (lane_id < kWarps) ? s_warp_w[lane_id] : 0.0f;
        block_w       = warpReduceSum(block_w);
        if (lane_id == 0 && block_w > 0.0f) {
            atomicAdd(out_weight_sum, block_w);
        }
    }
}

// Core 2D Pose-Tiled evaluation body shared between Host-centered and Device-centered launches.
__device__ __forceinline__ void evaluatePoseTile2DBody(
    const EdfQueryParams& edf,
    const float4* __restrict__ weighted_pts,
    int num_points,
    const float* __restrict__ d_weight_sum,
    const Pose6D& center,
    const GridAxes6D& axes,
    int total_poses,
    float max_dist_thresh,
    float4* s_pts,
    float* __restrict__ out_costs
)
{
    const int pose_idx    = blockIdx.x * kPoseBlockThreads + threadIdx.x;
    const bool valid_pose = (pose_idx < total_poses);

    const float total_w = *d_weight_sum;
    if (num_points <= 0 || total_w <= 1e-6f) {
        if (blockIdx.y == 0 && valid_pose) {
            out_costs[pose_idx] = max_dist_thresh;
        }
        return;
    }

    const int pts_per_split = (num_points + gridDim.y - 1) / gridDim.y;
    const int pt_begin      = blockIdx.y * pts_per_split;
    const int pt_end        = min(num_points, pt_begin + pts_per_split);
    if (pt_begin >= pt_end) return;

    RigidTransform3D tf{};
    if (valid_pose) {
        tf = RigidTransform3D::fromPoseToEdfGrid(axes.indexToPose(center, pose_idx), edf);
    }

    const float norm_thresh = max_dist_thresh * edf.inv_max_dist;
    float cost              = 0.0f;
    for (int base = pt_begin; base < pt_end; base += kPointTileSize) {
        const int count = min(kPointTileSize, pt_end - base);
        for (int k = threadIdx.x; k < count; k += kPoseBlockThreads) {
            s_pts[k] = weighted_pts[base + k];
        }
        __syncthreads();

        if (valid_pose) {
#pragma unroll 8
            for (int k = 0; k < count; ++k) {
                const float4 pt = s_pts[k];
                const float gx  = tf.r00 * pt.x + tf.r01 * pt.y + tf.r02 * pt.z + tf.tx;
                const float gy  = tf.r10 * pt.x + tf.r11 * pt.y + tf.r12 * pt.z + tf.ty;
                const float gz  = tf.r20 * pt.x + tf.r21 * pt.y + tf.r22 * pt.z + tf.tz;
                cost += pt.w * fminf(tex3D<float>(edf.texture, gx, gy, gz), norm_thresh);
            }
        }
        __syncthreads();
    }

    if (valid_pose) {
        const float normalized_cost = (cost * edf.max_dist) / total_w;
        if (gridDim.y == 1) {
            out_costs[pose_idx] = normalized_cost;
        } else {
            atomicAdd(&out_costs[pose_idx], normalized_cost);
        }
    }
}

__global__ void evaluateGrid2DKernel(
    EdfQueryParams edf,
    const float4* __restrict__ weighted_pts,
    int num_points,
    const float* __restrict__ d_weight_sum,
    Pose6D center,
    GridAxes6D axes,
    int total_poses,
    float max_dist_thresh,
    float* __restrict__ out_costs
)
{
    __shared__ float4 s_pts[kPointTileSize];
    evaluatePoseTile2DBody(
        edf,
        weighted_pts,
        num_points,
        d_weight_sum,
        center,
        axes,
        total_poses,
        max_dist_thresh,
        s_pts,
        out_costs
    );
}

__global__ void initPipelineStateKernel(
    DevicePipelineState* state,
    Pose6D initial_pose,
    float initial_cost,
    const float4* full_pts,
    int num_points,
    const float* full_weight_sum
)
{
    state->pose              = initial_pose;
    state->cost              = initial_cost;
    state->inlier_count      = num_points;
    state->active_pts        = full_pts;
    state->active_count      = num_points;
    state->active_weight_sum = full_weight_sum;
}

__global__ void evaluateDeviceCenteredGrid2DKernel(
    EdfQueryParams edf,
    const DevicePipelineState* __restrict__ state,
    GridAxes6D axes,
    int total_poses,
    float max_dist_thresh,
    float* __restrict__ out_costs
)
{
    __shared__ float4 s_pts[kPointTileSize];
    evaluatePoseTile2DBody(
        edf,
        state->active_pts,
        state->active_count,
        state->active_weight_sum,
        state->pose,
        axes,
        total_poses,
        max_dist_thresh,
        s_pts,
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
    __shared__ float s_val[kWarps];
    __shared__ int s_idx[kWarps];

    const int tid     = threadIdx.x;
    const int lane_id = tid & (kWarpSize - 1);
    const int warp_id = tid >> 5;

    float best_val = 1e30f;
    int best_idx   = 0;
    for (int i = tid; i < total_poses; i += kThreads) {
        const float v = costs[i];
        if (v < best_val) {
            best_val = v;
            best_idx = i;
        }
    }

    for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
        const float other_v = __shfl_down_sync(0xffffffffu, best_val, offset);
        const int other_i   = __shfl_down_sync(0xffffffffu, best_idx, offset);
        if (other_v < best_val || (other_v == best_val && other_i < best_idx)) {
            best_val = other_v;
            best_idx = other_i;
        }
    }
    if (lane_id == 0) {
        s_val[warp_id] = best_val;
        s_idx[warp_id] = best_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        best_val = (lane_id < kWarps) ? s_val[lane_id] : 1e30f;
        best_idx = (lane_id < kWarps) ? s_idx[lane_id] : 0;
        for (int offset = kWarpSize >> 1; offset > 0; offset >>= 1) {
            const float other_v = __shfl_down_sync(0xffffffffu, best_val, offset);
            const int other_i   = __shfl_down_sync(0xffffffffu, best_idx, offset);
            if (other_v < best_val || (other_v == best_val && other_i < best_idx)) {
                best_val = other_v;
                best_idx = other_i;
            }
        }
        if (lane_id == 0) {
            Pose6D next = axes.indexToPose(state->pose, best_idx);
            next.yaw    = normalizeAngleDevice(next.yaw);
            state->pose = next;
            state->cost = best_val;
        }
    }
}

__global__ void filterInliersAtDevicePoseKernel(
    EdfQueryParams edf,
    const float4* __restrict__ full_pts,
    int num_points,
    const DevicePipelineState* __restrict__ state,
    float gate_dist,
    float4* __restrict__ out_inliers_f4,
    int max_out,
    int* __restrict__ out_count,
    float* __restrict__ out_weight_sum
)
{
    constexpr int kWarps = kPackThreads / kWarpSize;
    __shared__ RigidTransform3D s_tf;
    __shared__ float s_warp_w[kWarps];

    if (threadIdx.x == 0) {
        s_tf = RigidTransform3D::fromPoseToEdfGrid(state->pose, edf);
    }
    __syncthreads();

    const RigidTransform3D tf = s_tf;
    const float norm_gate     = gate_dist * edf.inv_max_dist;
    const int i               = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane_id         = threadIdx.x & (kWarpSize - 1);
    const int warp_id         = threadIdx.x >> 5;

    float accepted_w = 0.0f;
    if (i < num_points) {
        const float4 pt = full_pts[i];
        const float gx  = tf.r00 * pt.x + tf.r01 * pt.y + tf.r02 * pt.z + tf.tx;
        const float gy  = tf.r10 * pt.x + tf.r11 * pt.y + tf.r12 * pt.z + tf.ty;
        const float gz  = tf.r20 * pt.x + tf.r21 * pt.y + tf.r22 * pt.z + tf.tz;
        if (tex3D<float>(edf.texture, gx, gy, gz) <= norm_gate) {
            const int idx = atomicAdd(out_count, 1);
            if (idx < max_out) {
                out_inliers_f4[idx] = pt;
                accepted_w          = pt.w;
            }
        }
    }

    accepted_w = warpReduceSum(accepted_w);
    if (lane_id == 0) s_warp_w[warp_id] = accepted_w;
    __syncthreads();

    if (warp_id == 0) {
        float block_w = (lane_id < kWarps) ? s_warp_w[lane_id] : 0.0f;
        block_w       = warpReduceSum(block_w);
        if (lane_id == 0 && block_w > 0.0f) {
            atomicAdd(out_weight_sum, block_w);
        }
    }
}

__global__ void commitInlierGateKernel(
    DevicePipelineState* __restrict__ state,
    const int* __restrict__ d_inlier_count,
    int max_out,
    int min_inliers,
    const float4* inliers_f4,
    const float* inlier_weight_sum,
    PipelineResult* __restrict__ d_out_snapshot
)
{
    const int n_in      = min(*d_inlier_count, max_out);
    state->inlier_count = n_in;
    if (n_in >= min_inliers) {
        state->active_pts        = inliers_f4;
        state->active_count      = n_in;
        state->active_weight_sum = inlier_weight_sum;
    }
    if (d_out_snapshot) {
        d_out_snapshot->inlier_count = n_in;
    }
}

__global__ void exportPipelineResultKernel(
    const DevicePipelineState* __restrict__ state, PipelineResult* __restrict__ out_res
)
{
    out_res->pose         = state->pose;
    out_res->cost         = state->cost;
    out_res->inlier_count = state->inlier_count;
}

int choosePointSplits(int pose_blocks, int active_points)
{
    if (pose_blocks >= kTargetGpuBlocks || active_points <= 256) return 1;
    const int max_by_pts = std::max(1, active_points / 256);
    const int needed     = std::max(1, kTargetGpuBlocks / std::max(1, pose_blocks));
    return std::min(needed, max_by_pts);
}

}  // namespace

GridEvaluator::GridEvaluator(cudaStream_t stream) : stream_(stream)
{
    d_inlier_count_.allocate(1);
    d_weight_sums_.allocate(2);
    d_argmin_out_.allocate(sizeof(cub::KeyValuePair<int, float>));
    h_argmin_pinned_.allocate(sizeof(cub::KeyValuePair<int, float>));
    d_pipeline_state_.allocate(sizeof(DevicePipelineState) + sizeof(PipelineResult));
    h_pipeline_result_.allocate(sizeof(PipelineResult));
}

bool GridEvaluator::ensurePointCapacity(int num_points)
{
    const std::size_t req = static_cast<std::size_t>(std::max(1, num_points));
    if (req > d_weighted_pts_.capacity()) {
        const std::size_t next = std::max<std::size_t>(
            req, std::max<std::size_t>(16384, d_weighted_pts_.capacity() * 2)
        );
        if (!d_weighted_pts_.allocate(next) || !d_inliers_f4_.allocate(next)) return false;
    }
    return true;
}

bool GridEvaluator::ensureCostCapacity(int num_candidates)
{
    if (static_cast<std::size_t>(num_candidates) <= d_costs_.capacity()) return true;

    const std::size_t next_cap =
        std::max<std::size_t>(num_candidates, std::max<std::size_t>(1024, d_costs_.capacity() * 2));
    if (!d_costs_.allocate(next_cap)) return false;

    std::size_t required_temp_bytes = 0;
    cub::DeviceReduce::ArgMin(
        nullptr,
        required_temp_bytes,
        d_costs_.data(),
        reinterpret_cast<cub::KeyValuePair<int, float>*>(d_argmin_out_.data()),
        static_cast<int>(next_cap),
        stream_
    );
    return d_argmin_temp_.reserve(required_temp_bytes);
}

Pose6D GridEvaluator::indexToPose(const GridSpec& spec, int idx)
{
    return buildGridAxes6D(spec).indexToPose(spec.center, idx);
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
    const GridAxes6D axes      = buildGridAxes6D(spec);
    const std::int64_t total64 = axes.total();
    if (total64 <= 0 || total64 > std::numeric_limits<int>::max()) return false;
    const int total = static_cast<int>(total64);

    const int stride      = std::max(1, spec.point_stride);
    const int num_sampled = (num_points + stride - 1) / stride;
    if (num_sampled <= 0) return false;

    if (!ensureCostCapacity(total) || !ensurePointCapacity(num_sampled)) return false;

    const float inv_r0_sq = (spec.distance_weight_r0_m > 1e-4f)
                                ? (1.0f / (spec.distance_weight_r0_m * spec.distance_weight_r0_m))
                                : 0.0f;

    cudaMemsetAsync(d_weight_sums_.data(), 0, sizeof(float), stream_);
    const int pack_blocks = (num_sampled + kPackThreads - 1) / kPackThreads;
    packWeightedPointsKernel<<<pack_blocks, kPackThreads, 0, stream_>>>(
        d_points, num_sampled, stride, inv_r0_sq, d_weighted_pts_.data(), d_weight_sums_.data()
    );

    const int pose_blocks  = (total + kPoseBlockThreads - 1) / kPoseBlockThreads;
    const int point_splits = choosePointSplits(pose_blocks, num_sampled);
    if (point_splits > 1) {
        cudaMemsetAsync(
            d_costs_.data(), 0, static_cast<std::size_t>(total) * sizeof(float), stream_
        );
    }

    evaluateGrid2DKernel<<<dim3(pose_blocks, point_splits), kPoseBlockThreads, 0, stream_>>>(
        makeEdfQueryParams(edf),
        d_weighted_pts_.data(),
        num_sampled,
        d_weight_sums_.data(),
        spec.center,
        axes,
        total,
        spec.max_dist_thresh_m,
        d_costs_.data()
    );

    if (out_all_costs) {
        out_all_costs->resize(static_cast<std::size_t>(total));
        cudaMemcpyAsync(
            out_all_costs->data(),
            d_costs_.data(),
            static_cast<std::size_t>(total) * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream_
        );
    }

    auto* d_result     = reinterpret_cast<cub::KeyValuePair<int, float>*>(d_argmin_out_.data());
    std::size_t temp_b = d_argmin_temp_.capacity();
    cub::DeviceReduce::ArgMin(
        d_argmin_temp_.data(), temp_b, d_costs_.data(), d_result, total, stream_
    );

    cudaMemcpyAsync(
        h_argmin_pinned_.data(),
        d_result,
        sizeof(cub::KeyValuePair<int, float>),
        cudaMemcpyDeviceToHost,
        stream_
    );
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;

    const auto& h_res =
        *reinterpret_cast<const cub::KeyValuePair<int, float>*>(h_argmin_pinned_.data());
    if (h_res.key < 0 || h_res.key >= total || !std::isfinite(h_res.value)) return false;

    out_best_pose     = axes.indexToPose(spec.center, h_res.key);
    out_best_pose.yaw = normalizeAngle(out_best_pose.yaw);
    out_best_cost     = h_res.value;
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

    const float inv_r0_sq = (distance_weight_r0_m > 1e-4f)
                                ? (1.0f / (distance_weight_r0_m * distance_weight_r0_m))
                                : 0.0f;

    cudaMemsetAsync(d_weight_sums_.data(), 0, sizeof(float), stream_);
    const int pack_blocks = (num_points + kPackThreads - 1) / kPackThreads;
    packWeightedPointsKernel<<<pack_blocks, kPackThreads, 0, stream_>>>(
        d_points, num_points, 1, inv_r0_sq, d_weighted_pts_.data(), d_weight_sums_.data()
    );

    auto* d_state = reinterpret_cast<DevicePipelineState*>(d_pipeline_state_.data());
    initPipelineStateKernel<<<1, 1, 0, stream_>>>(
        d_state,
        initial_pose,
        initial_cost,
        d_weighted_pts_.data(),
        num_points,
        d_weight_sums_.data()
    );
    return true;
}

bool GridEvaluator::enqueueStage(const EdfTexture& edf, const GridSpec& relative_spec)
{
    if (!edf.valid() || pipeline_max_points_ <= 0) return false;
    const GridAxes6D axes      = buildGridAxes6D(relative_spec);
    const std::int64_t total64 = axes.total();
    if (total64 <= 0 || total64 > std::numeric_limits<int>::max()) return false;
    const int total = static_cast<int>(total64);

    if (!ensureCostCapacity(total)) return false;

    const int pose_blocks  = (total + kPoseBlockThreads - 1) / kPoseBlockThreads;
    const int point_splits = choosePointSplits(pose_blocks, pipeline_max_points_);
    if (point_splits > 1) {
        cudaMemsetAsync(
            d_costs_.data(), 0, static_cast<std::size_t>(total) * sizeof(float), stream_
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
        total,
        relative_spec.max_dist_thresh_m,
        d_costs_.data()
    );
    selectBestDevicePoseKernel<<<1, 256, 0, stream_>>>(d_costs_.data(), total, axes, d_state);
    return true;
}

bool GridEvaluator::enqueueInlierGate(const EdfTexture& edf, float gate_dist_m, int min_inliers)
{
    if (!edf.valid() || pipeline_max_points_ <= 0) return false;

    cudaMemsetAsync(d_inlier_count_.data(), 0, sizeof(int), stream_);
    cudaMemsetAsync(d_weight_sums_.data() + 1, 0, sizeof(float), stream_);

    auto* d_state     = reinterpret_cast<DevicePipelineState*>(d_pipeline_state_.data());
    const int max_out = static_cast<int>(d_inliers_f4_.capacity());
    const int blocks  = (pipeline_max_points_ + kPackThreads - 1) / kPackThreads;
    filterInliersAtDevicePoseKernel<<<blocks, kPackThreads, 0, stream_>>>(
        makeEdfQueryParams(edf),
        d_weighted_pts_.data(),
        pipeline_max_points_,
        d_state,
        gate_dist_m,
        d_inliers_f4_.data(),
        max_out,
        d_inlier_count_.data(),
        d_weight_sums_.data() + 1
    );
    commitInlierGateKernel<<<1, 1, 0, stream_>>>(
        d_state,
        d_inlier_count_.data(),
        max_out,
        min_inliers,
        d_inliers_f4_.data(),
        d_weight_sums_.data() + 1,
        nullptr
    );
    return true;
}

bool GridEvaluator::finishPipeline(Pose6D& out_pose, float& out_cost, int& out_inlier_count)
{
    auto* d_state = reinterpret_cast<const DevicePipelineState*>(d_pipeline_state_.data());
    auto* d_result =
        reinterpret_cast<PipelineResult*>(d_pipeline_state_.data() + sizeof(DevicePipelineState));

    exportPipelineResultKernel<<<1, 1, 0, stream_>>>(d_state, d_result);
    cudaMemcpyAsync(
        h_pipeline_result_.data(), d_result, sizeof(PipelineResult), cudaMemcpyDeviceToHost, stream_
    );
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;

    const auto& res = *reinterpret_cast<const PipelineResult*>(h_pipeline_result_.data());
    if (!std::isfinite(res.cost)) return false;

    out_pose         = res.pose;
    out_pose.yaw     = normalizeAngle(out_pose.yaw);
    out_cost         = res.cost;
    out_inlier_count = res.inlier_count;
    return true;
}

}  // namespace gn10::edf_matcher
