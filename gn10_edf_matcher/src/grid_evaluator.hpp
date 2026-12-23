#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "cuda_buffer.hpp"
#include "gn10_edf_matcher/types.hpp"

namespace gn10::edf_matcher {

class EdfTexture;

struct GridSpec {
    Pose6D center{};
    float range_x_m{0.0f}, range_y_m{0.0f}, step_xy_m{1.0f};
    float range_z_m{0.0f}, step_z_m{1.0f};
    float range_yaw_rad{0.0f}, step_yaw_rad{1.0f};
    float range_rp_rad{0.0f}, step_rp_rad{1.0f};
    float max_dist_thresh_m{0.20f};
    float distance_weight_r0_m{10.0f};
    int point_stride{1};
};

class GridEvaluator
{
public:
    explicit GridEvaluator(cudaStream_t stream);
    ~GridEvaluator() = default;

    GridEvaluator(const GridEvaluator&)            = delete;
    GridEvaluator& operator=(const GridEvaluator&) = delete;

    /**
     * @brief Evaluate all candidate poses in GridSpec on GPU and return the minimum-cost pose.
     * @param edf Uploaded GPU 3D EDF texture.
     * @param d_points Device pointer to interleaved XYZ points (3 floats/pt).
     * @param num_points Number of points in d_points.
     * @param spec 6DoF search grid center, ranges, steps, and cost parameters.
     * @param out_best_pose Output minimum-cost pose.
     * @param out_best_cost Output minimum clipped-L1 cost.
     * @param out_all_costs Optional host vector receiving all candidate costs (used by
     * GlobalSearcher).
     * @return true if evaluation succeeded; false on invalid grid or CUDA error.
     */
    bool evaluate(
        const EdfTexture& edf,
        const float* d_points,
        int num_points,
        const GridSpec& spec,
        Pose6D& out_best_pose,
        float& out_best_cost,
        std::vector<float>* out_all_costs = nullptr
    );

    /**
     * @brief Extract points whose EDF distance at pose is <= gate_dist into an internal GPU buffer.
     * @param edf Uploaded GPU 3D EDF texture.
     * @param d_points Device pointer to input XYZ points (3 floats/pt).
     * @param num_points Number of input points.
     * @param pose Reference pose in map frame.
     * @param gate_dist Distance threshold in meters for inlier acceptance.
     * @param out_d_inliers Output device pointer to compacted inlier points.
     * @return Number of extracted inlier points.
     */
    int filterInliers(
        const EdfTexture& edf,
        const float* d_points,
        int num_points,
        const Pose6D& pose,
        float gate_dist,
        const float*& out_d_inliers
    );

    /**
     * @brief Initialize a zero-sync GPU-resident multi-stage refinement pipeline.
     * @return true if GPU scratch buffers were reserved and initial state enqueued.
     */
    bool beginPipeline(
        const float* d_points,
        int num_points,
        float distance_weight_r0_m,
        const Pose6D& initial_pose,
        float initial_cost
    );

    /**
     * @brief Enqueue one grid refinement stage centered around the current device-resident pose
     * (zero CPU sync).
     */
    bool enqueueStage(const EdfTexture& edf, const GridSpec& relative_spec);

    /**
     * @brief Enqueue GPU-side inlier gating around the current device-resident pose (zero CPU
     * sync).
     */
    bool enqueueInlierGate(const EdfTexture& edf, float gate_dist_m, int min_inliers = 30);

    /**
     * @brief Synchronize once at the end of the refinement pipeline and read final pose, cost, and
     * inlier count.
     */
    bool finishPipeline(Pose6D& out_pose, float& out_cost, int& out_inlier_count);

    static Pose6D indexToPose(const GridSpec& spec, int idx);

private:
    bool ensureCostCapacity(int num_candidates);
    bool ensurePointCapacity(int num_points);

    cudaStream_t stream_{nullptr};
    int pipeline_max_points_{0};

    DeviceBuffer<float> d_costs_;
    DeviceBuffer<std::uint8_t> d_argmin_out_;
    PinnedHostBuffer<std::uint8_t> h_argmin_pinned_;
    DeviceBuffer<std::uint8_t> d_argmin_temp_;

    DeviceBuffer<float4> d_weighted_pts_;
    DeviceBuffer<float4> d_inliers_f4_;
    DeviceBuffer<float> d_weight_sums_;  // [0] = primary sum, [1] = gated inlier sum

    DeviceBuffer<float> d_inliers_;
    DeviceBuffer<int> d_inlier_count_;
    PinnedHostBuffer<int> h_inlier_count_pinned_;

    DeviceBuffer<std::uint8_t> d_pipeline_state_;
    PinnedHostBuffer<std::uint8_t> h_pipeline_result_;
};

}  // namespace gn10::edf_matcher