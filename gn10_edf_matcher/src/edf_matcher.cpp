#include "gn10_edf_matcher/edf_matcher.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>

#include "cloud_preprocessor.hpp"
#include "edf_texture.hpp"
#include "global_searcher.hpp"
#include "grid_evaluator.hpp"
#include "local_tracker.hpp"

namespace gn10::edf_matcher {

namespace {

constexpr int kMinValidMatchPoints = 20;

}  // namespace

struct EdfMatcher::Impl {
    MatcherConfig config;
    cudaStream_t stream{nullptr};
    std::unique_ptr<CloudPreprocessor> preprocessor;
    std::unique_ptr<GridEvaluator> evaluator;
    LocalTracker tracker;
    GlobalSearcher searcher;

    explicit Impl(const MatcherConfig& initial_config)
        : config(initial_config), tracker(initial_config.track), searcher(initial_config.track)
    {
        if (cudaStreamCreate(&stream) != cudaSuccess) {
            stream = nullptr;
        }
        preprocessor = std::make_unique<CloudPreprocessor>(
            static_cast<int>(config.preprocess.max_points), stream
        );
        evaluator = std::make_unique<GridEvaluator>(stream);
    }

    ~Impl()
    {
        preprocessor.reset();
        evaluator.reset();
        if (stream) {
            cudaStreamDestroy(stream);
        }
    }

    int preprocessCloud(
        const EdfMap& map,
        const Point3f* points,
        std::size_t count,
        const float* tf_base_sensor_3x4,
        double& out_preprocess_ms
    )
    {
        const EdfTexture& finest_edf       = map.levels().back();
        const float effective_voxel_size_m = (config.preprocess.voxel_size_m > 1e-4f)
                                                 ? config.preprocess.voxel_size_m
                                                 : finest_edf.metadata().resolution;
        return preprocessor->process(
            points,
            count,
            tf_base_sensor_3x4,
            config.preprocess,
            effective_voxel_size_m,
            out_preprocess_ms
        );
    }
};

EdfMatcher::EdfMatcher(const MatcherConfig& config) : impl_(std::make_unique<Impl>(config)) {}
EdfMatcher::~EdfMatcher() = default;

const MatcherConfig& EdfMatcher::config() const
{
    return impl_->config;
}

void EdfMatcher::setConfig(const MatcherConfig& config)
{
    const bool capacity_changed =
        (config.preprocess.max_points != impl_->config.preprocess.max_points);
    impl_->config = config;
    impl_->tracker.setConfig(config.track);
    impl_->searcher.setConfig(config.track);
    if (capacity_changed) {
        impl_->preprocessor = std::make_unique<CloudPreprocessor>(
            static_cast<int>(config.preprocess.max_points), impl_->stream
        );
    }
}

MatchResult EdfMatcher::match(
    const EdfMap& map,
    const Point3f* points,
    std::size_t count,
    const Pose6D& prior,
    const float* tf_base_sensor_3x4
)
{
    MatchResult result{};
    result.input_points = count;
    if (!map.valid()) {
        result.status = Status::InvalidMap;
        return result;
    }
    if (!points || count == 0) {
        result.status = Status::EmptyCloud;
        return result;
    }

    const auto t_start   = std::chrono::steady_clock::now();
    double preprocess_ms = 0.0;
    const int valid_point_count =
        impl_->preprocessCloud(map, points, count, tf_base_sensor_3x4, preprocess_ms);
    if (valid_point_count < kMinValidMatchPoints) {
        result.status        = Status::TooFewPoints;
        result.used_points   = static_cast<std::size_t>(valid_point_count);
        result.preprocess_ms = preprocess_ms;
        const auto t_end     = std::chrono::steady_clock::now();
        result.total_ms      = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        return result;
    }

    const EdfTexture& finest_edf = map.levels().back();
    result                       = impl_->tracker.track(
        *impl_->evaluator, finest_edf, impl_->preprocessor->pointsDevice(), valid_point_count, prior
    );
    result.input_points  = count;
    result.preprocess_ms = preprocess_ms;
    const auto t_end     = std::chrono::steady_clock::now();
    result.total_ms      = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return result;
}

GlobalSearchResult EdfMatcher::relocalize(
    const EdfMap& map,
    const Point3f* points,
    std::size_t count,
    const GlobalSearchConfig& search_config,
    const float* tf_base_sensor_3x4
)
{
    GlobalSearchResult result{};
    if (!map.valid()) {
        result.status = Status::InvalidMap;
        return result;
    }
    if (!points || count == 0) {
        result.status = Status::EmptyCloud;
        return result;
    }

    const auto t_start   = std::chrono::steady_clock::now();
    double preprocess_ms = 0.0;
    const int valid_point_count =
        impl_->preprocessCloud(map, points, count, tf_base_sensor_3x4, preprocess_ms);
    if (valid_point_count < kMinValidMatchPoints) {
        result.status    = Status::TooFewPoints;
        const auto t_end = std::chrono::steady_clock::now();
        result.total_ms  = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        return result;
    }

    result = impl_->searcher.relocalize(
        *impl_->evaluator,
        impl_->tracker,
        map.levels(),
        impl_->preprocessor->pointsDevice(),
        valid_point_count,
        search_config
    );
    const auto t_end = std::chrono::steady_clock::now();
    result.total_ms  = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return result;
}

}  // namespace gn10::edf_matcher
