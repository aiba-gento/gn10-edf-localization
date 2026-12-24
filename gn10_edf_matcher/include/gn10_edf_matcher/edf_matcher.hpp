#pragma once

#include <cstddef>
#include <memory>

#include "gn10_edf_matcher/edf_map.hpp"
#include "gn10_edf_matcher/types.hpp"

namespace gn10::edf_matcher {

class EdfMatcher
{
public:
    explicit EdfMatcher(const MatcherConfig& config = {});
    ~EdfMatcher();

    EdfMatcher(const EdfMatcher&)            = delete;
    EdfMatcher& operator=(const EdfMatcher&) = delete;

    MatchResult match(
        const EdfMap& map,
        const Point3f* points,
        std::size_t count,
        const Pose6D& prior,
        const float* tf_base_sensor_3x4 = nullptr
    );

    GlobalSearchResult relocalize(
        const EdfMap& map,
        const Point3f* points,
        std::size_t count,
        const GlobalSearchConfig& search_config,
        const float* tf_base_sensor_3x4 = nullptr
    );

    const MatcherConfig& config() const;
    void setConfig(const MatcherConfig& config);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gn10::edf_matcher
