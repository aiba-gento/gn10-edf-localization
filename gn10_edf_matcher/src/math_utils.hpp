#pragma once

#include <cmath>

namespace gn10::edf_matcher {

inline float normalizeAngle(float angle)
{
    if (!std::isfinite(angle)) return 0.0f;
    constexpr float kTwoPi = 6.28318530717958647692f;
    return std::remainder(angle, kTwoPi);
}

}  // namespace gn10::edf_matcher