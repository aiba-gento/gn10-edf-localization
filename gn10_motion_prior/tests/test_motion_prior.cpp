#include <gtest/gtest.h>

#include <cmath>

#include "gn10_motion_prior/motion_prior.hpp"

using namespace gn10::motion_prior;

namespace {
constexpr float kPi        = 3.14159265358979323846f;
constexpr int64_t kSecToNs = 1'000'000'000LL;
}  // namespace
