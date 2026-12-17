#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gn10_motion_prior/types.hpp"

namespace gn10::motion_prior {

class ScanBuffer
{
public:
    explicit ScanBuffer(double window_s = 0.0, size_t max_points = 200000);

    void setWindowSeconds(double window_s)
    {
        window_s_ = window_s;
    }

    double windowSeconds() const
    {
        return window_s_;
    }

    const std::vector<TimedPoint>& pushAndGet(
        const TimedPoint* incoming, size_t count, int64_t ref_stamp_ns
    );

    void clear();

private:
    double window_s_{0.0};
    size_t max_points_{200000};
    std::vector<TimedPoint> buffer_;
};

}  // namespace gn10::motion_prior