#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gn10_motion_prior/types.hpp"

namespace gn10::motion_prior {

/**
 * @brief Time-windowed LiDAR point buffer (not thread-safe).
 *
 */
class ScanBuffer
{
public:
    explicit ScanBuffer(double window_s = 0.0, std::size_t max_points = 200000);

    void setWindowSeconds(double window_s)
    {
        window_s_ = window_s;
    }

    double windowSeconds() const
    {
        return window_s_;
    }

    /**
     * @brief Push incoming points into the buffer and return the current windowed point cloud.
     *
     * @param incoming Pointer to incoming point array
     * @param count Number of points in incoming
     * @param ref_stamp_ns Reference timestamp for window cutoff [ns]
     * @return const std::vector<TimedPoint>& Reference to the internal point buffer (valid until
     * the next pushAndGet() or clear())
     */
    const std::vector<TimedPoint>& pushAndGet(
        const TimedPoint* incoming, std::size_t count, std::int64_t ref_stamp_ns
    );

    void clear();

private:
    double window_s_{0.0};
    std::size_t max_points_{200000};
    std::vector<TimedPoint> buffer_;
};

}  // namespace gn10::motion_prior