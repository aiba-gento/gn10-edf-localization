#include "gn10_motion_prior/scan_buffer.hpp"

#include <algorithm>

namespace {
constexpr double kMinWindowS = 1e-6;
constexpr double kSecToNs    = 1e9;
}  // namespace

namespace gn10::motion_prior {

ScanBuffer::ScanBuffer(double window_s, std::size_t max_points)
    : window_s_(window_s), max_points_(max_points)
{
}

void ScanBuffer::clear()
{
    buffer_.clear();
}

const std::vector<TimedPoint>& ScanBuffer::pushAndGet(
    const TimedPoint* incoming, std::size_t count, std::int64_t ref_stamp_ns
)
{
    // No window mode (window_s_ approx. equal 0)
    if (window_s_ <= kMinWindowS) {
        // Guard null pointer and invalid configuration
        if (!incoming || count == 0 || max_points_ == 0) {
            buffer_.clear();
            return buffer_;
        }
        // Keep only the latest max_points_ points
        const std::size_t offset = (count > max_points_) ? (count - max_points_) : 0;
        buffer_.assign(incoming + offset, incoming + count);
        return buffer_;
    }

    // Calculate a cutoff timestamp
    const std::int64_t cutoff = ref_stamp_ns - static_cast<std::int64_t>(window_s_ * kSecToNs);
    // If incoming points are null, erase old points only.
    buffer_.erase(
        std::remove_if(
            buffer_.begin(),
            buffer_.end(),
            [cutoff](const TimedPoint& p) { return p.stamp_ns < cutoff; }
        ),
        buffer_.end()
    );

    if (incoming && count > 0) {
        if (count >= max_points_) {  // Incoming points over the max_points_
            // erase all old points and add latest incoming points
            buffer_.assign(incoming + (count - max_points_), incoming + count);
        } else {
            if (buffer_.size() > max_points_ - count) {
                // Incoming + existing points over the max_points_
                const std::size_t overflow = buffer_.size() - (max_points_ - count);
                buffer_.erase(
                    buffer_.begin(), buffer_.begin() + static_cast<std::ptrdiff_t>(overflow)
                );
            }
            buffer_.insert(buffer_.end(), incoming, incoming + count);
        }
    }
    return buffer_;
}

}  // namespace gn10::motion_prior