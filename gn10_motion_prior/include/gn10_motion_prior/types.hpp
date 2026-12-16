#pragma once

#include <cstddef>
#include <cstdint>

namespace gn10::motion_prior {

struct Point3f {
    float x{0.0f};
    float y{0.0f};
    float z{0.0f};
};

struct TimedPoint {
    float x{0.0f};
    float y{0.0f};
    float z{0.0f};
    int64_t stamp_ns{0};
};

struct Pose6D {
    float x{0.0f};
    float y{0.0f};
    float z{0.0f};
    float roll{0.0f};
    float pitch{0.0f};
    float yaw{0.0f};
};

struct ImuSample {
    int64_t stamp_ns{0};
    // Angular velocity [rad/s] in robot base frame
    float wx{0.0f};
    float wy{0.0f};
    float wz{0.0f};
};

/**
 * @brief ON/OFF configuration for motion prior & deskew.
 */
struct PriorConfig {
    // Extrapolate linear/yaw velocity from pose history
    bool use_constant_velocity{true};
    // Integrate IMU angular velocity for rotation & deskew
    bool use_imu_rotation{false};
    // If true, integrate IMU wz only (ideal for 3DoF / vibrating legged robots)
    bool imu_yaw_only{false};
    // Sliding pose history window for velocity estimation [s]
    float velocity_window_s{0.20f};
    // Minimum history span required before extrapolating [s]
    float min_velocity_dt_s{0.10f};
    // Physical speed clamp [m/s]
    float max_linear_velocity_mps{15.0f};
    // Reset velocity history after large pose jump (e.g. fallback)
    float jump_reset_distance_m{0.20f};
    // Max retained IMU samples
    size_t imu_buffer_size{2048};
};

}  // namespace gn10::motion_prior