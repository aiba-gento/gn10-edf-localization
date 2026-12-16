#pragma once

#include <cstdint>
#include <cstddef>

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
    float wx{0.0f};  // Angular velocity [rad/s] in robot base frame
    float wy{0.0f};
    float wz{0.0f};
};

/**
 * @brief ON/OFF configuration for motion prior & deskew.
 */
struct PriorConfig {
    bool use_const_vel{true};              // Extrapolate linear/yaw velocity from pose history
    bool use_imu_rotation{false};          // Integrate IMU angular velocity for rotation & deskew
    bool imu_yaw_only{false};              // If true, integrate IMU wz only (ideal for 3DoF / vibrating legged robots)
    float velocity_window_s{0.20f};        // Sliding pose history window for velocity estimation [s]
    float min_velocity_dt_s{0.10f};        // Minimum history span required before extrapolating [s]
    float max_linear_velocity_mps{15.0f};  // Physical speed clamp [m/s]
    float jump_reset_distance_m{0.20f};    // Reset velocity history after large pose jump (e.g. fallback)
    size_t imu_buffer_size{2048};          // Max retained IMU samples
};

} // namespace gn10::motion_prior