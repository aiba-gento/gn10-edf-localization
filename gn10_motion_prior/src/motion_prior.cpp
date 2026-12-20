#include "gn10_motion_prior/motion_prior.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace gn10::motion_prior {

namespace {

constexpr int kDeskewLutBins   = 128;  // 128 * 36 B = 4.6 KB
constexpr float kMinPredictDtS = 1e-5f;
constexpr float kMaxPredictDtS = 2.0f;
constexpr float kMaxImuGapS    = 0.25f;

using Mat3 = std::array<float, 9>;

float normalizeAngle(float angle)
{
    if (!std::isfinite(angle)) return 0.0f;
    constexpr float kTwoPi = 6.28318530717958647692f;
    return std::remainder(angle, kTwoPi);
}

Mat3 rpyToMat(float r, float p, float y)
{
    const float cr = std::cos(r), sr = std::sin(r);
    const float cp = std::cos(p), sp = std::sin(p);
    const float cy = std::cos(y), sy = std::sin(y);
    return {
        cy * cp,
        cy * sp * sr - sy * cr,
        cy * sp * cr + sy * sr,
        sy * cp,
        sy * sp * sr + cy * cr,
        sy * sp * cr - cy * sr,
        -sp,
        cp * sr,
        cp * cr
    };
}

Mat3 matMul(const Mat3& A, const Mat3& B)
{
    Mat3 C{};
    for (int row = 0; row < 3; row++) {
        for (int column = 0; column < 3; column++) {
            C[row * 3 + column] = A[row * 3 + 0] * B[0 * 3 + column] +
                                  A[row * 3 + 1] * B[1 * 3 + column] +
                                  A[row * 3 + 2] * B[2 * 3 + column];
        }
    }
    return C;
}

Mat3 matTranspose(const Mat3& A)
{
    return {A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]};
}

/**
 * @brief Calculate a rotation matrix from a rotation vector (Rodrigues' formula)
 *
 * @param vx Rotation vector x [rad]
 * @param vy Rotation vector y [rad]
 * @param vz Rotation vector z [rad]
 * @return Mat3 3x3 rotation matrix (row-major)
 */
Mat3 expSO3(float vx, float vy, float vz)
{
    const float angle = std::sqrt(vx * vx + vy * vy + vz * vz);
    if (angle < 1e-7f) {
        return {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    }

    const float kx = vx / angle;
    const float ky = vy / angle;
    const float kz = vz / angle;
    const float s  = std::sin(angle);
    const float c  = 1.0f - std::cos(angle);

    return {
        1.0f - c * (ky * ky + kz * kz),
        -s * kz + c * kx * ky,
        s * ky + c * kx * kz,
        s * kz + c * kx * ky,
        1.0f - c * (kx * kx + kz * kz),
        -s * kx + c * ky * kz,
        -s * ky + c * kx * kz,
        s * kx + c * ky * kz,
        1.0f - c * (kx * kx + ky * ky)
    };
}

/**
 * @brief Integrate IMU gyro measurements on SO(3) over [t0_ns, t1_ns]
 *
 * @param imu_buffer IMU buffer
 * @param t0_ns Start timestamp [ns]
 * @param t1_ns End timestamp [ns]
 * @return Mat3 Relative rotation matrix from t0_ns to t1_ns
 */
Mat3 integrateGyroSO3(
    const std::deque<ImuSample>& imu_buffer, std::int64_t t0_ns, std::int64_t t1_ns
)
{
    Mat3 R = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    if (imu_buffer.empty() || t0_ns == t1_ns) return R;

    const bool forward            = (t1_ns > t0_ns);
    const std::int64_t t_start_ns = forward ? t0_ns : t1_ns;
    const std::int64_t t_end_ns   = forward ? t1_ns : t0_ns;

    auto iterator = std::lower_bound(
        imu_buffer.begin(), imu_buffer.end(), t_start_ns, [](const ImuSample& s, std::int64_t t) {
            return s.stamp_ns < t;
        }
    );
    if (iterator != imu_buffer.begin()) --iterator;

    std::int64_t current_time = t_start_ns;
    while (iterator != imu_buffer.end() && current_time < t_end_ns) {
        auto next_iterator = iterator + 1;
        // End time of the interval to which the IMU sample is applied
        std::int64_t seg_end = (next_iterator != imu_buffer.end())
                                   ? std::min(next_iterator->stamp_ns, t_end_ns)
                                   : t_end_ns;

        if (seg_end > current_time) {
            const float dt = static_cast<float>(seg_end - current_time) * 1e-9f;
            if (dt > 0.0f && dt < kMaxImuGapS) {
                float wx = iterator->wx;
                float wy = iterator->wy;
                float wz = iterator->wz;

                if (next_iterator != imu_buffer.end()) {
                    wx = 0.5f * (iterator->wx + next_iterator->wx);
                    wy = 0.5f * (iterator->wy + next_iterator->wy);
                    wz = 0.5f * (iterator->wz + next_iterator->wz);
                }

                R = matMul(R, expSO3(wx * dt, wy * dt, wz * dt));
            }
            current_time = seg_end;
        }

        if (next_iterator == imu_buffer.end()) {
            break;
        }
        iterator = next_iterator;
    }

    return forward ? R : matTranspose(R);
}

}  // namespace

MotionPrior::MotionPrior(const PriorConfig& config) : config_(config) {}

void MotionPrior::pushImu(const ImuSample& sample)
{
    std::lock_guard<std::mutex> lock(mutex_);
    imu_buffer_.push_back(sample);
    while (imu_buffer_.size() > config_.imu_buffer_size) {
        imu_buffer_.pop_front();
    }
}

void MotionPrior::update(std::int64_t stamp_ns, const Pose6D& matched_pose)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (has_pose_) {
        // The difference between the new position and the previous position.
        const float jump = std::hypot(matched_pose.x - last_pose_.x, matched_pose.y - last_pose_.y);
        // If the position jumps, reset the velocity prediction and position history.
        if (jump > config_.jump_reset_distance_m) {
            pose_history_.clear();
            vx_world_ = vy_world_ = vz_world_ = vyaw_ = 0.0f;
            vx_local_ = vy_local_ = vz_local_ = 0.0f;
        }
    }
    last_pose_     = matched_pose;
    last_stamp_ns_ = stamp_ns;
    has_pose_      = true;

    pose_history_.push_back({stamp_ns, matched_pose});
    const std::int64_t window_ns = static_cast<std::int64_t>(config_.velocity_window_s * 1e9f);
    while (pose_history_.size() > 2 && (stamp_ns - pose_history_.front().stamp_ns) > window_ns) {
        pose_history_.pop_front();
    }

    // Ensures a sufficient history exists
    if (pose_history_.size() < 2) {
        return;
    }

    // Ensure that the duration is appropriate for speed estimation
    const float history_dt_s =
        static_cast<float>(pose_history_.back().stamp_ns - pose_history_.front().stamp_ns) * 1e-9f;
    if (history_dt_s < config_.min_velocity_dt_s || history_dt_s > 1.0f) {
        return;
    }

    // Estimate the speed of each axis
    float vx = (pose_history_.back().pose.x - pose_history_.front().pose.x) / history_dt_s;
    float vy = (pose_history_.back().pose.y - pose_history_.front().pose.y) / history_dt_s;
    float vz = (pose_history_.back().pose.z - pose_history_.front().pose.z) / history_dt_s;
    // World corrdinate
    vx_world_ = vx;
    vy_world_ = vy;
    vz_world_ = vz;
    vyaw_     = normalizeAngle(pose_history_.back().pose.yaw - pose_history_.front().pose.yaw) /
                history_dt_s;
    // Local corrdinate
    const Mat3 Rt = matTranspose(rpyToMat(matched_pose.roll, matched_pose.pitch, matched_pose.yaw));
    vx_local_     = Rt[0] * vx_world_ + Rt[1] * vy_world_ + Rt[2] * vz_world_;
    vy_local_     = Rt[3] * vx_world_ + Rt[4] * vy_world_ + Rt[5] * vz_world_;
    vz_local_     = Rt[6] * vx_world_ + Rt[7] * vy_world_ + Rt[8] * vz_world_;
}

Pose6D MotionPrior::predict(std::int64_t target_stamp_ns, bool planar_3dof) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (!has_pose_) return Pose6D{};
    // Predict target time's pose from last firm pose
    Pose6D predicted_pose = last_pose_;
    if (!config_.use_constant_velocity && !config_.use_imu_rotation) return predicted_pose;
    // Calculate delta time [sec] and check appropriate range
    const float dt = static_cast<float>(target_stamp_ns - last_stamp_ns_) * 1e-9f;
    if (dt <= kMinPredictDtS || dt > kMaxPredictDtS) {
        return predicted_pose;
    }

    // Constant-speed interpolation for planar velocity
    if (config_.use_constant_velocity) {
        predicted_pose.x += vx_world_ * dt;
        predicted_pose.y += vy_world_ * dt;
        // Constant-speed interpolation for the z-axis is not used in 3DoF.
        if (!planar_3dof) {
            predicted_pose.z += vz_world_ * dt;
        }
    }

    // Insufficient IMU data accumulated or IMU is disabled
    if (!config_.use_imu_rotation || imu_buffer_.empty()) {
        if (config_.use_constant_velocity) {
            // Constant-speed interpolation for the yaw angle
            predicted_pose.yaw = normalizeAngle(last_pose_.yaw + vyaw_ * dt);
        }
        return predicted_pose;
    }

    // Predict rotation
    const Mat3 dR = integrateGyroSO3(imu_buffer_, last_stamp_ns_, target_stamp_ns);
    if (!planar_3dof) {
        // SO(3)
        const Mat3 R_current   = rpyToMat(last_pose_.roll, last_pose_.pitch, last_pose_.yaw);
        const Mat3 R_predicted = matMul(R_current, dR);
        predicted_pose.pitch   = std::asin(std::clamp(-R_predicted[6], -1.0f, 1.0f));
        predicted_pose.roll    = std::atan2(R_predicted[7], R_predicted[8]);
        predicted_pose.yaw     = std::atan2(R_predicted[3], R_predicted[0]);
    } else {
        // Yaw angle only prediction
        const float dyaw   = std::atan2(dR[3], dR[0]);
        predicted_pose.yaw = normalizeAngle(last_pose_.yaw + dyaw);
    }
    return predicted_pose;
}

void MotionPrior::deskewToPoints(
    const TimedPoint* points, std::size_t count, std::int64_t ref_stamp_ns, Point3f* out_points
) const
{
    // Guard invalid input
    if (!points || !out_points || count == 0) return;

    std::vector<Mat3> look_up_table;
    // Search timestamp that start and end of the input points
    std::int64_t t_min = points[0].stamp_ns;
    std::int64_t t_max = points[0].stamp_ns;
    for (std::size_t i = 0; i < count; i++) {
        const std::int64_t t = points[i].stamp_ns;
        if (t < t_min) t_min = t;
        if (t > t_max) t_max = t;
    }
    const float scan_duration_s = static_cast<float>(t_max - t_min) * 1e-9f;

    if ((!config_.use_constant_velocity && !config_.use_imu_rotation) || scan_duration_s < 1e-6f) {
        // Return raw points
        for (std::size_t i = 0; i < count; i++) {
            out_points[i] = {points[i].x, points[i].y, points[i].z};
        }
        return;
    }

    float vx = 0.0f, vy = 0.0f, vz = 0.0f;
    bool do_rot = false;
    {  // mutex lock
        std::lock_guard<std::mutex> lock(mutex_);
        if (config_.use_constant_velocity) {
            vx = vx_local_;
            vy = vy_local_;
            vz = vz_local_;
        }

        if (config_.use_imu_rotation && !imu_buffer_.empty()) {
            do_rot = true;
            look_up_table.resize(static_cast<std::size_t>(kDeskewLutBins));
            const double step_ns =
                static_cast<double>(t_max - t_min) / static_cast<double>(kDeskewLutBins - 1);
            Mat3 R_current   = integrateGyroSO3(imu_buffer_, ref_stamp_ns, t_min);
            look_up_table[0] = R_current;  // Rotate matrix for position at start of scan

            // Make a lookup table
            for (int bin = 1; bin < kDeskewLutBins; bin++) {
                // Integration range [tb0, tb1]
                const std::int64_t tb0 =
                    t_min + static_cast<std::int64_t>(std::llround((bin - 1) * step_ns));
                const std::int64_t tb1 =
                    t_min + static_cast<std::int64_t>(std::llround(bin * step_ns));
                // Calculate the R_current by multiplying the last position by a delta R
                R_current = matMul(R_current, integrateGyroSO3(imu_buffer_, tb0, tb1));
                look_up_table[static_cast<std::size_t>(bin)] = R_current;
            }
        }
    }  // mutex unlocked

    // Linear deskew only
    if (!do_rot) {
        for (std::size_t i = 0; i < count; i++) {
            const float dt_ref = static_cast<float>(points[i].stamp_ns - ref_stamp_ns) * 1e-9f;
            out_points[i].x    = points[i].x + vx * dt_ref;
            out_points[i].y    = points[i].y + vy * dt_ref;
            out_points[i].z    = points[i].z + vz * dt_ref;
        }
        return;
    }

    const float bins_per_sec = static_cast<float>(kDeskewLutBins - 1) / scan_duration_s;
    // Deskew(Linear + Angular) all points by lookup table
    for (std::size_t i = 0; i < count; i++) {
        const TimedPoint& p = points[i];
        // Calculate nearest bin by timestamp each points
        const float dt_min = static_cast<float>(p.stamp_ns - t_min) * 1e-9f;
        const int bin      = std::clamp(
            static_cast<int>(dt_min * bins_per_sec + 0.5f) /* Rounding off */, 0, kDeskewLutBins - 1
        );
        const Mat3& R      = look_up_table[static_cast<std::size_t>(bin)];
        const float dt_ref = static_cast<float>(p.stamp_ns - ref_stamp_ns) * 1e-9f;
        out_points[i].x    = R[0] * p.x + R[1] * p.y + R[2] * p.z + vx * dt_ref;
        out_points[i].y    = R[3] * p.x + R[4] * p.y + R[5] * p.z + vy * dt_ref;
        out_points[i].z    = R[6] * p.x + R[7] * p.y + R[8] * p.z + vz * dt_ref;
    }
}

void MotionPrior::reset()
{
    std::lock_guard<std::mutex> lock(mutex_);
    imu_buffer_.clear();
    pose_history_.clear();
    last_pose_     = Pose6D{};
    last_stamp_ns_ = 0;
    has_pose_      = false;
    vx_world_ = vy_world_ = vz_world_ = vyaw_ = 0.0f;
    vx_local_ = vy_local_ = vz_local_ = 0.0f;
}

void MotionPrior::resetPose(std::int64_t stamp_ns, const Pose6D& pose)
{
    std::lock_guard<std::mutex> lock(mutex_);
    pose_history_.clear();
    last_pose_     = pose;
    last_stamp_ns_ = stamp_ns;
    has_pose_      = true;
    vx_world_ = vy_world_ = vz_world_ = vyaw_ = 0.0f;
    vx_local_ = vy_local_ = vz_local_ = 0.0f;
    pose_history_.push_back({stamp_ns, pose});
}

}  // namespace gn10::motion_prior