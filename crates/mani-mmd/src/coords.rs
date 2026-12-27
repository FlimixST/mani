use glam::{EulerRot, Quat, Vec3};
use mani_anim::safe_normalize_quat;

/// Scale factor from MMD units to meters (1 MMD unit = 0.08 m).
pub const MMD_TO_METERS: f32 = rmmd::MMD_TO_METERS;

/// Inverse scale factor from meters to MMD units.
pub const METERS_TO_MMD: f32 = 1.0 / rmmd::MMD_TO_METERS;

/// Converts a position from MMD left-handed units to right-handed meters.
#[inline]
#[must_use]
pub fn mmd_pos_to_rh(pos: [f32; 3]) -> Vec3 {
    Vec3::new(
        pos[0] * MMD_TO_METERS,
        pos[1] * MMD_TO_METERS,
        -pos[2] * MMD_TO_METERS,
    )
}

/// Converts a position from right-handed meters back to MMD left-handed units.
#[inline]
#[must_use]
pub fn rh_pos_to_mmd(pos: Vec3) -> [f32; 3] {
    [
        pos.x * METERS_TO_MMD,
        pos.y * METERS_TO_MMD,
        -pos.z * METERS_TO_MMD,
    ]
}

/// Converts a direction or normal from MMD left-handed space to right-handed space.
#[inline]
#[must_use]
pub fn mmd_dir_to_rh(dir: [f32; 3]) -> Vec3 {
    Vec3::new(dir[0], dir[1], -dir[2])
}

/// Converts a direction or normal from right-handed space back to MMD left-handed space.
#[inline]
#[must_use]
pub fn rh_dir_to_mmd(dir: Vec3) -> [f32; 3] {
    [dir.x, dir.y, -dir.z]
}

/// Converts unsigned extent dimensions from MMD units to meters.
#[inline]
#[must_use]
pub fn mmd_size_to_rh(size: [f32; 3]) -> Vec3 {
    Vec3::new(
        size[0] * MMD_TO_METERS,
        size[1] * MMD_TO_METERS,
        size[2] * MMD_TO_METERS,
    )
}

/// Converts unsigned extent dimensions from meters back to MMD units.
#[inline]
#[must_use]
pub fn rh_size_to_mmd(size: Vec3) -> [f32; 3] {
    [
        size.x * METERS_TO_MMD,
        size.y * METERS_TO_MMD,
        size.z * METERS_TO_MMD,
    ]
}

/// Converts a quaternion `[x, y, z, w]` from MMD left-handed space to right-handed space.
#[inline]
#[must_use]
pub fn mmd_quat_to_rh(quat: [f32; 4]) -> Quat {
    // Conjugating a rotation by Z-mirror negates X and Y imaginary parts while preserving Z and W.
    safe_normalize_quat(Quat::from_xyzw(-quat[0], -quat[1], quat[2], quat[3]))
}

/// Converts a right-handed quaternion back to MMD left-handed `[x, y, z, w]`.
#[inline]
#[must_use]
pub fn rh_quat_to_mmd(quat: Quat) -> [f32; 4] {
    let q = safe_normalize_quat(quat);
    [-q.x, -q.y, q.z, q.w]
}

/// Converts MMD YXZ Euler angles `[rx, ry, rz]` (radians, LH) to a right-handed quaternion.
#[inline]
#[must_use]
pub fn mmd_euler_to_rh(euler_rad: [f32; 3]) -> Quat {
    // Under Z-mirror, rotations around X and Y invert sign while Z preserves sign.
    safe_normalize_quat(Quat::from_euler(
        EulerRot::YXZ,
        -euler_rad[1],
        -euler_rad[0],
        euler_rad[2],
    ))
}

/// Converts a right-handed quaternion to MMD YXZ Euler angles `[rx, ry, rz]` (radians, LH).
#[inline]
#[must_use]
pub fn rh_euler_to_mmd(quat: Quat) -> [f32; 3] {
    let (ry_rh, rx_rh, rz_rh) = safe_normalize_quat(quat).to_euler(EulerRot::YXZ);
    [-rx_rh, -ry_rh, rz_rh]
}

/// Converts MMD joint ZYX Euler angles `[rx, ry, rz]` (radians, LH, matching Bullet `setEulerZYX`)
/// to a right-handed quaternion.
#[inline]
#[must_use]
pub fn mmd_joint_euler_to_rh(euler_rad: [f32; 3]) -> Quat {
    // Bullet builds Rz(rz) * Ry(ry) * Rx(rx); Z-mirror negates X and Y rotations while preserving Z.
    safe_normalize_quat(Quat::from_euler(
        EulerRot::ZYX,
        euler_rad[2],
        -euler_rad[1],
        -euler_rad[0],
    ))
}

/// Converts a right-handed quaternion to MMD joint ZYX Euler angles `[rx, ry, rz]` (radians, LH).
#[inline]
#[must_use]
pub fn rh_joint_euler_to_mmd(quat: Quat) -> [f32; 3] {
    let (rz_rh, ry_rh, rx_rh) = safe_normalize_quat(quat).to_euler(EulerRot::ZYX);
    [-rx_rh, -ry_rh, rz_rh]
}

/// Converts MMD linear joint limits `(min, max)` to right-handed meters, reversing Z bounds.
#[inline]
#[must_use]
pub fn mmd_linear_limits_to_rh(min: [f32; 3], max: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let rh_min = [
        min[0] * MMD_TO_METERS,
        min[1] * MMD_TO_METERS,
        -max[2] * MMD_TO_METERS,
    ];
    let rh_max = [
        max[0] * MMD_TO_METERS,
        max[1] * MMD_TO_METERS,
        -min[2] * MMD_TO_METERS,
    ];
    (rh_min, rh_max)
}

/// Converts MMD angular joint limits `(min, max)` in radians to right-handed space.
#[inline]
#[must_use]
pub fn mmd_angular_limits_to_rh(min_rad: [f32; 3], max_rad: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let rh_min = [-max_rad[0], -max_rad[1], min_rad[2]];
    let rh_max = [-min_rad[0], -min_rad[1], max_rad[2]];
    (rh_min, rh_max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_and_direction_round_trip() {
        let pos_mmd = [12.5, -4.0, 8.25];
        let pos_rh = mmd_pos_to_rh(pos_mmd);
        assert!((pos_rh.x - 1.0).abs() < 1e-5);
        assert!((pos_rh.y + 0.32).abs() < 1e-5);
        assert!((pos_rh.z + 0.66).abs() < 1e-5);

        let back = rh_pos_to_mmd(pos_rh);
        for i in 0..3 {
            assert!((back[i] - pos_mmd[i]).abs() < 1e-4);
        }

        let dir_mmd = [0.2, -0.5, 0.8];
        let dir_back = rh_dir_to_mmd(mmd_dir_to_rh(dir_mmd));
        for i in 0..3 {
            assert!((dir_back[i] - dir_mmd[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn quaternion_and_euler_round_trip_and_agree_on_axes() {
        let q_mmd = [0.1, -0.2, 0.3, 0.927_361_85];
        let q_rh = mmd_quat_to_rh(q_mmd);
        let q_back = rh_quat_to_mmd(q_rh);
        let dot = q_mmd[0] * q_back[0]
            + q_mmd[1] * q_back[1]
            + q_mmd[2] * q_back[2]
            + q_mmd[3] * q_back[3];
        assert!(dot.abs() > 0.9999);

        // Zero quaternion must never produce NaN.
        let safe = mmd_quat_to_rh([0.0, 0.0, 0.0, 0.0]);
        assert!(safe.is_finite());
        assert!((safe.w - 1.0).abs() < 1e-6);

        let euler_mmd = [0.35, -0.5, 0.2];
        let from_euler = mmd_euler_to_rh(euler_mmd);
        let euler_back = rh_euler_to_mmd(from_euler);
        for i in 0..3 {
            assert!((euler_back[i] - euler_mmd[i]).abs() < 1e-5);
        }

        // Single-axis Euler conversion must match direct quaternion conversion.
        let angle = 0.6f32;
        let (s, c) = (angle * 0.5).sin_cos();
        let qx_euler = mmd_euler_to_rh([angle, 0.0, 0.0]);
        let qx_quat = mmd_quat_to_rh([s, 0.0, 0.0, c]);
        assert!(qx_euler.dot(qx_quat).abs() > 0.9999);

        let qz_euler = mmd_euler_to_rh([0.0, 0.0, angle]);
        let qz_quat = mmd_quat_to_rh([0.0, 0.0, s, c]);
        assert!(qz_euler.dot(qz_quat).abs() > 0.9999);

        // Joint ZYX Euler round-trips and differs from YXZ on multi-axis rotations.
        let joint_q = mmd_joint_euler_to_rh(euler_mmd);
        let joint_back = rh_joint_euler_to_mmd(joint_q);
        for i in 0..3 {
            assert!((joint_back[i] - euler_mmd[i]).abs() < 1e-5);
        }
        assert!(joint_q.dot(from_euler).abs() < 0.999);
    }

    #[test]
    fn limits_conversion_inverts_negated_axes() {
        let (lin_min, lin_max) = mmd_linear_limits_to_rh([-1.0, -2.0, -3.0], [4.0, 5.0, 6.0]);
        assert!(lin_min[0] <= lin_max[0]);
        assert!(lin_min[1] <= lin_max[1]);
        assert!(lin_min[2] <= lin_max[2]);
        assert!((lin_min[2] - (-6.0 * MMD_TO_METERS)).abs() < 1e-6);
        assert!((lin_max[2] - (3.0 * MMD_TO_METERS)).abs() < 1e-6);

        let (ang_min, ang_max) = mmd_angular_limits_to_rh([-0.1, -0.2, -0.3], [0.4, 0.5, 0.6]);
        assert!((ang_min[0] - (-0.4)).abs() < 1e-6);
        assert!((ang_max[0] - 0.1).abs() < 1e-6);
        assert!((ang_min[2] - (-0.3)).abs() < 1e-6);
        assert!((ang_max[2] - 0.6).abs() < 1e-6);
    }
}
