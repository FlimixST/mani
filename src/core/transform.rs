use glam::{EulerRot, Mat4, Quat, Vec3};

/// 3D TRS transform with a unit quaternion rotation.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Transform {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    pub const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    pub const fn from_position(x: f32, y: f32, z: f32) -> Self {
        Self {
            position: Vec3::new(x, y, z),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    pub fn from_euler(pitch_rad: f32, yaw_rad: f32, roll_rad: f32) -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::from_euler(EulerRot::YXZ, yaw_rad, pitch_rad, roll_rad),
            scale: Vec3::ONE,
        }
    }

    pub fn from_axis_angle(axis: Vec3, angle_rad: f32) -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::from_axis_angle(axis.normalize_or(Vec3::Y), angle_rad),
            scale: Vec3::ONE,
        }
    }

    pub fn set_euler(&mut self, pitch_rad: f32, yaw_rad: f32, roll_rad: f32) {
        self.rotation = Quat::from_euler(EulerRot::YXZ, yaw_rad, pitch_rad, roll_rad);
    }

    pub fn matrix(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            self.scale,
            self.rotation.normalize(),
            self.position,
        )
    }

    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            position: self.position.lerp(other.position, t),
            rotation: self.rotation.slerp(other.rotation, t),
            scale: self.scale.lerp(other.scale, t),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn transform_matrix_applies_scale_rotation_then_translation() {
        let mut tf = Transform::from_axis_angle(Vec3::Y, FRAC_PI_2);
        tf.position = Vec3::new(3.0, 4.0, 5.0);
        tf.scale = Vec3::splat(2.0);

        let p = tf.matrix().transform_point3(Vec3::X);
        assert!((p.x - 3.0).abs() < 1e-4);
        assert!((p.y - 4.0).abs() < 1e-4);
        assert!((p.z - 3.0).abs() < 1e-4);
    }
}
