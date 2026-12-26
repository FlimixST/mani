use glam::{Mat4, Quat, Vec3};

/// 3D TRS transform (right-handed, -Z forward, +Y up).
#[derive(Debug, Clone, Copy, PartialEq)]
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

    #[inline]
    pub const fn from_position(position: Vec3) -> Self {
        Self {
            position,
            ..Self::IDENTITY
        }
    }

    #[inline]
    pub const fn from_rotation(rotation: Quat) -> Self {
        Self {
            rotation,
            ..Self::IDENTITY
        }
    }

    #[inline]
    pub const fn from_scale(scale: Vec3) -> Self {
        Self {
            scale,
            ..Self::IDENTITY
        }
    }

    #[inline]
    pub fn to_mat4(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }

    /// Decomposes an affine matrix. Returns `None` for singular or zero-scale matrices.
    pub fn from_mat4_checked(matrix: Mat4) -> Option<Self> {
        let col_x = matrix.x_axis.truncate();
        let col_y = matrix.y_axis.truncate();
        let col_z = matrix.z_axis.truncate();
        let sx = col_x.length();
        let sy = col_y.length();
        let sz = col_z.length();
        if sx <= 1e-7 || sy <= 1e-7 || sz <= 1e-7 {
            return None;
        }
        let det = matrix.determinant();
        if !det.is_finite() || det.abs() <= 1e-12 {
            return None;
        }
        let (scale, rotation, position) = matrix.to_scale_rotation_translation();
        if !rotation.is_finite() {
            return None;
        }
        Some(Self {
            position,
            rotation: rotation.normalize(),
            scale,
        })
    }

    /// Orients `-Z` toward `target`. Falls back cleanly if `target == position` or collinear with `up`.
    pub fn looking_at(mut self, target: Vec3, up: Vec3) -> Self {
        let dir = target - self.position;
        if dir.length_squared() <= 1e-10 {
            return self;
        }
        let forward = dir.normalize();
        let fallback_up = if up.length_squared() > 1e-10 {
            up.normalize()
        } else {
            Vec3::Y
        };
        let safe_up = if forward.dot(fallback_up).abs() > 0.999 {
            if forward.y.abs() < 0.9 {
                Vec3::Y
            } else {
                Vec3::Z
            }
        } else {
            fallback_up
        };
        let view = Mat4::look_to_rh(Vec3::ZERO, forward, safe_up);
        self.rotation = Quat::from_mat4(&view.transpose()).normalize();
        self
    }

    #[inline]
    pub fn forward(self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    #[inline]
    pub fn right(self) -> Vec3 {
        self.rotation * Vec3::X
    }

    #[inline]
    pub fn up(self) -> Vec3 {
        self.rotation * Vec3::Y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_mat4_checked_rejects_singular_and_round_trips_valid() {
        assert_eq!(Transform::from_mat4_checked(Mat4::ZERO), None);

        let t = Transform {
            position: Vec3::new(3.0, -2.0, 5.0),
            rotation: Quat::from_rotation_y(0.75),
            scale: Vec3::new(2.0, 0.5, 1.5),
        };
        let back = Transform::from_mat4_checked(t.to_mat4()).unwrap();
        assert!((t.position - back.position).length() < 1e-5);
        assert!((t.scale - back.scale).length() < 1e-5);
        assert!(t.rotation.dot(back.rotation).abs() > 0.9999);
    }

    #[test]
    fn looking_at_handles_degenerate_and_vertical_targets() {
        let t = Transform::from_position(Vec3::ZERO).looking_at(Vec3::ZERO, Vec3::Y);
        assert!(t.rotation.is_finite());

        let up_look = Transform::from_position(Vec3::ZERO).looking_at(Vec3::Y * 10.0, Vec3::Y);
        assert!(up_look.rotation.is_finite());
        assert!((up_look.forward() - Vec3::Y).length() < 1e-4);
    }
}
