use glam::{Mat4, Vec3, Vec4};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub const ZERO: Self = Self {
        min: Vec3::ZERO,
        max: Vec3::ZERO,
    };

    pub fn from_points(points: &[Vec3]) -> Self {
        let Some(&first) = points.first() else {
            return Self::ZERO;
        };
        let mut min = first;
        let mut max = first;
        for &p in &points[1..] {
            min = min.min(p);
            max = max.max(p);
        }
        Self { min, max }
    }

    #[inline]
    pub fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    #[inline]
    pub fn half_extents(self) -> Vec3 {
        (self.max - self.min) * 0.5
    }

    #[inline]
    pub fn bounding_sphere(self) -> BoundingSphere {
        BoundingSphere {
            center: self.center(),
            radius: self.half_extents().length(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundingSphere {
    pub center: Vec3,
    pub radius: f32,
}

impl BoundingSphere {
    /// Transforms the sphere into world space using the maximum column scale of `world_matrix`.
    #[inline]
    pub fn transformed_by(self, world_matrix: Mat4) -> Self {
        let center = world_matrix.transform_point3(self.center);
        let sx = world_matrix.x_axis.truncate().length_squared();
        let sy = world_matrix.y_axis.truncate().length_squared();
        let sz = world_matrix.z_axis.truncate().length_squared();
        let max_scale = sx.max(sy).max(sz).sqrt();
        Self {
            center,
            radius: self.radius * max_scale,
        }
    }
}

/// Six inward-facing clip planes extracted from a WebGPU `[0, 1]` Z view-projection matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    pub fn from_view_proj(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);

        let raw = [
            r3 + r0, // left
            r3 - r0, // right
            r3 + r1, // bottom
            r3 - r1, // top
            r2,      // near (z >= 0 in WebGPU)
            r3 - r2, // far  (z <= w)
        ];

        let mut planes = [Vec4::ZERO; 6];
        for (dst, p) in planes.iter_mut().zip(raw) {
            let len = p.truncate().length();
            *dst = if len > 1e-8 { p / len } else { Vec4::ZERO };
        }
        Self { planes }
    }

    #[inline]
    pub fn intersects_sphere(&self, sphere: BoundingSphere) -> bool {
        for plane in &self.planes {
            let dist = plane.truncate().dot(sphere.center) + plane.w;
            if dist < -sphere.radius {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounding_sphere_uses_world_matrix_scale_from_parent() {
        let local = BoundingSphere {
            center: Vec3::ZERO,
            radius: 1.0,
        };
        let parent_scaled = Mat4::from_scale(Vec3::new(1.0, 5.0, 2.0));
        let world = local.transformed_by(parent_scaled);
        assert!((world.radius - 5.0).abs() < 1e-5);
    }

    #[test]
    fn frustum_accepts_visible_and_rejects_behind_camera() {
        let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let frustum = Frustum::from_view_proj(proj * view);

        assert!(frustum.intersects_sphere(BoundingSphere {
            center: Vec3::ZERO,
            radius: 0.5,
        }));
        assert!(!frustum.intersects_sphere(BoundingSphere {
            center: Vec3::new(0.0, 0.0, 10.0),
            radius: 0.5,
        }));
    }
}
