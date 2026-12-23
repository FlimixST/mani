use glam::{Mat4, Vec3, Vec4};

/// Six normalized frustum planes (nx, ny, nz, d) for WebGPU [0, 1] clip Z.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Frustum {
    pub planes: [Vec4; 6],
}

impl Frustum {
    pub fn from_view_proj(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);

        Self {
            planes: [
                normalize_plane(r3 + r0),
                normalize_plane(r3 - r0),
                normalize_plane(r3 + r1),
                normalize_plane(r3 - r1),
                normalize_plane(r2),
                normalize_plane(r3 - r2),
            ],
        }
    }

    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        for p in &self.planes {
            let dist = p.x * center.x + p.y * center.y + p.z * center.z + p.w;
            if dist < -radius {
                return false;
            }
        }
        true
    }

    pub fn intersects_aabb(&self, min_v: Vec3, max_v: Vec3) -> bool {
        for p in &self.planes {
            let px = if p.x >= 0.0 { max_v.x } else { min_v.x };
            let py = if p.y >= 0.0 { max_v.y } else { min_v.y };
            let pz = if p.z >= 0.0 { max_v.z } else { min_v.z };
            if p.x * px + p.y * py + p.z * pz + p.w < 0.0 {
                return false;
            }
        }
        true
    }
}

fn normalize_plane(p: Vec4) -> Vec4 {
    let len = p.truncate().length();
    if len < 1e-7 {
        Vec4::ZERO
    } else {
        p / len
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::camera::Camera;

    #[test]
    fn frustum_accepts_in_view_and_rejects_behind_camera() {
        let cam = Camera {
            position: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::ZERO,
            ..Default::default()
        };
        let f = Frustum::from_view_proj(cam.view_proj_matrix(16.0 / 9.0));

        assert!(f.intersects_sphere(Vec3::ZERO, 0.5));
        assert!(!f.intersects_sphere(Vec3::new(0.0, 0.0, 10.0), 0.5));

        assert!(f.intersects_aabb(Vec3::splat(-1.0), Vec3::splat(1.0)));
        assert!(!f.intersects_aabb(Vec3::new(50.0, 50.0, -1.0), Vec3::new(52.0, 52.0, 1.0)));
    }
}
