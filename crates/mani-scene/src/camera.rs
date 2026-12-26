use std::f32::consts::PI;

use glam::{Mat4, Vec2, Vec3, Vec4};
use mani_core::Frustum;

const EPSILON_SQ: f32 = 1e-10;
const MIN_NEAR: f32 = 1e-4;
const MIN_EXTENT: f32 = 1e-4;

/// World-space ray cast from a camera through a viewport point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
}

impl Ray {
    #[inline]
    pub fn point_at(self, distance: f32) -> Vec3 {
        self.origin + self.direction * distance
    }
}

/// 3D projection parameters using WebGPU `[0, 1]` clip-space depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Projection3D {
    Perspective {
        fov_y_radians: f32,
        near: f32,
        far: f32,
    },
    Orthographic {
        half_height: f32,
        near: f32,
        far: f32,
    },
}

/// Right-handed 3D camera targeting WebGPU `[0, 1]` Z depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera3D {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub aspect: f32,
    pub projection: Projection3D,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 2.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            aspect: 16.0 / 9.0,
            projection: Projection3D::Perspective {
                fov_y_radians: 60.0_f32.to_radians(),
                near: 0.1,
                far: 1000.0,
            },
        }
    }
}

impl Camera3D {
    pub const fn perspective(
        position: Vec3,
        target: Vec3,
        fov_y_radians: f32,
        aspect: f32,
        near: f32,
        far: f32,
    ) -> Self {
        Self {
            position,
            target,
            up: Vec3::Y,
            aspect,
            projection: Projection3D::Perspective {
                fov_y_radians,
                near,
                far,
            },
        }
    }

    pub const fn orthographic(
        position: Vec3,
        target: Vec3,
        half_height: f32,
        aspect: f32,
        near: f32,
        far: f32,
    ) -> Self {
        Self {
            position,
            target,
            up: Vec3::Y,
            aspect,
            projection: Projection3D::Orthographic {
                half_height,
                near,
                far,
            },
        }
    }

    /// Computes a finite right-handed view matrix even when `position == target` or `up` is parallel.
    pub fn view_matrix(&self) -> Mat4 {
        let dir = self.target - self.position;
        let forward = if dir.length_squared() > EPSILON_SQ {
            dir.normalize()
        } else {
            Vec3::NEG_Z
        };

        let raw_up = if self.up.length_squared() > EPSILON_SQ {
            self.up.normalize()
        } else {
            Vec3::Y
        };

        let safe_up = if forward.dot(raw_up).abs() > 0.999 {
            if forward.y.abs() < 0.9 {
                Vec3::Y
            } else {
                Vec3::Z
            }
        } else {
            raw_up
        };

        Mat4::look_to_rh(self.position, forward, safe_up)
    }

    /// Computes the WebGPU `[0, 1]` Z projection matrix.
    pub fn proj_matrix(&self) -> Mat4 {
        let aspect = self.aspect.max(MIN_EXTENT);
        match self.projection {
            Projection3D::Perspective {
                fov_y_radians,
                near,
                far,
            } => {
                let fov = fov_y_radians.clamp(MIN_EXTENT, PI - MIN_EXTENT);
                let z_near = near.max(MIN_NEAR);
                let z_far = far.max(z_near + MIN_NEAR);
                Mat4::perspective_rh(fov, aspect, z_near, z_far)
            }
            Projection3D::Orthographic {
                half_height,
                near,
                far,
            } => {
                let hh = half_height.max(MIN_EXTENT);
                let hw = hh * aspect;
                let z_far = if (far - near).abs() < MIN_NEAR {
                    near + MIN_NEAR
                } else {
                    far
                };
                Mat4::orthographic_rh(-hw, hw, -hh, hh, near, z_far)
            }
        }
    }

    #[inline]
    pub fn view_proj(&self) -> Mat4 {
        self.proj_matrix() * self.view_matrix()
    }

    #[inline]
    pub fn frustum(&self) -> Frustum {
        Frustum::from_view_proj(self.view_proj())
    }

    /// Casts a world-space ray from a top-left pixel coordinate through the viewport.
    pub fn screen_ray(&self, screen_pos: Vec2, viewport_size: Vec2) -> Option<Ray> {
        if viewport_size.x <= 0.0 || viewport_size.y <= 0.0 {
            return None;
        }

        let vp = self.view_proj();
        let det = vp.determinant();
        if !det.is_finite() || det.abs() <= 1e-12 {
            return None;
        }
        let inv_vp = vp.inverse();

        let ndc_x = (screen_pos.x / viewport_size.x) * 2.0 - 1.0;
        let ndc_y = 1.0 - (screen_pos.y / viewport_size.y) * 2.0;

        let near_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        if near_clip.w.abs() <= 1e-8 || far_clip.w.abs() <= 1e-8 {
            return None;
        }

        let near_world = near_clip.truncate() / near_clip.w;
        let far_world = far_clip.truncate() / far_clip.w;
        let delta = far_world - near_world;
        if delta.length_squared() <= 1e-12 {
            return None;
        }

        Some(Ray {
            origin: near_world,
            direction: delta.normalize(),
        })
    }
}

/// 2D orthographic camera with position, zoom, and counter-clockwise rotation (radians).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera2D {
    pub position: Vec2,
    pub zoom: f32,
    pub rotation: f32,
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            position: Vec2::ZERO,
            zoom: 1.0,
            rotation: 0.0,
        }
    }
}

impl Camera2D {
    pub const fn new(position: Vec2, zoom: f32, rotation: f32) -> Self {
        Self {
            position,
            zoom,
            rotation,
        }
    }

    #[inline]
    fn safe_zoom(&self) -> f32 {
        self.zoom.max(MIN_EXTENT)
    }

    /// Computes the orthographic view-projection matrix for a viewport in pixels.
    pub fn view_proj(&self, viewport_size: Vec2) -> Mat4 {
        let width = viewport_size.x.max(1.0);
        let height = viewport_size.y.max(1.0);
        let zoom = self.safe_zoom();
        let half_w = (width * 0.5) / zoom;
        let half_h = (height * 0.5) / zoom;

        let proj = Mat4::orthographic_rh(-half_w, half_w, -half_h, half_h, -1.0, 1.0);
        let view = Mat4::from_rotation_z(-self.rotation)
            * Mat4::from_translation(Vec3::new(-self.position.x, -self.position.y, 0.0));
        proj * view
    }

    /// Maps a top-left pixel coordinate to 2D world space.
    pub fn screen_to_world(&self, screen_pos: Vec2, viewport_size: Vec2) -> Vec2 {
        let width = viewport_size.x.max(1.0);
        let height = viewport_size.y.max(1.0);
        let zoom = self.safe_zoom();

        let local_x = (screen_pos.x - width * 0.5) / zoom;
        let local_y = (height * 0.5 - screen_pos.y) / zoom;

        let (sin, cos) = self.rotation.sin_cos();
        let rotated = Vec2::new(local_x * cos - local_y * sin, local_x * sin + local_y * cos);
        self.position + rotated
    }

    /// Maps a 2D world coordinate to a top-left pixel coordinate.
    pub fn world_to_screen(&self, world_pos: Vec2, viewport_size: Vec2) -> Vec2 {
        let width = viewport_size.x.max(1.0);
        let height = viewport_size.y.max(1.0);
        let zoom = self.safe_zoom();

        let delta = world_pos - self.position;
        let (sin, cos) = (-self.rotation).sin_cos();
        let local_x = delta.x * cos - delta.y * sin;
        let local_y = delta.x * sin + delta.y * cos;

        Vec2::new(width * 0.5 + local_x * zoom, height * 0.5 - local_y * zoom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera3d_handles_degenerate_position_and_parallel_up() {
        let degenerate = Camera3D {
            position: Vec3::new(1.0, 2.0, 3.0),
            target: Vec3::new(1.0, 2.0, 3.0),
            up: Vec3::ZERO,
            ..Camera3D::default()
        };
        assert!(degenerate.view_matrix().is_finite());

        let vertical = Camera3D {
            position: Vec3::ZERO,
            target: Vec3::new(0.0, 10.0, 0.0),
            up: Vec3::Y,
            ..Camera3D::default()
        };
        assert!(vertical.view_matrix().is_finite());
    }

    #[test]
    fn camera3d_center_ray_aims_at_target_and_round_trips_projection() {
        let cam = Camera3D::perspective(
            Vec3::new(2.0, 3.0, 8.0),
            Vec3::new(0.0, 1.0, 0.0),
            60.0_f32.to_radians(),
            16.0 / 9.0,
            0.1,
            200.0,
        );
        let viewport = Vec2::new(1280.0, 720.0);
        let ray = cam.screen_ray(viewport * 0.5, viewport).unwrap();

        let expected_dir = (cam.target - cam.position).normalize();
        assert!((ray.direction - expected_dir).length() < 1e-4);

        let distance = (cam.target - ray.origin).length();
        let hit = ray.point_at(distance);
        assert!((hit - cam.target).length() < 1e-3);

        // WebGPU depth range check: target must project inside [0, 1].
        let clip = cam.view_proj() * cam.target.extend(1.0);
        let ndc_z = clip.z / clip.w;
        assert!((0.0..=1.0).contains(&ndc_z));
    }

    #[test]
    fn camera2d_screen_world_round_trip_matches_view_proj() {
        let cam = Camera2D::new(Vec2::new(12.5, -4.0), 2.5, 0.65);
        let viewport = Vec2::new(800.0, 600.0);
        let world_point = Vec2::new(42.0, 19.5);

        let screen = cam.world_to_screen(world_point, viewport);
        let back = cam.screen_to_world(screen, viewport);
        assert!((back - world_point).length() < 1e-4);

        let ndc = cam
            .view_proj(viewport)
            .project_point3(world_point.extend(0.0));
        let screen_from_vp = Vec2::new(
            (ndc.x + 1.0) * 0.5 * viewport.x,
            (1.0 - ndc.y) * 0.5 * viewport.y,
        );
        assert!((screen - screen_from_vp).length() < 1e-4);
    }
}
