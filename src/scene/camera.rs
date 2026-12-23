use glam::{Mat4, Vec2, Vec3, Vec4};

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Projection {
    Perspective {
        fov_y_rad: f32,
        near: f32,
        far: f32,
    },
    Orthographic {
        half_height: f32,
        near: f32,
        far: f32,
    },
}

impl Default for Projection {
    fn default() -> Self {
        Self::Perspective {
            fov_y_rad: 45.0_f32.to_radians(),
            near: 0.05,
            far: 500.0,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Camera {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub projection: Projection,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 1.4, 3.2),
            target: Vec3::new(0.0, 1.0, 0.0),
            up: Vec3::Y,
            projection: Projection::default(),
        }
    }
}

impl Camera {
    pub fn set_orbit(&mut self, target: Vec3, distance: f32, yaw_rad: f32, pitch_rad: f32) {
        let clamped_pitch = pitch_rad.clamp(-1.5, 1.5);
        let clamped_dist = distance.max(0.05);
        let cos_p = clamped_pitch.cos();
        self.target = target;
        self.position = Vec3::new(
            target.x + clamped_dist * cos_p * yaw_rad.sin(),
            target.y + clamped_dist * clamped_pitch.sin(),
            target.z + clamped_dist * cos_p * yaw_rad.cos(),
        );
        self.up = Vec3::Y;
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.position, self.target, self.up)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        let safe_aspect = if aspect > 1e-4 { aspect } else { 1.0 };
        match self.projection {
            Projection::Perspective {
                fov_y_rad,
                near,
                far,
            } => Mat4::perspective_rh(fov_y_rad, safe_aspect, near, far),
            Projection::Orthographic {
                half_height,
                near,
                far,
            } => {
                let half_w = half_height * safe_aspect;
                Mat4::orthographic_rh(-half_w, half_w, -half_height, half_height, near, far)
            }
        }
    }

    pub fn view_proj_matrix(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    pub fn screen_ray(
        &self,
        x_px: f32,
        y_px: f32,
        viewport_w: f32,
        viewport_h: f32,
    ) -> Option<Ray> {
        if viewport_w <= 0.0 || viewport_h <= 0.0 {
            return None;
        }
        let aspect = viewport_w / viewport_h;
        let inv_vp = self.view_proj_matrix(aspect).inverse();

        let ndc_x = (2.0 * x_px / viewport_w) - 1.0;
        let ndc_y = 1.0 - (2.0 * y_px / viewport_h);

        let near_h = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_h = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        if near_h.w.abs() < 1e-7 || far_h.w.abs() < 1e-7 {
            return None;
        }

        let near_p = near_h.truncate() / near_h.w;
        let far_p = far_h.truncate() / far_h.w;
        let delta = far_p - near_p;
        let len = delta.length();
        if len < 1e-7 {
            return None;
        }

        Some(Ray {
            origin: near_p,
            direction: delta / len,
        })
    }
}

/// 2D camera for sprites, tilemaps, and 2D games in pixel or world units.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Camera2D {
    pub position: Vec2,
    pub zoom: f32,
    pub rotation_rad: f32,
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            position: Vec2::ZERO,
            zoom: 1.0,
            rotation_rad: 0.0,
        }
    }
}

impl Camera2D {
    pub fn screen_to_world(
        &self,
        screen_x: f32,
        screen_y: f32,
        viewport_w: f32,
        viewport_h: f32,
    ) -> Vec2 {
        let safe_zoom = self.zoom.max(1e-4);
        let cx = (screen_x - viewport_w * 0.5) / safe_zoom;
        let cy = (screen_y - viewport_h * 0.5) / safe_zoom;
        let (s, c) = self.rotation_rad.sin_cos();
        Vec2::new(
            self.position.x + cx * c - cy * s,
            self.position.y + cx * s + cy * c,
        )
    }

    pub fn world_to_screen(
        &self,
        world_x: f32,
        world_y: f32,
        viewport_w: f32,
        viewport_h: f32,
    ) -> Vec2 {
        let dx = world_x - self.position.x;
        let dy = world_y - self.position.y;
        let (s, c) = (-self.rotation_rad).sin_cos();
        let rx = dx * c - dy * s;
        let ry = dx * s + dy * c;
        Vec2::new(
            viewport_w * 0.5 + rx * self.zoom,
            viewport_h * 0.5 + ry * self.zoom,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_screen_ray_points_along_forward_axis_at_viewport_center() {
        let cam = Camera {
            position: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::ZERO,
            ..Default::default()
        };
        let ray = cam.screen_ray(400.0, 300.0, 800.0, 600.0).unwrap();
        assert!(ray.direction.x.abs() < 1e-4);
        assert!(ray.direction.y.abs() < 1e-4);
        assert!((ray.direction.z - (-1.0)).abs() < 1e-4);
    }

    #[test]
    fn camera2d_screen_and_world_transforms_round_trip() {
        let cam = Camera2D {
            position: Vec2::new(100.0, -50.0),
            zoom: 2.0,
            rotation_rad: 0.5,
        };
        let w = cam.screen_to_world(250.0, 180.0, 800.0, 600.0);
        let s = cam.world_to_screen(w.x, w.y, 800.0, 600.0);
        assert!((s.x - 250.0).abs() < 1e-3);
        assert!((s.y - 180.0).abs() < 1e-3);
    }
}
