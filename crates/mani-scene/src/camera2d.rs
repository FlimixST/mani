use glam::{Mat4, Vec2, Vec3};

const MIN_ZOOM: f32 = 1e-4;

/// 2D orthographic camera with position, zoom, and counter-clockwise rotation in radians.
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
    #[must_use]
    pub const fn new(position: Vec2, zoom: f32, rotation: f32) -> Self {
        Self {
            position,
            zoom,
            rotation,
        }
    }

    #[inline]
    fn safe_zoom(&self) -> f32 {
        self.zoom.max(MIN_ZOOM)
    }

    /// Computes the orthographic view-projection matrix for a viewport in pixels.
    #[must_use]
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
    #[must_use]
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
    #[must_use]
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

    #[test]
    fn camera2d_clamps_non_positive_zoom_and_viewport() {
        let cam = Camera2D::new(Vec2::ZERO, 0.0, 0.0);
        let vp = cam.view_proj(Vec2::ZERO);
        assert!(vp.is_finite());
    }
}
