use glam::{Mat4, Vec3};

use crate::error::RenderError;

/// Number of directional shadow cascades.
pub const CASCADE_COUNT: usize = 3;

/// Configuration for cascaded shadow maps (CSM).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CascadeConfig {
    /// Width and height in texels of each cascade layer.
    pub resolution: u32,
    /// Maximum view-space distance covered by the shadow cascades.
    pub shadow_distance: f32,
    /// Practical split blend in `[0.0, 1.0]` (0 = uniform, 1 = logarithmic).
    pub lambda: f32,
    /// Extra depth margin behind the cascade frustum to catch off-frustum casters.
    pub depth_padding: f32,
    /// Constant depth bias applied during shadow comparison.
    pub bias: f32,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            resolution: 2048,
            shadow_distance: 120.0,
            lambda: 0.75,
            depth_padding: 50.0,
            bias: 0.0015,
        }
    }
}

/// Computed shadow cascade matrices and split distances for one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CascadeResult {
    pub view_proj: [Mat4; CASCADE_COUNT],
    pub splits: [f32; CASCADE_COUNT],
}

/// Computes texel-snapped directional shadow cascades for perspective or orthographic cameras.
///
/// `sun_dir` points toward the light source (opposite the light travel direction).
pub fn compute_cascades(
    view: Mat4,
    proj: Mat4,
    camera_near: f32,
    camera_far: f32,
    sun_dir: Vec3,
    config: &CascadeConfig,
) -> Result<CascadeResult, RenderError> {
    if !camera_near.is_finite()
        || !camera_far.is_finite()
        || camera_near <= 0.0
        || camera_far <= camera_near
    {
        return Err(RenderError::InvalidCamera(
            "near/far planes must satisfy 0 < near < far",
        ));
    }
    if config.resolution == 0 {
        return Err(RenderError::InvalidCamera(
            "cascade resolution must be non-zero",
        ));
    }

    let view_proj = proj * view;
    if view_proj.determinant().abs() <= 1e-12 {
        return Err(RenderError::InvalidCamera(
            "view-projection matrix is singular",
        ));
    }
    let inv_view_proj = view_proj.inverse();

    let sun_norm = if sun_dir.length_squared() > 1e-8 {
        sun_dir.normalize()
    } else {
        Vec3::new(0.3, 1.0, 0.2).normalize()
    };

    let effective_far = camera_far.min(camera_near + config.shadow_distance.max(1.0));
    let splits = compute_practical_splits(camera_near, effective_far, config.lambda);
    let (near_corners, far_corners) = extract_frustum_planes(inv_view_proj);
    let full_depth = camera_far - camera_near;

    let mut cascade_vps = [Mat4::IDENTITY; CASCADE_COUNT];
    let mut prev_split = camera_near;

    for (index, &split_far) in splits.iter().enumerate() {
        let t0 = ((prev_split - camera_near) / full_depth).clamp(0.0, 1.0);
        let t1 = ((split_far - camera_near) / full_depth).clamp(0.0, 1.0);

        let sub_corners = interpolate_subfrustum(&near_corners, &far_corners, t0, t1);
        cascade_vps[index] = fit_texel_snapped_cascade(&sub_corners, sun_norm, config);
        prev_split = split_far;
    }

    Ok(CascadeResult {
        view_proj: cascade_vps,
        splits,
    })
}

fn compute_practical_splits(near: f32, far: f32, lambda: f32) -> [f32; CASCADE_COUNT] {
    let blend = lambda.clamp(0.0, 1.0);
    let ratio = far / near;
    let range = far - near;
    let mut splits = [far; CASCADE_COUNT];

    for (i, split) in splits.iter_mut().enumerate() {
        let p = (i + 1) as f32 / (CASCADE_COUNT as f32);
        let log_split = near * ratio.powf(p);
        let uniform_split = near + range * p;
        *split = uniform_split + (log_split - uniform_split) * blend;
    }
    splits
}

fn extract_frustum_planes(inv_view_proj: Mat4) -> ([Vec3; 4], [Vec3; 4]) {
    const NDC_XY: [[f32; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];

    let mut near = [Vec3::ZERO; 4];
    let mut far = [Vec3::ZERO; 4];

    for (i, &[x, y]) in NDC_XY.iter().enumerate() {
        near[i] = inv_view_proj.project_point3(Vec3::new(x, y, 0.0));
        far[i] = inv_view_proj.project_point3(Vec3::new(x, y, 1.0));
    }
    (near, far)
}

fn interpolate_subfrustum(
    near_corners: &[Vec3; 4],
    far_corners: &[Vec3; 4],
    t0: f32,
    t1: f32,
) -> [Vec3; 8] {
    let mut corners = [Vec3::ZERO; 8];
    for i in 0..4 {
        corners[i] = near_corners[i].lerp(far_corners[i], t0);
        corners[i + 4] = near_corners[i].lerp(far_corners[i], t1);
    }
    corners
}

fn fit_texel_snapped_cascade(corners: &[Vec3; 8], sun_dir: Vec3, config: &CascadeConfig) -> Mat4 {
    let mut center = Vec3::ZERO;
    for &c in corners {
        center += c;
    }
    center *= 1.0 / 8.0;

    let mut radius_sq = 0.0_f32;
    for &c in corners {
        radius_sq = radius_sq.max((c - center).length_squared());
    }
    // Round radius up slightly to keep ortho bounds invariant under camera rotation.
    let radius = (radius_sq.sqrt() * 16.0).ceil() / 16.0;
    let radius = radius.max(0.5);

    // Avoid degenerate look-at when the sun is nearly vertical.
    let up = if sun_dir.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    };

    // Build a stable basis anchored at the world origin so texel snapping is translation-invariant.
    let origin_light_view = Mat4::look_at_rh(sun_dir, Vec3::ZERO, up);
    let world_units_per_texel = (radius * 2.0) / (config.resolution as f32);

    let center_ls = origin_light_view.transform_point3(center);
    let snapped_x = (center_ls.x / world_units_per_texel).floor() * world_units_per_texel;
    let snapped_y = (center_ls.y / world_units_per_texel).floor() * world_units_per_texel;
    let snapped_ls = Vec3::new(snapped_x, snapped_y, center_ls.z);
    let snapped_center = origin_light_view.inverse().transform_point3(snapped_ls);

    let depth_span = radius + config.depth_padding.max(0.0);
    let light_eye = snapped_center + sun_dir * depth_span;
    let light_view = Mat4::look_at_rh(light_eye, snapped_center, up);
    let light_proj =
        Mat4::orthographic_rh(-radius, radius, -radius, radius, 0.0, depth_span + radius);

    light_proj * light_view
}

/// GPU depth-array shadow map resources for directional CSM.
#[derive(Debug)]
pub struct ShadowMapResources {
    _texture: wgpu::Texture,
    array_view: wgpu::TextureView,
    cascade_views: [wgpu::TextureView; CASCADE_COUNT],
    resolution: u32,
}

impl ShadowMapResources {
    /// Allocates a `Depth32Float` 2D array texture with `CASCADE_COUNT` layers.
    pub fn new(device: &wgpu::Device, resolution: u32) -> Self {
        let resolution = resolution.max(64);
        let cascade_layers = u32::try_from(CASCADE_COUNT).unwrap_or(3);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani_csm_shadow_map"),
            size: wgpu::Extent3d {
                width: resolution,
                height: resolution,
                depth_or_array_layers: cascade_layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let array_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("mani_csm_array_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        let cascade_views = std::array::from_fn(|layer| {
            let base_layer = u32::try_from(layer).unwrap_or(0);
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("mani_csm_layer_view"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: base_layer,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });

        Self {
            _texture: texture,
            array_view,
            cascade_views,
            resolution,
        }
    }

    #[inline]
    pub fn array_view(&self) -> &wgpu::TextureView {
        &self.array_view
    }

    #[inline]
    pub fn cascade_view(&self, index: usize) -> &wgpu::TextureView {
        &self.cascade_views[index]
    }

    #[inline]
    pub const fn resolution(&self) -> u32 {
        self.resolution
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_finite_mat4(m: Mat4) {
        for v in m.to_cols_array() {
            assert!(v.is_finite(), "matrix contains non-finite element: {v}");
        }
    }

    #[test]
    fn cascades_are_finite_and_ordered_for_perspective_ortho_and_vertical_sun() {
        let view = Mat4::look_at_rh(Vec3::new(0.0, 5.0, 12.0), Vec3::ZERO, Vec3::Y);
        let persp = Mat4::perspective_rh(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 200.0);
        let ortho = Mat4::orthographic_rh(-20.0, 20.0, -15.0, 15.0, 0.1, 200.0);
        let cfg = CascadeConfig::default();

        let cases = [
            ("perspective angled sun", persp, Vec3::new(0.4, 0.8, 0.3)),
            ("orthographic angled sun", ortho, Vec3::new(-0.5, 0.7, 0.5)),
            ("perspective vertical sun +Y", persp, Vec3::Y),
            ("perspective vertical sun -Y", persp, Vec3::NEG_Y),
            ("orthographic vertical sun +Y", ortho, Vec3::Y),
        ];

        for (label, proj, sun) in cases {
            let res = compute_cascades(view, proj, 0.1, 200.0, sun, &cfg)
                .unwrap_or_else(|e| panic!("{label} failed: {e}"));

            assert!(res.splits[0] > 0.1, "{label}: split 0 <= near");
            assert!(
                res.splits[1] > res.splits[0],
                "{label}: splits not strictly increasing"
            );
            assert!(
                res.splits[2] > res.splits[1],
                "{label}: splits not strictly increasing"
            );

            for (i, &vp) in res.view_proj.iter().enumerate() {
                assert_finite_mat4(vp);
                assert!(
                    vp.determinant().abs() > 1e-12,
                    "{label}: cascade {i} view_proj is singular"
                );
            }
        }
    }

    #[test]
    fn cascades_snap_to_texel_grid_on_small_camera_translation() {
        let proj = Mat4::perspective_rh(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let sun = Vec3::new(0.3, 0.9, 0.2).normalize();
        let cfg = CascadeConfig {
            resolution: 1024,
            shadow_distance: 80.0,
            ..Default::default()
        };

        let view_a = Mat4::look_at_rh(Vec3::new(0.0, 5.0, 10.0), Vec3::ZERO, Vec3::Y);
        let view_b = Mat4::look_at_rh(
            Vec3::new(0.0001, 5.0, 10.0),
            Vec3::new(0.0001, 0.0, 0.0),
            Vec3::Y,
        );

        let a = compute_cascades(view_a, proj, 0.1, 100.0, sun, &cfg).unwrap();
        let b = compute_cascades(view_b, proj, 0.1, 100.0, sun, &cfg).unwrap();

        // A world point projected by both cascades must differ by an integer number of texels
        // (0 or 1 texel step, never a fractional sub-texel drift).
        let sample = Vec3::new(1.0, 0.5, -2.0);
        for i in 0..CASCADE_COUNT {
            let p_a = a.view_proj[i].project_point3(sample);
            let p_b = b.view_proj[i].project_point3(sample);
            let dx_texels = (p_b.x - p_a.x) * 0.5 * (cfg.resolution as f32);
            let dy_texels = (p_b.y - p_a.y) * 0.5 * (cfg.resolution as f32);

            let frac_x = (dx_texels - dx_texels.round()).abs();
            let frac_y = (dy_texels - dy_texels.round()).abs();
            assert!(
                frac_x < 1e-2 && frac_y < 1e-2,
                "cascade {i} had sub-texel drift: dx={dx_texels}, dy={dy_texels}"
            );
        }
    }

    #[test]
    fn cascades_reject_invalid_camera_planes() {
        let view = Mat4::IDENTITY;
        let proj = Mat4::perspective_rh(1.0, 1.0, 0.1, 100.0);
        let cfg = CascadeConfig::default();

        assert!(compute_cascades(view, proj, 0.0, 100.0, Vec3::Y, &cfg).is_err());
        assert!(compute_cascades(view, proj, 10.0, 5.0, Vec3::Y, &cfg).is_err());
    }
}
