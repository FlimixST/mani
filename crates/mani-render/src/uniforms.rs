use bytemuck::{Pod, Zeroable};

use crate::shadows::CASCADE_COUNT;

/// Per-view frame uniforms uploaded into `FrameUniformRing`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FrameUniforms {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    /// `xyz` = camera world position, `w` = elapsed time in seconds.
    pub camera_pos: [f32; 4],
    /// `x` = near, `y` = far, `z` = viewport width, `w` = viewport height.
    pub camera_params: [f32; 4],
    /// `rgb` = linear ambient color, `w` = IBL intensity scale.
    pub ambient_color: [f32; 4],
    /// `xyz` = unit direction toward sun, `w` = sun intensity.
    pub sun_dir_intensity: [f32; 4],
    /// `rgb` = linear sun color, `w` = shadow bias.
    pub sun_color: [f32; 4],
    /// `xyz` = cascade split view-space distances, `w` = cascade count.
    pub cascade_splits: [f32; 4],
    pub cascade_view_proj: [[[f32; 4]; 4]; CASCADE_COUNT],
    /// `xyz` = cluster grid dimensions, `w` = active dynamic light count.
    pub cluster_counts: [u32; 4],
    /// `xyz` = world-space texel size per cascade, `w` = 1.0 / shadow_map_resolution.
    pub cascade_texel_world: [f32; 4],
    /// `x` = cluster_z_scale, `y` = cluster_z_bias, `z` = CLUSTER_X / width, `w` = CLUSTER_Y / height.
    pub cluster_params: [f32; 4],
}

const _: () = assert!(size_of::<FrameUniforms>() == 592);

/// GPU representation of a dynamic point or spot light.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuLight {
    /// `xyz` = world position, `w` = light kind (`0.0` = point, `1.0` = spot).
    pub position_type: [f32; 4],
    /// `rgb` = linear color, `w` = luminous intensity.
    pub color_intensity: [f32; 4],
    /// `xyz` = unit spot direction, `w` = attenuation range.
    pub direction_range: [f32; 4],
    /// `x` = cos(inner cone), `y` = cos(outer cone), `zw` = reserved.
    pub spot_angles: [f32; 4],
}

const _: () = assert!(size_of::<GpuLight>() == 64);

/// Per-instance world and normal transform uploaded into the instance buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuInstance {
    pub model: [[f32; 4]; 4],
    pub normal_col0: [f32; 4],
    pub normal_col1: [f32; 4],
    pub normal_col2: [f32; 4],
}

const _: () = assert!(size_of::<GpuInstance>() == 112);

impl GpuInstance {
    /// Builds a GPU instance transform from a world matrix.
    pub fn from_world_matrix(world: glam::Mat4) -> Self {
        let upper = glam::Mat3::from_mat4(world);
        let det = upper.determinant();
        let normal_mat = if det.abs() > 1e-8 {
            upper.inverse().transpose()
        } else {
            glam::Mat3::IDENTITY
        };
        Self {
            model: world.to_cols_array_2d(),
            normal_col0: [
                normal_mat.x_axis.x,
                normal_mat.x_axis.y,
                normal_mat.x_axis.z,
                0.0,
            ],
            normal_col1: [
                normal_mat.y_axis.x,
                normal_mat.y_axis.y,
                normal_mat.y_axis.z,
                0.0,
            ],
            normal_col2: [
                normal_mat.z_axis.x,
                normal_mat.z_axis.y,
                normal_mat.z_axis.z,
                0.0,
            ],
        }
    }

    /// Builds a shadow-only instance transform without computing the inverse normal matrix.
    pub fn from_world_matrix_shadow_only(world: glam::Mat4) -> Self {
        Self {
            model: world.to_cols_array_2d(),
            normal_col0: [0.0; 4],
            normal_col1: [0.0; 4],
            normal_col2: [0.0; 4],
        }
    }
}

/// GPU uniform block for built-in metallic-roughness PBR materials.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PbrUniforms {
    pub base_color: [f32; 4],
    /// `rgb` = linear emissive color, `w` = alpha cutoff threshold.
    pub emissive_alpha: [f32; 4],
    /// `x` = metallic, `y` = roughness, `z` = normal scale, `w` = occlusion strength.
    pub mr_params: [f32; 4],
    /// `x` = texture presence bitmask (1=albedo, 2=normal, 4=mr, 8=emissive), `yzw` = reserved.
    pub texture_flags: [u32; 4],
}

const _: () = assert!(size_of::<PbrUniforms>() == 64);

/// Per-cascade light view-projection matrix for the shadow pass.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ShadowCascadeUniforms {
    pub light_view_proj: [[f32; 4]; 4],
}

const _: () = assert!(size_of::<ShadowCascadeUniforms>() == 64);

/// Uniforms for the clustered light culling compute pass.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ClusterCullUniforms {
    pub inv_proj: [[f32; 4]; 4],
    pub view: [[f32; 4]; 4],
    /// `x` = width, `y` = height, `z` = near, `w` = far.
    pub screen_near_far: [f32; 4],
    /// `xyz` = cluster counts, `w` = active light count.
    pub counts: [u32; 4],
}

const _: () = assert!(size_of::<ClusterCullUniforms>() == 160);

/// Uniforms for the AgX tonemapping post-process pass.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TonemapUniforms {
    pub exposure: f32,
    pub vignette_strength: f32,
    pub vignette_radius: f32,
    pub _pad: f32,
}

const _: () = assert!(size_of::<TonemapUniforms>() == 16);
