use bytemuck::{Pod, Zeroable};

use crate::core::asset::{Material, ShadingModel, Vertex};
use crate::scene::world::Light;

pub const SHADOW_MAP_SIZE: u32 = 1024;
pub const SHADOW_CASCADE_COUNT: u32 = 3;

pub const CLUSTER_X: u32 = 16;
pub const CLUSTER_Y: u32 = 9;
pub const CLUSTER_Z: u32 = 24;
pub const CLUSTER_COUNT: u32 = CLUSTER_X * CLUSTER_Y * CLUSTER_Z;
pub const MAX_LIGHTS_PER_CLUSTER: u32 = 64;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SkinParams {
    pub vertex_count: u32,
    pub has_morphs: u32,
    pub has_sdef: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuBaseVertex {
    pub pos_u: [f32; 4],
    pub norm_v: [f32; 4],
    pub tangent: [f32; 4],
    pub joints_edge: [u32; 4],
    pub weights: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SkinnedVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub edge_scale: f32,
    pub tangent: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuLight {
    pub pos_range: [f32; 4],
    pub color_intensity: [f32; 4],
    pub dir_kind: [f32; 4],
    pub cone_pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ClusterRange {
    pub offset: u32,
    pub count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ClusterCullUniforms {
    pub view: [f32; 16],
    pub inv_proj: [f32; 16],
    pub params: [f32; 4],
    pub grid: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct BlurUniforms {
    pub texel_size: [f32; 4],
    pub bloom_params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PostUniforms {
    pub params: [f32; 4],
    pub texel_size: [f32; 4],
    pub tint_sat: [f32; 4],
    pub grade_vig: [f32; 4],
    pub dof_params: [f32; 4],
    pub mme_params: [f32; 4],
    pub extra_params: [f32; 4],
    pub custom_params: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct FrameUniforms {
    pub view_proj: [f32; 16],
    pub inv_view_proj: [f32; 16],
    pub view: [f32; 16],
    pub light_view_proj: [[f32; 16]; SHADOW_CASCADE_COUNT as usize],
    pub cascade_splits: [f32; 4],
    pub camera_pos: [f32; 4],
    pub light_dir: [f32; 4],
    pub light_color: [f32; 4],
    pub ambient_color: [f32; 4],
    pub sky_zenith: [f32; 4],
    pub sky_horizon: [f32; 4],
    pub sky_ground: [f32; 4],
    pub flags: [f32; 4],
    pub inv_viewport: [f32; 4],
    pub cluster_params: [f32; 4],
    pub fog_color: [f32; 4],
    pub fog_params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ShadowCascadeUniforms {
    pub light_view_proj: [f32; 16],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct MaterialUniforms {
    pub base_color: [f32; 4],
    pub specular_power: [f32; 4],
    pub ambient_color: [f32; 4],
    pub edge_color: [f32; 4],
    pub params: [f32; 4],
    pub tex_mul_factor: [f32; 4],
    pub tex_add_factor: [f32; 4],
    pub sphere_mul_factor: [f32; 4],
    pub sphere_add_factor: [f32; 4],
    pub toon_mul_factor: [f32; 4],
    pub toon_add_factor: [f32; 4],
    pub custom_params: [[f32; 4]; 4],
}

const _: () = {
    assert!(std::mem::size_of::<SkinParams>() == 16);
    assert!(std::mem::size_of::<GpuBaseVertex>() == 80);
    assert!(std::mem::size_of::<SkinnedVertex>() == 52);
    assert!(std::mem::size_of::<GpuLight>() == 64);
    assert!(std::mem::size_of::<ClusterRange>() == 8);
    assert!(std::mem::size_of::<ClusterCullUniforms>() == 160);
    assert!(std::mem::size_of::<BlurUniforms>() == 32);
    assert!(std::mem::size_of::<PostUniforms>() == 176);
    assert!(std::mem::size_of::<FrameUniforms>() == 592);
    assert!(std::mem::size_of::<ShadowCascadeUniforms>() == 64);
    assert!(std::mem::size_of::<MaterialUniforms>() == 240);
};

pub fn pack_base_vertex(v: Vertex) -> GpuBaseVertex {
    let j01 = u32::from(v.joints[0]) | (u32::from(v.joints[1]) << 16);
    let j23 = u32::from(v.joints[2]) | (u32::from(v.joints[3]) << 16);
    GpuBaseVertex {
        pos_u: [v.position[0], v.position[1], v.position[2], v.uv[0]],
        norm_v: [v.normal[0], v.normal[1], v.normal[2], v.uv[1]],
        tangent: v.tangent,
        joints_edge: [j01, j23, v.edge_scale.to_bits(), 0],
        weights: v.weights,
    }
}

pub fn pack_material_uniforms(mat: &Material) -> MaterialUniforms {
    let is_pbr_like = matches!(mat.shading, ShadingModel::Pbr | ShadingModel::Unlit);
    MaterialUniforms {
        base_color: mat.base_color,
        specular_power: if is_pbr_like {
            [
                mat.metallic,
                mat.roughness,
                if mat.normal_texture.is_some() { 1.0 } else { 0.0 },
                0.0,
            ]
        } else {
            [
                mat.specular_color[0],
                mat.specular_color[1],
                mat.specular_color[2],
                mat.specular_power,
            ]
        },
        ambient_color: if is_pbr_like {
            [
                mat.emissive_color[0],
                mat.emissive_color[1],
                mat.emissive_color[2],
                mat.alpha_cutoff,
            ]
        } else {
            [
                mat.ambient_color[0],
                mat.ambient_color[1],
                mat.ambient_color[2],
                mat.alpha_cutoff,
            ]
        },
        edge_color: mat.edge_color,
        params: [
            f32::from(mat.sphere_mode as u8),
            if mat.receive_shadow { 1.0 } else { 0.0 },
            mat.edge_size,
            f32::from(mat.shading as u8),
        ],
        tex_mul_factor: mat.tex_mul_factor,
        tex_add_factor: mat.tex_add_factor,
        sphere_mul_factor: mat.sphere_mul_factor,
        sphere_add_factor: mat.sphere_add_factor,
        toon_mul_factor: mat.toon_mul_factor,
        toon_add_factor: mat.toon_add_factor,
        custom_params: mat.custom_params,
    }
}

pub fn pack_light(lt: &Light) -> GpuLight {
    GpuLight {
        pos_range: [
            lt.position[0],
            lt.position[1],
            lt.position[2],
            lt.range.max(0.01),
        ],
        color_intensity: [lt.color[0], lt.color[1], lt.color[2], lt.intensity],
        dir_kind: [
            lt.direction[0],
            lt.direction[1],
            lt.direction[2],
            (lt.kind as u32) as f32,
        ],
        cone_pad: [lt.inner_cone_rad.cos(), lt.outer_cone_rad.cos(), 0.0, 0.0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::asset::SphereMode;
    use crate::scene::world::LightKind;

    #[test]
    fn pack_base_vertex_packs_joints_and_edge_scale() {
        let v = Vertex {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 1.0, 0.0],
            uv: [0.25, 0.75],
            tangent: [1.0, 0.0, 0.0, 1.0],
            joints: [7, 15, 255, 1024],
            weights: [0.5, 0.25, 0.15, 0.10],
            edge_scale: 1.5,
        };
        let gpu_v = pack_base_vertex(v);
        assert_eq!(gpu_v.joints_edge[0], 7 | (15 << 16));
        assert_eq!(gpu_v.joints_edge[1], 255 | (1024 << 16));
        assert!((f32::from_bits(gpu_v.joints_edge[2]) - 1.5).abs() < 1e-6);
        assert_eq!(gpu_v.pos_u[3], 0.25);
        assert_eq!(gpu_v.norm_v[3], 0.75);
    }

    #[test]
    fn pack_material_uniforms_distinguishes_pbr_and_mmd() {
        let pbr_mat = Material {
            shading: ShadingModel::Pbr,
            metallic: 0.8,
            roughness: 0.3,
            normal_texture: Some(2),
            emissive_color: [0.4, 0.5, 0.6],
            alpha_cutoff: 0.25,
            receive_shadow: false,
            ..Default::default()
        };
        let pbr_u = pack_material_uniforms(&pbr_mat);
        assert_eq!(pbr_u.specular_power[0], 0.8);
        assert_eq!(pbr_u.specular_power[1], 0.3);
        assert_eq!(pbr_u.specular_power[2], 1.0);
        assert_eq!(pbr_u.ambient_color[3], 0.25);
        assert_eq!(pbr_u.params[1], 0.0);

        let mmd_mat = Material {
            shading: ShadingModel::MmdToon,
            specular_color: [0.2, 0.3, 0.4],
            specular_power: 12.0,
            ambient_color: [0.5, 0.5, 0.5],
            sphere_mode: SphereMode::Add,
            receive_shadow: true,
            edge_size: 0.004,
            ..Default::default()
        };
        let mmd_u = pack_material_uniforms(&mmd_mat);
        assert_eq!(mmd_u.specular_power[3], 12.0);
        assert_eq!(mmd_u.params[0], 2.0);
        assert_eq!(mmd_u.params[1], 1.0);
        assert_eq!(mmd_u.params[3], 1.0);
    }

    #[test]
    fn pack_light_clamps_range_and_encodes_spot_cosines() {
        let lt = Light {
            kind: LightKind::Spot,
            position: [1.0, 2.0, 3.0],
            range: 0.0,
            color: [1.0, 0.5, 0.25],
            intensity: 3.0,
            inner_cone_rad: 0.0,
            outer_cone_rad: std::f32::consts::FRAC_PI_3,
            ..Default::default()
        };
        let p = pack_light(&lt);
        assert!((p.pos_range[3] - 0.01).abs() < 1e-6);
        assert_eq!(p.dir_kind[3], 1.0);
        assert!((p.cone_pad[0] - 1.0).abs() < 1e-5);
        assert!((p.cone_pad[1] - 0.5).abs() < 1e-5);
    }
}
