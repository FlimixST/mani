use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub tangent: [f32; 4],
    pub joints: [u16; 4],
    pub weights: [f32; 4],
    pub edge_scale: f32,
}

impl Default for Vertex {
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0; 2],
            tangent: [0.0; 4],
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
            edge_scale: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MorphDelta {
    pub morph_index: u32,
    pub dx: f32,
    pub dy: f32,
    pub dz: f32,
    pub du: f32,
    pub dv: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SdefVertex {
    pub c_flag: [f32; 4],
    pub cr0_pad: [f32; 4],
    pub cr1_pad: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<Vertex>() == 76);
    assert!(std::mem::size_of::<MorphDelta>() == 24);
    assert!(std::mem::size_of::<SdefVertex>() == 48);
};

#[derive(Clone, Debug, Default)]
pub struct MorphData {
    pub morph_count: u32,
    /// Per-vertex [start, count] slice into `deltas`.
    pub vertex_ranges: Vec<[u32; 2]>,
    pub deltas: Vec<MorphDelta>,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum AlphaMode {
    #[default]
    Opaque = 0,
    Mask = 1,
    Blend = 2,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ShadingModel {
    #[default]
    Pbr = 0,
    MmdToon = 1,
    Unlit = 2,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum SphereMode {
    #[default]
    None = 0,
    Multiply = 1,
    Add = 2,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TextureColorSpace {
    #[default]
    Srgb = 0,
    Linear = 1,
}

#[derive(Clone, Debug)]
pub enum TextureData {
    FilePath(String),
    EncodedBytes(Vec<u8>),
    Rgba8 {
        width_px: u32,
        height_px: u32,
        pixels: Vec<u8>,
    },
}

#[derive(Clone, Debug)]
pub struct TextureSource {
    pub data: TextureData,
    pub color_space: TextureColorSpace,
}

#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub shading: ShadingModel,
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,

    pub base_color: [f32; 4],
    pub specular_color: [f32; 3],
    pub ambient_color: [f32; 3],
    pub emissive_color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub specular_power: f32,

    pub albedo_texture: Option<u32>,
    pub normal_texture: Option<u32>,
    pub metallic_roughness_texture: Option<u32>,
    pub occlusion_texture: Option<u32>,
    pub emissive_texture: Option<u32>,
    pub toon_texture: Option<u32>,
    pub shared_toon_index: Option<u8>,
    pub sphere_texture: Option<u32>,
    pub sphere_mode: SphereMode,

    pub cast_shadow: bool,
    pub receive_shadow: bool,

    pub tex_mul_factor: [f32; 4],
    pub tex_add_factor: [f32; 4],
    pub sphere_mul_factor: [f32; 4],
    pub sphere_add_factor: [f32; 4],
    pub toon_mul_factor: [f32; 4],
    pub toon_add_factor: [f32; 4],

    pub draw_edge: bool,
    pub edge_color: [f32; 4],
    pub edge_size: f32,
    pub custom_params: [[f32; 4]; 4],
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: String::new(),
            shading: ShadingModel::Pbr,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            base_color: [1.0, 1.0, 1.0, 1.0],
            specular_color: [0.0, 0.0, 0.0],
            ambient_color: [0.6, 0.6, 0.6],
            emissive_color: [0.0, 0.0, 0.0],
            metallic: 0.0,
            roughness: 1.0,
            specular_power: 5.0,
            albedo_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            occlusion_texture: None,
            emissive_texture: None,
            toon_texture: None,
            shared_toon_index: None,
            sphere_texture: None,
            sphere_mode: SphereMode::None,
            cast_shadow: true,
            receive_shadow: true,
            tex_mul_factor: [1.0, 1.0, 1.0, 1.0],
            tex_add_factor: [0.0, 0.0, 0.0, 0.0],
            sphere_mul_factor: [1.0, 1.0, 1.0, 1.0],
            sphere_add_factor: [0.0, 0.0, 0.0, 0.0],
            toon_mul_factor: [1.0, 1.0, 1.0, 1.0],
            toon_add_factor: [0.0, 0.0, 0.0, 0.0],
            draw_edge: false,
            edge_color: [0.0, 0.0, 0.0, 1.0],
            edge_size: 0.0,
            custom_params: [[0.0; 4]; 4],
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Submesh {
    pub first_index: u32,
    pub index_count: u32,
    pub material_index: u32,
}

#[derive(Clone, Debug)]
pub struct Bone {
    pub name: String,
    pub parent_index: i32,
    pub rest_position: [f32; 3],
}

#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Bounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Bounds {
    pub fn center(self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    pub fn extents(self) -> [f32; 3] {
        [
            0.5 * (self.max[0] - self.min[0]),
            0.5 * (self.max[1] - self.min[1]),
            0.5 * (self.max[2] - self.min[2]),
        ]
    }

    pub fn radius(self) -> f32 {
        let e = self.extents();
        (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt()
    }
}

#[derive(Clone, Debug, Default)]
pub struct AssetData {
    pub name: String,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub materials: Vec<Material>,
    pub submeshes: Vec<Submesh>,
    pub textures: Vec<TextureSource>,
    pub bones: Vec<Bone>,
    pub morphs: Option<MorphData>,
    pub sdef_vertices: Vec<SdefVertex>,
    pub bounds: Bounds,
}

impl AssetData {
    pub fn compute_bounds(vertices: &[Vertex]) -> Bounds {
        let Some(first) = vertices.first() else {
            return Bounds::default();
        };
        let mut min_v = first.position;
        let mut max_v = first.position;
        for v in &vertices[1..] {
            for i in 0..3 {
                if v.position[i] < min_v[i] {
                    min_v[i] = v.position[i];
                }
                if v.position[i] > max_v[i] {
                    max_v[i] = v.position[i];
                }
            }
        }
        Bounds {
            min: min_v,
            max: max_v,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_computes_center_extents_and_radius() {
        let verts = [
            Vertex {
                position: [-1.0, 0.0, -2.0],
                ..Default::default()
            },
            Vertex {
                position: [3.0, 4.0, 2.0],
                ..Default::default()
            },
        ];
        let b = AssetData::compute_bounds(&verts);
        assert_eq!(b.center(), [1.0, 2.0, 0.0]);
        assert_eq!(b.extents(), [2.0, 2.0, 2.0]);
        assert!((b.radius() - 12.0_f32.sqrt()).abs() < 1e-5);
    }
}
