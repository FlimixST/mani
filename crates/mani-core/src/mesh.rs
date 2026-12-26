use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3, Vec4};

use crate::bounds::Aabb;

/// Format-agnostic static vertex (48 bytes). Skinning and format-specific data live in separate streams.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct StaticVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub tangent: [f32; 4],
}

const _: () = assert!(size_of::<StaticVertex>() == 48);

/// Optional per-vertex skinning stream attached only to skinned meshes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct SkinWeights {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

const _: () = assert!(size_of::<SkinWeights>() == 24);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubMesh {
    pub index_range: Range<u32>,
    pub material_slot: u32,
}

#[derive(Debug, Clone)]
pub struct MeshData {
    pub vertices: Vec<StaticVertex>,
    pub skin: Option<Vec<SkinWeights>>,
    pub indices: Vec<u32>,
    pub submeshes: Vec<SubMesh>,
    pub bounds: Aabb,
}

impl MeshData {
    pub fn compute_bounds(vertices: &[StaticVertex]) -> Aabb {
        let Some(first) = vertices.first() else {
            return Aabb::ZERO;
        };
        let mut min = Vec3::from_array(first.position);
        let mut max = min;
        for v in &vertices[1..] {
            let p = Vec3::from_array(v.position);
            min = min.min(p);
            max = max.max(p);
        }
        Aabb { min, max }
    }

    #[inline]
    pub fn is_skinned(&self) -> bool {
        self.skin.is_some()
    }
}

impl StaticVertex {
    #[inline]
    pub const fn new(position: Vec3, normal: Vec3, uv: Vec2, tangent: Vec4) -> Self {
        Self {
            position: position.to_array(),
            normal: normal.to_array(),
            uv: uv.to_array(),
            tangent: tangent.to_array(),
        }
    }
}
