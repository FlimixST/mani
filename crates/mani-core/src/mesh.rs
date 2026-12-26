use std::f32::consts::{PI, TAU};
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
    /// Builds a single-submesh static [`MeshData`] and computes its bounding box.
    pub fn from_static(vertices: Vec<StaticVertex>, indices: Vec<u32>) -> Self {
        let Ok(index_count) = u32::try_from(indices.len()) else {
            panic!("mesh index count exceeds u32::MAX");
        };
        let bounds = Self::compute_bounds(&vertices);
        Self {
            vertices,
            skin: None,
            indices,
            submeshes: vec![SubMesh {
                index_range: 0..index_count,
                material_slot: 0,
            }],
            bounds,
        }
    }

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

    /// Creates a centered axis-aligned box with full extents `size`.
    pub fn cuboid(size: Vec3) -> Self {
        assert!(size.x.is_finite() && size.x > 0.0);
        assert!(size.y.is_finite() && size.y > 0.0);
        assert!(size.z.is_finite() && size.z > 0.0);

        let hx = size.x * 0.5;
        let hy = size.y * 0.5;
        let hz = size.z * 0.5;

        // Six faces: (normal, tangent_xyz, 4 CCW corners).
        let faces: [(Vec3, Vec3, [Vec3; 4]); 6] = [
            (
                Vec3::Z,
                Vec3::X,
                [
                    Vec3::new(-hx, -hy, hz),
                    Vec3::new(hx, -hy, hz),
                    Vec3::new(hx, hy, hz),
                    Vec3::new(-hx, hy, hz),
                ],
            ),
            (
                Vec3::NEG_Z,
                Vec3::NEG_X,
                [
                    Vec3::new(hx, -hy, -hz),
                    Vec3::new(-hx, -hy, -hz),
                    Vec3::new(-hx, hy, -hz),
                    Vec3::new(hx, hy, -hz),
                ],
            ),
            (
                Vec3::X,
                Vec3::NEG_Z,
                [
                    Vec3::new(hx, -hy, hz),
                    Vec3::new(hx, -hy, -hz),
                    Vec3::new(hx, hy, -hz),
                    Vec3::new(hx, hy, hz),
                ],
            ),
            (
                Vec3::NEG_X,
                Vec3::Z,
                [
                    Vec3::new(-hx, -hy, -hz),
                    Vec3::new(-hx, -hy, hz),
                    Vec3::new(-hx, hy, hz),
                    Vec3::new(-hx, hy, -hz),
                ],
            ),
            (
                Vec3::Y,
                Vec3::X,
                [
                    Vec3::new(-hx, hy, hz),
                    Vec3::new(hx, hy, hz),
                    Vec3::new(hx, hy, -hz),
                    Vec3::new(-hx, hy, -hz),
                ],
            ),
            (
                Vec3::NEG_Y,
                Vec3::X,
                [
                    Vec3::new(-hx, -hy, -hz),
                    Vec3::new(hx, -hy, -hz),
                    Vec3::new(hx, -hy, hz),
                    Vec3::new(-hx, -hy, hz),
                ],
            ),
        ];

        let uvs = [
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 0.0),
        ];

        let mut vertices = Vec::with_capacity(24);
        let mut indices = Vec::with_capacity(36);
        for (face_idx, (normal, tangent, corners)) in (0u32..).zip(faces.iter()) {
            let base = face_idx * 4;
            let tan4 = tangent.extend(1.0);
            for (pos, uv) in corners.iter().zip(uvs.iter()) {
                vertices.push(StaticVertex::new(*pos, *normal, *uv, tan4));
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        Self::from_static(vertices, indices)
    }

    /// Creates a centered UV sphere. `segments` is clamped to at least 3 and `rings` to at least 2.
    pub fn sphere(radius: f32, segments: u32, rings: u32) -> Self {
        assert!(radius.is_finite() && radius > 0.0);
        let segs = segments.max(3);
        let stacks = rings.max(2);
        let stride = segs + 1;

        let vert_count = (stacks + 1) as usize * stride as usize;
        let idx_count = stacks as usize * segs as usize * 6;
        let mut vertices = Vec::with_capacity(vert_count);
        let mut indices = Vec::with_capacity(idx_count);

        for r in 0..=stacks {
            let v = r as f32 / stacks as f32;
            let phi = v * PI;
            let sin_phi = phi.sin();
            let cos_phi = phi.cos();

            for s in 0..=segs {
                let u = s as f32 / segs as f32;
                let theta = u * TAU;
                let sin_theta = theta.sin();
                let cos_theta = theta.cos();

                let normal = Vec3::new(sin_phi * cos_theta, cos_phi, sin_phi * sin_theta);
                let tangent = Vec4::new(-sin_theta, 0.0, cos_theta, 1.0);
                vertices.push(StaticVertex::new(
                    normal * radius,
                    normal,
                    Vec2::new(u, v),
                    tangent,
                ));
            }
        }

        for r in 0..stacks {
            for s in 0..segs {
                let a = r * stride + s;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                indices.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }

        Self::from_static(vertices, indices)
    }

    /// Creates a centered Y-up cylinder with top and bottom caps. `segments` is clamped to at least 3.
    pub fn cylinder(radius: f32, height: f32, segments: u32) -> Self {
        assert!(radius.is_finite() && radius > 0.0);
        assert!(height.is_finite() && height > 0.0);
        let segs = segments.max(3);
        let half_h = height * 0.5;

        let mut vertices = Vec::with_capacity((segs as usize + 1) * 4 + 2);
        let mut indices = Vec::with_capacity(segs as usize * 12);

        push_cylinder_side(&mut vertices, &mut indices, radius, half_h, segs);
        push_cylinder_cap(&mut vertices, &mut indices, radius, half_h, segs, true);
        push_cylinder_cap(&mut vertices, &mut indices, radius, -half_h, segs, false);

        Self::from_static(vertices, indices)
    }

    /// Creates a centered XZ plane at `y = 0` facing `+Y`.
    pub fn plane(width: f32, depth: f32) -> Self {
        assert!(width.is_finite() && width > 0.0);
        assert!(depth.is_finite() && depth > 0.0);

        let hw = width * 0.5;
        let hd = depth * 0.5;
        let normal = Vec3::Y;
        let tangent = Vec4::new(1.0, 0.0, 0.0, 1.0);

        let vertices = vec![
            StaticVertex::new(
                Vec3::new(-hw, 0.0, hd),
                normal,
                Vec2::new(0.0, 1.0),
                tangent,
            ),
            StaticVertex::new(Vec3::new(hw, 0.0, hd), normal, Vec2::new(1.0, 1.0), tangent),
            StaticVertex::new(
                Vec3::new(hw, 0.0, -hd),
                normal,
                Vec2::new(1.0, 0.0),
                tangent,
            ),
            StaticVertex::new(
                Vec3::new(-hw, 0.0, -hd),
                normal,
                Vec2::new(0.0, 0.0),
                tangent,
            ),
        ];
        let indices = vec![0, 1, 2, 0, 2, 3];

        Self::from_static(vertices, indices)
    }
}

fn push_cylinder_side(
    vertices: &mut Vec<StaticVertex>,
    indices: &mut Vec<u32>,
    radius: f32,
    half_h: f32,
    segs: u32,
) {
    let Ok(base) = u32::try_from(vertices.len()) else {
        panic!("cylinder vertex count exceeds u32::MAX");
    };
    for s in 0..=segs {
        let u = s as f32 / segs as f32;
        let theta = u * TAU;
        let (sin_t, cos_t) = theta.sin_cos();
        let normal = Vec3::new(cos_t, 0.0, sin_t);
        let tangent = Vec4::new(-sin_t, 0.0, cos_t, 1.0);
        let x = cos_t * radius;
        let z = sin_t * radius;

        vertices.push(StaticVertex::new(
            Vec3::new(x, half_h, z),
            normal,
            Vec2::new(u, 0.0),
            tangent,
        ));
        vertices.push(StaticVertex::new(
            Vec3::new(x, -half_h, z),
            normal,
            Vec2::new(u, 1.0),
            tangent,
        ));
    }

    for s in 0..segs {
        let top_a = base + s * 2;
        let bot_a = top_a + 1;
        let top_b = top_a + 2;
        let bot_b = top_a + 3;
        indices.extend_from_slice(&[top_a, top_b, bot_a, top_b, bot_b, bot_a]);
    }
}

fn push_cylinder_cap(
    vertices: &mut Vec<StaticVertex>,
    indices: &mut Vec<u32>,
    radius: f32,
    y: f32,
    segs: u32,
    is_top: bool,
) {
    let normal = if is_top { Vec3::Y } else { Vec3::NEG_Y };
    let tangent = Vec4::new(1.0, 0.0, 0.0, 1.0);
    let Ok(center_idx) = u32::try_from(vertices.len()) else {
        panic!("cylinder vertex count exceeds u32::MAX");
    };
    vertices.push(StaticVertex::new(
        Vec3::new(0.0, y, 0.0),
        normal,
        Vec2::new(0.5, 0.5),
        tangent,
    ));

    let Ok(ring_base) = u32::try_from(vertices.len()) else {
        panic!("cylinder vertex count exceeds u32::MAX");
    };
    for s in 0..=segs {
        let theta = (s as f32 / segs as f32) * TAU;
        let (sin_t, cos_t) = theta.sin_cos();
        vertices.push(StaticVertex::new(
            Vec3::new(cos_t * radius, y, sin_t * radius),
            normal,
            Vec2::new(0.5 + 0.5 * cos_t, 0.5 + 0.5 * sin_t),
            tangent,
        ));
    }

    for s in 0..segs {
        let a = ring_base + s;
        let b = a + 1;
        if is_top {
            indices.extend_from_slice(&[center_idx, b, a]);
        } else {
            indices.extend_from_slice(&[center_idx, a, b]);
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_mesh(mesh: &MeshData, expected_min: Vec3, expected_max: Vec3) {
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.indices.is_empty());
        assert_eq!(mesh.indices.len() % 3, 0);
        assert_eq!(mesh.submeshes.len(), 1);
        let Ok(index_count) = u32::try_from(mesh.indices.len()) else {
            panic!("index count overflow");
        };
        assert_eq!(mesh.submeshes[0].index_range, 0..index_count);

        let Ok(vert_count) = u32::try_from(mesh.vertices.len()) else {
            panic!("vertex count overflow");
        };
        for &idx in &mesh.indices {
            assert!(idx < vert_count);
        }
        for v in &mesh.vertices {
            let n = Vec3::from_array(v.normal);
            assert!((n.length() - 1.0).abs() < 1e-4);
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            assert!((t.length() - 1.0).abs() < 1e-4);
        }

        assert!((mesh.bounds.min - expected_min).length() < 1e-3);
        assert!((mesh.bounds.max - expected_max).length() < 1e-3);
    }

    #[test]
    fn primitive_meshes_have_valid_topology_normals_and_bounds() {
        assert_valid_mesh(
            &MeshData::cuboid(Vec3::new(2.0, 4.0, 6.0)),
            Vec3::new(-1.0, -2.0, -3.0),
            Vec3::new(1.0, 2.0, 3.0),
        );
        assert_valid_mesh(
            &MeshData::sphere(1.5, 24, 16),
            Vec3::splat(-1.5),
            Vec3::splat(1.5),
        );
        assert_valid_mesh(
            &MeshData::cylinder(1.0, 3.0, 24),
            Vec3::new(-1.0, -1.5, -1.0),
            Vec3::new(1.0, 1.5, 1.0),
        );
        assert_valid_mesh(
            &MeshData::plane(10.0, 4.0),
            Vec3::new(-5.0, 0.0, -2.0),
            Vec3::new(5.0, 0.0, 2.0),
        );
    }
}
