use std::path::Path;

use crate::core::asset::{
    AlphaMode, AssetData, Bone, Material, MorphData, MorphDelta, SdefVertex, ShadingModel,
    SphereMode, Submesh, TextureColorSpace, TextureData, TextureSource, Vertex,
};
use rmmd::pmx::{
    MorphData as PmxMorphData, PmxModel, Skinning, SphereMode as PmxSphereMode,
    Vertex as PmxVertex,
};

pub const MMD_TO_METERS: f32 = rmmd::MMD_TO_METERS;

#[derive(Copy, Clone, Debug, Default)]
pub struct ConvertOptions {
    pub alpha_mode_override: Option<AlphaMode>,
}

/// Converts a parsed PMX model into unified mani AssetData (right-handed, meters),
/// including packed vertex/UV morphs and SDEF skinning parameters.
pub fn from_pmx(model: &PmxModel, resource_dir: &str) -> AssetData {
    from_pmx_with_options(model, resource_dir, ConvertOptions::default())
}

pub fn from_pmx_with_options(
    model: &PmxModel,
    resource_dir: &str,
    options: ConvertOptions,
) -> AssetData {
    let mut has_sdef = false;
    let vertices: Vec<Vertex> = model
        .vertices
        .iter()
        .map(|src| {
            if matches!(src.skinning, Skinning::Sdef { .. }) {
                has_sdef = true;
            }
            let (joints, weights) = pack_skinning(src.skinning);
            // MMD is left-handed (+Z forward); negate Z for right-handed WebGPU/glTF space.
            Vertex {
                position: [
                    src.position[0] * MMD_TO_METERS,
                    src.position[1] * MMD_TO_METERS,
                    -src.position[2] * MMD_TO_METERS,
                ],
                normal: [src.normal[0], src.normal[1], -src.normal[2]],
                uv: src.uv,
                tangent: [0.0; 4],
                joints,
                weights,
                edge_scale: src.edge_scale,
            }
        })
        .collect();

    // Drop trailing partial triangle indices and flip winding to match the Z mirror.
    let tri_count = model.indices.len() / 3;
    let mut indices = Vec::with_capacity(tri_count * 3);
    for t in 0..tri_count {
        let base = t * 3;
        indices.push(model.indices[base]);
        indices.push(model.indices[base + 2]);
        indices.push(model.indices[base + 1]);
    }

    let textures: Vec<TextureSource> = model
        .textures
        .iter()
        .map(|rel_path| {
            let normalized = rel_path.replace('\\', "/");
            let full = if resource_dir.is_empty() {
                normalized
            } else {
                Path::new(resource_dir)
                    .join(normalized)
                    .to_string_lossy()
                    .into_owned()
            };
            TextureSource {
                data: TextureData::FilePath(full),
                color_space: TextureColorSpace::Srgb,
            }
        })
        .collect();

    let mut materials = Vec::with_capacity(model.materials.len());
    let mut submeshes = Vec::with_capacity(model.materials.len());
    let mut index_cursor = 0usize;

    for (idx, mat) in model.materials.iter().enumerate() {
        let tex_idx = resolve_texture_index(mat.texture_index, textures.len());
        let sph_idx = resolve_texture_index(mat.sphere_index, textures.len());
        let toon_idx = if !mat.shared_toon {
            resolve_texture_index(mat.toon_index, textures.len())
        } else {
            None
        };
        let shared_toon_index = if mat.shared_toon && (0..10).contains(&mat.toon_index) {
            Some(mat.toon_index as u8)
        } else {
            None
        };

        let alpha_mode = if let Some(override_mode) = options.alpha_mode_override {
            override_mode
        } else if mat.diffuse[3] < 0.999 {
            AlphaMode::Blend
        } else {
            AlphaMode::Opaque
        };

        let name = if !mat.name_en.is_empty() {
            mat.name_en.clone()
        } else {
            mat.name_jp.clone()
        };

        materials.push(Material {
            name,
            shading: ShadingModel::MmdToon,
            alpha_mode,
            alpha_cutoff: 0.05,
            double_sided: mat.flags.double_sided,
            base_color: mat.diffuse,
            specular_color: mat.specular,
            ambient_color: mat.ambient,
            specular_power: mat.specular_power,
            albedo_texture: tex_idx,
            toon_texture: toon_idx,
            shared_toon_index,
            sphere_texture: sph_idx,
            sphere_mode: match mat.sphere_mode {
                PmxSphereMode::Multiply => SphereMode::Multiply,
                PmxSphereMode::Add => SphereMode::Add,
                PmxSphereMode::None | PmxSphereMode::SubTexture => SphereMode::None,
            },
            cast_shadow: mat.flags.self_shadow_map,
            receive_shadow: mat.flags.self_shadow,
            draw_edge: mat.flags.draw_edge && mat.edge_size > 0.0 && mat.edge_color[3] > 0.0,
            edge_color: mat.edge_color,
            edge_size: mat.edge_size * MMD_TO_METERS * 0.02,
            ..Default::default()
        });

        let remaining = indices.len().saturating_sub(index_cursor);
        let clamped_count = (mat.index_count as usize).min(remaining);
        submeshes.push(Submesh {
            first_index: index_cursor as u32,
            index_count: clamped_count as u32,
            material_index: idx as u32,
        });
        index_cursor += clamped_count;
    }

    let bones: Vec<Bone> = model
        .bones
        .iter()
        .map(|b| Bone {
            name: if !b.name_jp.is_empty() {
                b.name_jp.clone()
            } else {
                b.name_en.clone()
            },
            parent_index: b.parent_index,
            rest_position: [
                b.position[0] * MMD_TO_METERS,
                b.position[1] * MMD_TO_METERS,
                -b.position[2] * MMD_TO_METERS,
            ],
        })
        .collect();

    let morphs = pack_morph_data(model, vertices.len());
    let sdef_vertices = if has_sdef {
        pack_sdef_vertices(&model.vertices)
    } else {
        Vec::new()
    };

    let bounds = AssetData::compute_bounds(&vertices);
    let name = if !model.name_en.is_empty() {
        model.name_en.clone()
    } else {
        model.name_jp.clone()
    };

    AssetData {
        name,
        vertices,
        indices,
        materials,
        submeshes,
        textures,
        bones,
        morphs,
        sdef_vertices,
        bounds,
    }
}

fn resolve_texture_index(raw_index: i32, texture_count: usize) -> Option<u32> {
    if raw_index < 0 {
        return None;
    }
    let idx = raw_index as usize;
    if idx >= texture_count {
        None
    } else {
        Some(idx as u32)
    }
}

fn clamp_bone_index(raw: i32) -> u16 {
    if raw < 0 {
        0
    } else {
        (raw as u32).min(u32::from(u16::MAX)) as u16
    }
}

fn pack_skinning(skinning: Skinning) -> ([u16; 4], [f32; 4]) {
    match skinning {
        Skinning::Bdef1 { bone } => ([clamp_bone_index(bone), 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
        Skinning::Bdef2 { bones, weight0 } | Skinning::Sdef { bones, weight0, .. } => {
            let w0 = weight0.clamp(0.0, 1.0);
            (
                [clamp_bone_index(bones[0]), clamp_bone_index(bones[1]), 0, 0],
                [w0, 1.0 - w0, 0.0, 0.0],
            )
        }
        Skinning::Bdef4 { bones, weights } | Skinning::Qdef { bones, weights } => {
            let sum = weights[0] + weights[1] + weights[2] + weights[3];
            let norm = if sum > 1e-6 {
                [
                    weights[0] / sum,
                    weights[1] / sum,
                    weights[2] / sum,
                    weights[3] / sum,
                ]
            } else {
                [1.0, 0.0, 0.0, 0.0]
            };
            (
                [
                    clamp_bone_index(bones[0]),
                    clamp_bone_index(bones[1]),
                    clamp_bone_index(bones[2]),
                    clamp_bone_index(bones[3]),
                ],
                norm,
            )
        }
    }
}

fn pack_morph_data(model: &PmxModel, vertex_count: usize) -> Option<MorphData> {
    if model.morphs.is_empty() || vertex_count == 0 {
        return None;
    }

    let mut per_vertex: Vec<Vec<MorphDelta>> = vec![Vec::new(); vertex_count];
    let mut total_deltas = 0usize;

    for (morph_idx, morph) in model.morphs.iter().enumerate() {
        match &morph.data {
            PmxMorphData::Vertex(entries) => {
                for e in entries {
                    let vi = e.vertex_index as usize;
                    if vi < vertex_count {
                        per_vertex[vi].push(MorphDelta {
                            morph_index: morph_idx as u32,
                            dx: e.offset[0] * MMD_TO_METERS,
                            dy: e.offset[1] * MMD_TO_METERS,
                            dz: -e.offset[2] * MMD_TO_METERS,
                            du: 0.0,
                            dv: 0.0,
                        });
                        total_deltas += 1;
                    }
                }
            }
            PmxMorphData::Uv(entries) => {
                for e in entries {
                    let vi = e.vertex_index as usize;
                    if vi < vertex_count {
                        per_vertex[vi].push(MorphDelta {
                            morph_index: morph_idx as u32,
                            dx: 0.0,
                            dy: 0.0,
                            dz: 0.0,
                            du: e.offset[0],
                            dv: e.offset[1],
                        });
                        total_deltas += 1;
                    }
                }
            }
            _ => {}
        }
    }

    if total_deltas == 0 {
        return None;
    }

    let mut vertex_ranges = Vec::with_capacity(vertex_count);
    let mut deltas = Vec::with_capacity(total_deltas);
    for list in per_vertex {
        let start = deltas.len() as u32;
        let count = list.len() as u32;
        vertex_ranges.push([start, count]);
        deltas.extend(list);
    }

    Some(MorphData {
        morph_count: model.morphs.len() as u32,
        vertex_ranges,
        deltas,
    })
}

fn pack_sdef_vertices(vertices: &[PmxVertex]) -> Vec<SdefVertex> {
    vertices
        .iter()
        .map(|v| match v.skinning {
            Skinning::Sdef {
                weight0, c, r0, r1, ..
            } => {
                let w0 = weight0.clamp(0.0, 1.0);
                let w1 = 1.0 - w0;
                let center = [
                    c[0] * MMD_TO_METERS,
                    c[1] * MMD_TO_METERS,
                    -c[2] * MMD_TO_METERS,
                ];
                let raw_r0 = [
                    r0[0] * MMD_TO_METERS,
                    r0[1] * MMD_TO_METERS,
                    -r0[2] * MMD_TO_METERS,
                ];
                let raw_r1 = [
                    r1[0] * MMD_TO_METERS,
                    r1[1] * MMD_TO_METERS,
                    -r1[2] * MMD_TO_METERS,
                ];
                // Pre-adjust SDEF control points so cr0 * w0 + cr1 * w1 == center in bind pose.
                let rw = [
                    raw_r0[0] * w0 + raw_r1[0] * w1,
                    raw_r0[1] * w0 + raw_r1[1] * w1,
                    raw_r0[2] * w0 + raw_r1[2] * w1,
                ];
                let adj_r0 = [
                    center[0] + raw_r0[0] - rw[0],
                    center[1] + raw_r0[1] - rw[1],
                    center[2] + raw_r0[2] - rw[2],
                ];
                let adj_r1 = [
                    center[0] + raw_r1[0] - rw[0],
                    center[1] + raw_r1[1] - rw[1],
                    center[2] + raw_r1[2] - rw[2],
                ];
                SdefVertex {
                    c_flag: [center[0], center[1], center[2], 1.0],
                    cr0_pad: [
                        (center[0] + adj_r0[0]) * 0.5,
                        (center[1] + adj_r0[1]) * 0.5,
                        (center[2] + adj_r0[2]) * 0.5,
                        0.0,
                    ],
                    cr1_pad: [
                        (center[0] + adj_r1[0]) * 0.5,
                        (center[1] + adj_r1[1]) * 0.5,
                        (center[2] + adj_r1[2]) * 0.5,
                        0.0,
                    ],
                }
            }
            _ => SdefVertex::default(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_sdef_vertices_preserves_bind_pose_center() {
        let v = PmxVertex {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 0.0],
            additional_uv: [[0.0; 4]; 4],
            skinning: Skinning::Sdef {
                bones: [0, 1],
                weight0: 0.35,
                c: [1.0, 2.0, 3.0],
                r0: [0.5, 1.5, 2.0],
                r1: [2.0, 3.0, 4.5],
            },
            edge_scale: 1.0,
        };
        let packed = pack_sdef_vertices(&[v]);
        let s = packed[0];
        let w0 = 0.35f32;
        let w1 = 1.0 - w0;
        for axis in 0..3 {
            let weighted = s.cr0_pad[axis] * w0 + s.cr1_pad[axis] * w1;
            assert!((weighted - s.c_flag[axis]).abs() < 1e-5);
        }
        assert_eq!(s.c_flag[3], 1.0);
    }
}
