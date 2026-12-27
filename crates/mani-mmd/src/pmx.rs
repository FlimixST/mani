use std::path::Path;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};
use mani_anim::{Bone, MorphTargetDef, MorphTargetDelta, MorphTargetSet, Skeleton};
use mani_core::{MeshData, SkinWeights, StaticVertex, SubMesh, Transform};
use rmmd::pmx::{
    Joint as PmxJoint, Material as PmxMaterial, MorphData as PmxMorphData, PmxModel,
    RigidBody as PmxRigidBody, Skinning, SphereMode as PmxSphereMode, Vertex as PmxVertex,
};

use crate::coords::{
    MMD_TO_METERS, mmd_angular_limits_to_rh, mmd_dir_to_rh, mmd_pos_to_rh, mmd_quat_to_rh,
};
use crate::error::MmdError;
use crate::ik::{MAX_IK_LOOPS, MmdAppendBone, MmdIkChain, MmdIkLink};
use crate::morphs::{
    MmdBoneMorphOffset, MmdGroupMorphOffset, MmdMaterialMorphOffset, MmdMaterialMorphOp,
    MmdMorphData, MmdMorphEntry, MmdMorphTable, MmdUvMorphOffset,
};
use crate::skinning::MmdSkinKind;

/// MMD sphere map blending mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MmdSphereMode {
    #[default]
    None,
    Multiply,
    Add,
    SubTexture,
}

/// Per-vertex spherical deform (SDEF) parameters packed for GPU upload.
///
/// `c_flag[3] == 1.0` indicates an active SDEF vertex; `0.0` falls back to linear blend skinning.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct SdefVertex {
    pub c_flag: [f32; 4],
    pub cr0_pad: [f32; 4],
    pub cr1_pad: [f32; 4],
}

const _: () = assert!(size_of::<SdefVertex>() == 48);

impl Default for SdefVertex {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Per-vertex outline edge scale multipliers from PMX.
#[derive(Debug, Clone, PartialEq)]
pub struct MmdEdgeScales {
    pub scales: Vec<f32>,
}

/// MMD material sidecar metadata converted from a PMX material.
#[derive(Debug, Clone, PartialEq)]
pub struct MmdMaterial {
    pub name: String,
    pub diffuse: [f32; 4],
    pub specular: [f32; 3],
    pub specular_power: f32,
    pub ambient: [f32; 3],
    pub double_sided: bool,
    pub cast_shadow: bool,
    pub receive_shadow: bool,
    pub draw_edge: bool,
    pub edge_color: [f32; 4],
    pub edge_size_meters: f32,
    pub albedo_texture: Option<u32>,
    pub sphere_texture: Option<u32>,
    pub sphere_mode: MmdSphereMode,
    pub toon_texture: Option<u32>,
    pub shared_toon_index: Option<u8>,
}

/// Converted PMX model split into standard `mani` assets and MMD-specific sidecar data.
#[derive(Debug, Clone)]
pub struct LoadedPmx {
    pub name: String,
    pub mesh: MeshData,
    pub skeleton: Skeleton,
    pub morphs: Option<MorphTargetSet>,
    pub morph_table: MmdMorphTable,
    pub ik_chains: Vec<MmdIkChain>,
    pub append_bones: Vec<MmdAppendBone>,
    pub materials: Vec<MmdMaterial>,
    pub texture_paths: Vec<String>,
    pub skin_kinds: Vec<MmdSkinKind>,
    pub sdef_vertices: Vec<SdefVertex>,
    pub edge_scales: MmdEdgeScales,
    pub rigid_bodies: Vec<PmxRigidBody>,
    pub joints: Vec<PmxJoint>,
}

/// Loads and converts a PMX model from disk.
///
/// # Errors
/// Returns [`MmdError::PmxLoad`] on I/O or parse failure, or conversion errors if indices overflow.
pub fn load_pmx_file(path: impl AsRef<Path>) -> Result<LoadedPmx, MmdError> {
    let path_ref = path.as_ref();
    let model = rmmd::pmx::load_file(path_ref)?;
    let resource_dir = path_ref.parent().unwrap_or_else(|| Path::new(""));
    from_pmx(&model, resource_dir)
}

/// Parses and converts a PMX model from raw bytes.
///
/// # Errors
/// Returns [`MmdError::PmxParse`] if the buffer is invalid, or conversion errors on overflow.
pub fn load_pmx_bytes(bytes: &[u8], resource_dir: &Path) -> Result<LoadedPmx, MmdError> {
    let model = rmmd::pmx::parse(bytes)?;
    from_pmx(&model, resource_dir)
}

/// Converts a parsed [`PmxModel`] into standard `mani` mesh, skeleton, morph, and MMD sidecar data.
///
/// # Errors
/// Returns [`MmdError::InvalidModel`] if triangle indices reference vertices past the vertex buffer,
/// or [`MmdError::IndexOverflow`] if counts exceed `u32::MAX`.
pub fn from_pmx(model: &PmxModel, resource_dir: &Path) -> Result<LoadedPmx, MmdError> {
    let vertex_count_u32 =
        u32::try_from(model.vertices.len()).map_err(|_| MmdError::IndexOverflow {
            context: "PMX vertex count",
        })?;
    let bone_count = model.bones.len();

    let (vertices, skin_weights, skin_kinds, edge_scales, has_sdef) =
        convert_vertices(&model.vertices, bone_count);
    let indices = convert_indices(&model.indices, model.vertices.len())?;
    let texture_paths = resolve_texture_paths(&model.textures, resource_dir);
    let (materials, submeshes) =
        convert_materials(&model.materials, texture_paths.len(), indices.len())?;
    let skeleton = build_skeleton(&model.bones)?;
    let morphs = build_morphs(model, vertex_count_u32)?;
    let morph_table = build_morph_table(model, vertex_count_u32, bone_count, materials.len());
    let ik_chains = extract_ik_chains(&model.bones);
    let append_bones = extract_append_bones(&model.bones);
    let sdef_vertices = if has_sdef {
        pack_sdef_vertices(&model.vertices)
    } else {
        Vec::new()
    };

    let bounds = MeshData::compute_bounds(&vertices);
    let skin = if bone_count > 0 {
        Some(skin_weights)
    } else {
        None
    };

    let mesh = MeshData {
        vertices,
        skin,
        indices,
        submeshes,
        bounds,
    };

    let name = pick_name(&model.name_en, &model.name_jp);

    Ok(LoadedPmx {
        name,
        mesh,
        skeleton,
        morphs,
        morph_table,
        ik_chains,
        append_bones,
        materials,
        texture_paths,
        skin_kinds,
        sdef_vertices,
        edge_scales: MmdEdgeScales {
            scales: edge_scales,
        },
        rigid_bodies: model.rigid_bodies.clone(),
        joints: model.joints.clone(),
    })
}

fn convert_vertices(
    src_vertices: &[PmxVertex],
    bone_count: usize,
) -> (
    Vec<StaticVertex>,
    Vec<SkinWeights>,
    Vec<MmdSkinKind>,
    Vec<f32>,
    bool,
) {
    let count = src_vertices.len();
    let mut vertices = Vec::with_capacity(count);
    let mut skin_weights = Vec::with_capacity(count);
    let mut skin_kinds = Vec::with_capacity(count);
    let mut edge_scales = Vec::with_capacity(count);
    let mut has_sdef = false;

    for src in src_vertices {
        let kind = match src.skinning {
            Skinning::Sdef { .. } => {
                has_sdef = true;
                MmdSkinKind::Sdef
            }
            Skinning::Qdef { .. } => MmdSkinKind::Qdef,
            Skinning::Bdef1 { .. } | Skinning::Bdef2 { .. } | Skinning::Bdef4 { .. } => {
                MmdSkinKind::Lbs
            }
        };
        let position = mmd_pos_to_rh(src.position);
        let raw_normal = mmd_dir_to_rh(src.normal);
        let normal = raw_normal.try_normalize().unwrap_or(Vec3::Y);
        let uv = Vec2::from_array(src.uv);

        vertices.push(StaticVertex::new(position, normal, uv, Vec4::W));
        skin_weights.push(pack_skinning(src.skinning, bone_count));
        skin_kinds.push(kind);
        edge_scales.push(if src.edge_scale.is_finite() {
            src.edge_scale.max(0.0)
        } else {
            0.0
        });
    }

    (vertices, skin_weights, skin_kinds, edge_scales, has_sdef)
}

fn convert_indices(src_indices: &[u32], vertex_count: usize) -> Result<Vec<u32>, MmdError> {
    let tri_count = src_indices.len() / 3;
    let mut indices = Vec::with_capacity(tri_count * 3);

    for t in 0..tri_count {
        let base = t * 3;
        let i0 = src_indices[base];
        let i1 = src_indices[base + 1];
        let i2 = src_indices[base + 2];

        if i0 as usize >= vertex_count || i1 as usize >= vertex_count || i2 as usize >= vertex_count
        {
            return Err(MmdError::InvalidModel {
                detail: format!(
                    "triangle {t} references vertex out of bounds ({i0}, {i1}, {i2} vs {vertex_count})"
                ),
            });
        }
        // Flip winding order to match the Z-mirror handedness conversion.
        indices.push(i0);
        indices.push(i2);
        indices.push(i1);
    }

    Ok(indices)
}

fn resolve_texture_paths(textures: &[String], resource_dir: &Path) -> Vec<String> {
    let mut paths = Vec::with_capacity(textures.len());
    let has_dir = !resource_dir.as_os_str().is_empty();
    for rel in textures {
        let normalized = rel.replace('\\', "/");
        if has_dir {
            paths.push(resource_dir.join(normalized).to_string_lossy().into_owned());
        } else {
            paths.push(normalized);
        }
    }
    paths
}

fn convert_materials(
    src_materials: &[PmxMaterial],
    texture_count: usize,
    total_indices: usize,
) -> Result<(Vec<MmdMaterial>, Vec<SubMesh>), MmdError> {
    let mut materials = Vec::with_capacity(src_materials.len());
    let mut submeshes = Vec::with_capacity(src_materials.len());
    let mut index_cursor = 0usize;

    for (slot_idx, mat) in src_materials.iter().enumerate() {
        let slot_u32 = u32::try_from(slot_idx).map_err(|_| MmdError::IndexOverflow {
            context: "PMX material index",
        })?;
        let albedo_texture = resolve_texture_index(mat.texture_index, texture_count);
        let sphere_texture = resolve_texture_index(mat.sphere_index, texture_count);
        let toon_texture = if mat.shared_toon {
            None
        } else {
            resolve_texture_index(mat.toon_index, texture_count)
        };
        let shared_toon_index = if mat.shared_toon {
            u8::try_from(mat.toon_index).ok().filter(|&idx| idx < 10)
        } else {
            None
        };

        let sphere_mode = match mat.sphere_mode {
            PmxSphereMode::None => MmdSphereMode::None,
            PmxSphereMode::Multiply => MmdSphereMode::Multiply,
            PmxSphereMode::Add => MmdSphereMode::Add,
            PmxSphereMode::SubTexture => MmdSphereMode::SubTexture,
        };

        let edge_size_meters = if mat.edge_size.is_finite() && mat.edge_size > 0.0 {
            mat.edge_size * MMD_TO_METERS * 0.02
        } else {
            0.0
        };

        materials.push(MmdMaterial {
            name: pick_name(&mat.name_en, &mat.name_jp),
            diffuse: mat.diffuse,
            specular: mat.specular,
            specular_power: mat.specular_power,
            ambient: mat.ambient,
            double_sided: mat.flags.double_sided,
            cast_shadow: mat.flags.self_shadow_map,
            receive_shadow: mat.flags.self_shadow,
            draw_edge: mat.flags.draw_edge,
            edge_color: mat.edge_color,
            edge_size_meters,
            albedo_texture,
            sphere_texture,
            sphere_mode,
            toon_texture,
            shared_toon_index,
        });

        let remaining = total_indices.saturating_sub(index_cursor);
        let count = (mat.index_count as usize).min(remaining);
        let start_u32 = u32::try_from(index_cursor).map_err(|_| MmdError::IndexOverflow {
            context: "PMX submesh start index",
        })?;
        let end_u32 = u32::try_from(index_cursor + count).map_err(|_| MmdError::IndexOverflow {
            context: "PMX submesh end index",
        })?;

        submeshes.push(SubMesh {
            index_range: start_u32..end_u32,
            material_slot: slot_u32,
        });
        index_cursor += count;
    }

    Ok((materials, submeshes))
}

fn build_skeleton(src_bones: &[rmmd::pmx::Bone]) -> Result<Skeleton, MmdError> {
    let count = src_bones.len();
    if u32::try_from(count).is_err() {
        return Err(MmdError::IndexOverflow {
            context: "PMX bone count",
        });
    }

    let mut world_positions = Vec::with_capacity(count);
    for b in src_bones {
        world_positions.push(mmd_pos_to_rh(b.position));
    }

    let mut bones = Vec::with_capacity(count);
    for (idx, b) in src_bones.iter().enumerate() {
        let parent = resolve_bone_parent(b.parent_index, idx, count);
        let world_pos = world_positions[idx];
        let local_pos = match parent {
            Some(parent_id) => world_pos - world_positions[parent_id as usize],
            None => world_pos,
        };
        // VMD and VPD address bones by Japanese name first, falling back to English.
        let name = pick_name(&b.name_jp, &b.name_en);
        bones.push(Bone {
            name,
            parent,
            rest_local: Transform::from_position(local_pos),
            inverse_bind: Mat4::from_translation(-world_pos),
        });
    }

    Ok(Skeleton::new(bones))
}

fn build_morphs(model: &PmxModel, vertex_count: u32) -> Result<Option<MorphTargetSet>, MmdError> {
    if model.morphs.is_empty() || vertex_count == 0 {
        return Ok(None);
    }

    let mut defs = Vec::with_capacity(model.morphs.len());
    let mut has_vertex_delta = false;

    for morph in &model.morphs {
        let name = pick_name(&morph.name_jp, &morph.name_en);
        let mut deltas = Vec::new();
        if let PmxMorphData::Vertex(entries) = &morph.data {
            deltas.reserve(entries.len());
            for entry in entries {
                if entry.vertex_index < vertex_count {
                    deltas.push(MorphTargetDelta {
                        vertex_index: entry.vertex_index,
                        position: mmd_pos_to_rh(entry.offset),
                        normal: Vec3::ZERO,
                    });
                    has_vertex_delta = true;
                }
            }
        }
        defs.push(MorphTargetDef { name, deltas });
    }

    if !has_vertex_delta {
        return Ok(None);
    }

    Ok(Some(MorphTargetSet::build(vertex_count, &defs)?))
}

fn pack_skinning(skinning: Skinning, bone_count: usize) -> SkinWeights {
    let mut joints = [0u16; 4];
    let mut weights = [0.0f32; 4];

    match skinning {
        Skinning::Bdef1 { bone } => {
            assign_skin_slot(0, bone, 1.0, bone_count, &mut joints, &mut weights);
        }
        Skinning::Bdef2 { bones, weight0 } | Skinning::Sdef { bones, weight0, .. } => {
            let w0 = sanitize_weight(weight0).clamp(0.0, 1.0);
            let w1 = 1.0 - w0;
            assign_skin_slot(0, bones[0], w0, bone_count, &mut joints, &mut weights);
            assign_skin_slot(1, bones[1], w1, bone_count, &mut joints, &mut weights);
        }
        Skinning::Bdef4 { bones, weights: ws } | Skinning::Qdef { bones, weights: ws } => {
            for slot in 0..4 {
                let w = sanitize_weight(ws[slot]);
                assign_skin_slot(slot, bones[slot], w, bone_count, &mut joints, &mut weights);
            }
        }
    }

    let sum: f32 = weights.iter().sum();
    if sum > 1e-6 {
        let inv = 1.0 / sum;
        for w in &mut weights {
            *w *= inv;
        }
    } else {
        weights = [0.0; 4];
    }

    SkinWeights { joints, weights }
}

fn assign_skin_slot(
    slot: usize,
    raw_bone: i32,
    weight: f32,
    bone_count: usize,
    joints: &mut [u16; 4],
    weights: &mut [f32; 4],
) {
    if weight <= 0.0 {
        return;
    }
    if let Some(bone_u16) = resolve_bone_index_u16(raw_bone, bone_count) {
        joints[slot] = bone_u16;
        weights[slot] = weight;
    }
}

/// Packs SDEF control points into right-handed meters with bind-pose center invariance.
#[must_use]
pub fn pack_sdef_vertices(vertices: &[PmxVertex]) -> Vec<SdefVertex> {
    let mut out = Vec::with_capacity(vertices.len());
    for v in vertices {
        let packed = match v.skinning {
            Skinning::Sdef {
                weight0, c, r0, r1, ..
            } => {
                let w0 = sanitize_weight(weight0).clamp(0.0, 1.0);
                let w1 = 1.0 - w0;
                let center = mmd_pos_to_rh(c);
                let raw_r0 = mmd_pos_to_rh(r0);
                let raw_r1 = mmd_pos_to_rh(r1);
                // Adjust r0/r1 so cr0 * w0 + cr1 * w1 == center in bind pose.
                let rw = raw_r0 * w0 + raw_r1 * w1;
                let adj_r0 = center + raw_r0 - rw;
                let adj_r1 = center + raw_r1 - rw;
                let cr0 = (center + adj_r0) * 0.5;
                let cr1 = (center + adj_r1) * 0.5;
                SdefVertex {
                    c_flag: [center.x, center.y, center.z, 1.0],
                    cr0_pad: [cr0.x, cr0.y, cr0.z, 0.0],
                    cr1_pad: [cr1.x, cr1.y, cr1.z, 0.0],
                }
            }
            Skinning::Bdef1 { .. }
            | Skinning::Bdef2 { .. }
            | Skinning::Bdef4 { .. }
            | Skinning::Qdef { .. } => SdefVertex::default(),
        };
        out.push(packed);
    }
    out
}

#[inline]
fn sanitize_weight(w: f32) -> f32 {
    if w.is_finite() && w > 0.0 { w } else { 0.0 }
}

fn resolve_bone_index_u16(raw: i32, bone_count: usize) -> Option<u16> {
    let idx = usize::try_from(raw).ok()?;
    if idx < bone_count {
        u16::try_from(idx).ok()
    } else {
        None
    }
}

fn resolve_bone_parent(raw: i32, self_idx: usize, bone_count: usize) -> Option<u32> {
    let idx = usize::try_from(raw).ok()?;
    if idx < bone_count && idx != self_idx {
        u32::try_from(idx).ok()
    } else {
        None
    }
}

fn resolve_bone_index_u32(raw: i32, bone_count: usize) -> Option<u32> {
    let idx = usize::try_from(raw).ok()?;
    if idx < bone_count {
        u32::try_from(idx).ok()
    } else {
        None
    }
}

fn extract_ik_chains(src_bones: &[rmmd::pmx::Bone]) -> Vec<MmdIkChain> {
    let bone_count = src_bones.len();
    let mut ordered: Vec<(bool, i32, usize, &rmmd::pmx::IkData)> = Vec::new();
    for (idx, bone) in src_bones.iter().enumerate() {
        if bone.flags.ik
            && let Some(ik) = bone.ik.as_ref()
        {
            ordered.push((bone.flags.after_physics, bone.layer, idx, ik));
        }
    }
    ordered.sort_by_key(|&(after_physics, layer, idx, _)| (after_physics, layer, idx));

    let mut chains = Vec::with_capacity(ordered.len());
    for (after_physics, layer, bone_idx, ik) in ordered {
        let Ok(ik_bone_index) = u32::try_from(bone_idx) else {
            continue;
        };
        let Some(effector_bone_index) = resolve_bone_index_u32(ik.target_index, bone_count) else {
            continue;
        };
        let loop_count = u32::try_from(ik.loop_count.max(0))
            .unwrap_or(MAX_IK_LOOPS)
            .min(MAX_IK_LOOPS);
        let max_angle_rad = if ik.limit_rad.is_finite() && ik.limit_rad > 0.0 {
            ik.limit_rad
        } else {
            std::f32::consts::PI
        };

        let mut links = Vec::with_capacity(ik.links.len());
        for link in &ik.links {
            let Some(link_bone_index) = resolve_bone_index_u32(link.bone_index, bone_count) else {
                continue;
            };
            let angle_limits = if link.has_limits {
                let (mut min_rh, mut max_rh) =
                    mmd_angular_limits_to_rh(link.limit_min_rad, link.limit_max_rad);
                for axis in 0..3 {
                    if !min_rh[axis].is_finite() {
                        min_rh[axis] = 0.0;
                    }
                    if !max_rh[axis].is_finite() {
                        max_rh[axis] = 0.0;
                    }
                    if min_rh[axis] > max_rh[axis] {
                        std::mem::swap(&mut min_rh[axis], &mut max_rh[axis]);
                    }
                }
                Some((min_rh, max_rh))
            } else {
                None
            };
            links.push(MmdIkLink {
                bone_index: link_bone_index,
                angle_limits,
            });
        }

        if !links.is_empty() {
            chains.push(MmdIkChain {
                ik_bone_index,
                effector_bone_index,
                loop_count,
                max_angle_rad,
                layer,
                after_physics,
                links,
            });
        }
    }
    chains
}

fn extract_append_bones(src_bones: &[rmmd::pmx::Bone]) -> Vec<MmdAppendBone> {
    let bone_count = src_bones.len();
    let mut append_bones = Vec::new();
    for (idx, bone) in src_bones.iter().enumerate() {
        if !bone.flags.inherit_rotation && !bone.flags.inherit_translation {
            continue;
        }
        let Ok(bone_index) = u32::try_from(idx) else {
            continue;
        };
        let Some(parent_bone_index) =
            resolve_bone_parent(bone.inherit_parent_index, idx, bone_count)
        else {
            continue;
        };
        let factor = if bone.inherit_weight.is_finite() {
            bone.inherit_weight
        } else {
            0.0
        };
        append_bones.push(MmdAppendBone {
            bone_index,
            parent_bone_index,
            factor,
            inherit_rotation: bone.flags.inherit_rotation,
            inherit_translation: bone.flags.inherit_translation,
            layer: bone.layer,
            after_physics: bone.flags.after_physics,
            inherit_local: bone.flags.inherit_local,
        });
    }
    append_bones
}

fn build_morph_table(
    model: &PmxModel,
    vertex_count: u32,
    bone_count: usize,
    material_count: usize,
) -> MmdMorphTable {
    let morph_count = model.morphs.len();
    let mut entries = Vec::with_capacity(morph_count);

    for (morph_idx, morph) in model.morphs.iter().enumerate() {
        let name = pick_name(&morph.name_jp, &morph.name_en);
        let (vertex_target_index, data) = match &morph.data {
            PmxMorphData::Vertex(_) => (u32::try_from(morph_idx).ok(), MmdMorphData::Vertex),
            PmxMorphData::Group(items) => {
                let offsets = convert_group_offsets(items, morph_idx, morph_count);
                (None, MmdMorphData::Group(offsets))
            }
            PmxMorphData::Flip(items) => {
                let offsets = convert_group_offsets(items, morph_idx, morph_count);
                (None, MmdMorphData::Flip(offsets))
            }
            PmxMorphData::Bone(items) => {
                let mut offsets = Vec::with_capacity(items.len());
                for item in items {
                    let Some(bone_index) = resolve_bone_index_u32(item.bone_index, bone_count)
                    else {
                        continue;
                    };
                    offsets.push(MmdBoneMorphOffset {
                        bone_index,
                        translation: mmd_pos_to_rh(item.translation),
                        rotation: mmd_quat_to_rh(item.rotation),
                    });
                }
                (None, MmdMorphData::Bone(offsets))
            }
            PmxMorphData::Material(items) => {
                let offsets = convert_material_morph_offsets(items, material_count);
                (None, MmdMorphData::Material(offsets))
            }
            PmxMorphData::Uv(items) => (
                None,
                MmdMorphData::Uv(convert_uv_offsets(items, 0, vertex_count)),
            ),
            PmxMorphData::Uv1(items) => (
                None,
                MmdMorphData::Uv(convert_uv_offsets(items, 1, vertex_count)),
            ),
            PmxMorphData::Uv2(items) => (
                None,
                MmdMorphData::Uv(convert_uv_offsets(items, 2, vertex_count)),
            ),
            PmxMorphData::Uv3(items) => (
                None,
                MmdMorphData::Uv(convert_uv_offsets(items, 3, vertex_count)),
            ),
            PmxMorphData::Uv4(items) => (
                None,
                MmdMorphData::Uv(convert_uv_offsets(items, 4, vertex_count)),
            ),
            PmxMorphData::Impulse(_) => (None, MmdMorphData::Unsupported),
        };

        entries.push(MmdMorphEntry {
            name,
            panel: morph.panel,
            vertex_target_index,
            data,
        });
    }

    MmdMorphTable::new(entries)
}

fn convert_group_offsets(
    items: &[rmmd::pmx::GroupMorphOffset],
    self_idx: usize,
    morph_count: usize,
) -> Vec<MmdGroupMorphOffset> {
    let mut offsets = Vec::with_capacity(items.len());
    for item in items {
        let Ok(child_idx) = usize::try_from(item.morph_index) else {
            continue;
        };
        if child_idx < morph_count
            && child_idx != self_idx
            && let Ok(child_u32) = u32::try_from(child_idx)
        {
            offsets.push(MmdGroupMorphOffset {
                morph_index: child_u32,
                weight: sanitize_finite(item.weight),
            });
        }
    }
    offsets
}

fn convert_material_morph_offsets(
    items: &[rmmd::pmx::MaterialMorphOffset],
    material_count: usize,
) -> Vec<MmdMaterialMorphOffset> {
    let mut offsets = Vec::with_capacity(items.len());
    for item in items {
        let material_index = if item.material_index < 0 {
            None
        } else {
            let Ok(idx) = usize::try_from(item.material_index) else {
                continue;
            };
            if idx >= material_count {
                continue;
            }
            let Ok(idx_u32) = u32::try_from(idx) else {
                continue;
            };
            Some(idx_u32)
        };
        let op = if item.operation == 0 {
            MmdMaterialMorphOp::Multiply
        } else {
            MmdMaterialMorphOp::Add
        };
        let edge_size = match op {
            MmdMaterialMorphOp::Multiply => sanitize_finite(item.edge_size),
            MmdMaterialMorphOp::Add => sanitize_finite(item.edge_size) * MMD_TO_METERS * 0.02,
        };
        offsets.push(MmdMaterialMorphOffset {
            material_index,
            op,
            diffuse: sanitize_arr4(item.diffuse),
            specular: sanitize_arr3(item.specular),
            specular_power: sanitize_finite(item.specular_power),
            ambient: sanitize_arr3(item.ambient),
            edge_color: sanitize_arr4(item.edge_color),
            edge_size,
            tex_tint: sanitize_arr4(item.texture_tint),
            sphere_tint: sanitize_arr4(item.sphere_tint),
            toon_tint: sanitize_arr4(item.toon_tint),
        });
    }
    offsets
}

fn convert_uv_offsets(
    items: &[rmmd::pmx::UvMorphOffset],
    channel: u8,
    vertex_count: u32,
) -> Vec<MmdUvMorphOffset> {
    let mut offsets = Vec::with_capacity(items.len());
    for item in items {
        if item.vertex_index < vertex_count {
            offsets.push(MmdUvMorphOffset {
                vertex_index: item.vertex_index,
                channel,
                offset: sanitize_arr4(item.offset),
            });
        }
    }
    offsets
}

#[inline]
fn sanitize_finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn sanitize_arr3(v: [f32; 3]) -> [f32; 3] {
    [
        sanitize_finite(v[0]),
        sanitize_finite(v[1]),
        sanitize_finite(v[2]),
    ]
}

#[inline]
fn sanitize_arr4(v: [f32; 4]) -> [f32; 4] {
    [
        sanitize_finite(v[0]),
        sanitize_finite(v[1]),
        sanitize_finite(v[2]),
        sanitize_finite(v[3]),
    ]
}

fn resolve_texture_index(raw: i32, texture_count: usize) -> Option<u32> {
    let idx = usize::try_from(raw).ok()?;
    if idx < texture_count {
        u32::try_from(idx).ok()
    } else {
        None
    }
}

fn pick_name(primary: &str, fallback: &str) -> String {
    if !primary.is_empty() {
        primary.to_owned()
    } else {
        fallback.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_sdef_vertices_preserves_bind_pose_center() {
        let sdef_vertex = PmxVertex {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 1.0, 0.0],
            uv: [0.25, 0.75],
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
        let bdef_vertex = PmxVertex {
            skinning: Skinning::Bdef1 { bone: 0 },
            ..sdef_vertex.clone()
        };

        let packed = pack_sdef_vertices(&[sdef_vertex, bdef_vertex]);
        assert_eq!(packed.len(), 2);
        assert!((packed[0].c_flag[3] - 1.0).abs() < 1e-6);
        assert_eq!(packed[1].c_flag[3], 0.0);

        let c = Vec3::new(
            packed[0].c_flag[0],
            packed[0].c_flag[1],
            packed[0].c_flag[2],
        );
        let cr0 = Vec3::new(
            packed[0].cr0_pad[0],
            packed[0].cr0_pad[1],
            packed[0].cr0_pad[2],
        );
        let cr1 = Vec3::new(
            packed[0].cr1_pad[0],
            packed[0].cr1_pad[1],
            packed[0].cr1_pad[2],
        );
        let blended = cr0 * 0.35 + cr1 * 0.65;
        assert!((blended - c).length() < 1e-6);
    }

    #[test]
    fn skinning_zeroes_negative_and_out_of_bounds_bone_indices() {
        let neg_bdef1 = pack_skinning(Skinning::Bdef1 { bone: -1 }, 4);
        assert_eq!(neg_bdef1.weights, [0.0, 0.0, 0.0, 0.0]);

        let oob_bdef2 = pack_skinning(
            Skinning::Bdef2 {
                bones: [2, 99],
                weight0: 0.4,
            },
            4,
        );
        assert_eq!(oob_bdef2.joints[0], 2);
        assert!((oob_bdef2.weights[0] - 1.0).abs() < 1e-6);
        assert_eq!(oob_bdef2.weights[1], 0.0);
    }
}
