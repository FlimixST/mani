use std::ops::Range;

use glam::{Mat4, Vec3};
use myth_resources::geometry::{Attribute, Geometry, VertexFormat};
use myth_scene::skeleton::Skeleton;

use crate::error::MmdError;
use crate::model::{MMD_TO_METERS, MmdModel};
use crate::player::MmdPlayer;
use crate::shader::MmdToonMaterial;

/// Submesh slice of a PMX model referencing one material and an index range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MmdMythSubmesh {
    pub material_index: usize,
    pub index_range: Range<u32>,
}

/// Converted `myth_resources` geometry, submesh slices, and toon materials for an [`MmdModel`].
#[derive(Debug)]
pub struct MmdMythGeometry {
    pub geometry: Geometry,
    pub submeshes: Vec<MmdMythSubmesh>,
    pub materials: Vec<MmdToonMaterial>,
    /// PMX morph indices packed into `geometry`'s GPU morph position storage buffer, in target order.
    pub vertex_morph_indices: Vec<usize>,
    pub scale: f32,
    base_positions: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

impl MmdMythGeometry {
    /// Builds a [`Geometry`] view for one PMX material group sharing the underlying vertex
    /// buffers and slicing the index buffer to this submesh's triangles.
    #[must_use]
    pub fn submesh_geometry(&self, submesh_index: usize) -> Option<Geometry> {
        self.submesh_geometry_with_morphs(submesh_index, false)
    }

    /// Builds a [`Geometry`] view for one PMX material group, optionally sharing the GPU
    /// position morph target buffer from [`Self::geometry`].
    #[must_use]
    pub fn submesh_geometry_with_morphs(
        &self,
        submesh_index: usize,
        attach_morphs: bool,
    ) -> Option<Geometry> {
        let submesh = self.submeshes.get(submesh_index)?;
        let start = submesh.index_range.start as usize;
        let end = submesh.index_range.end as usize;
        let index_slice = self.indices.get(start..end)?;
        let mut geom = Geometry::new();
        for (name, attr) in self.geometry.attributes() {
            geom.set_attribute(name, attr.clone());
        }
        // myth_render draws indexed meshes from 0..index_count rather than Geometry::draw_range.
        geom.set_indices_u32(index_slice);
        if attach_morphs && self.geometry.has_morph_targets() {
            geom.share_morph_positions_from(&self.geometry);
        }
        geom.topology = self.geometry.topology;
        geom.bounding_box = self.geometry.bounding_box;
        geom.bounding_sphere = self.geometry.bounding_sphere;
        Some(geom)
    }

    /// Returns rest-pose vertex positions in Myth right-handed meter space.
    #[inline]
    #[must_use]
    pub fn base_positions(&self) -> &[[f32; 3]] {
        &self.base_positions
    }
}

/// Per-instance frame sync helper for updating `myth` vertex morphs and skeleton joint matrices
/// from an [`MmdPlayer`] without per-frame heap allocations.
#[derive(Debug, Clone)]
pub struct MmdMythRig {
    scale: f32,
    base_positions: Vec<[f32; 3]>,
    scratch_positions: Vec<[f32; 3]>,
    dirty_vertices: Vec<usize>,
}

impl MmdMythRig {
    /// Creates a rig from a converted [`MmdMythGeometry`].
    #[must_use]
    pub fn from_geometry(asset: &MmdMythGeometry) -> Self {
        Self {
            scale: asset.scale,
            base_positions: asset.base_positions.clone(),
            scratch_positions: asset.base_positions.clone(),
            dirty_vertices: Vec::new(),
        }
    }

    /// Returns the MMD-to-Myth position scale factor used by this rig.
    #[inline]
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Evaluates active vertex morphs from `player` into `geometry`'s `"position"` attribute.
    pub fn sync_vertex_morphs(
        &mut self,
        model: &MmdModel,
        player: &MmdPlayer,
        geometry: &mut Geometry,
    ) {
        self.evaluate_morphed_positions(model, player);
        if let Some(attr) = geometry.get_attribute_mut("position") {
            attr.update_data(&self.scratch_positions);
        }
    }

    /// Evaluates active vertex morphs and updates a slice of submesh geometries sharing the same
    /// `"position"` buffer without duplicating the vertex payload.
    pub fn sync_vertex_morphs_shared(
        &mut self,
        model: &MmdModel,
        player: &MmdPlayer,
        geometries: &mut [Geometry],
    ) {
        let Some((first, rest)) = geometries.split_first_mut() else {
            return;
        };
        self.sync_vertex_morphs(model, player, first);
        if let Some(updated_attr) = first.get_attribute("position").cloned() {
            for geom in rest {
                geom.set_attribute("position", updated_attr.clone());
            }
        }
    }

    /// Copies converted right-handed skinning matrices from `player` into `out`.
    pub fn copy_myth_skinning_matrices(&self, player: &MmdPlayer, out: &mut [Mat4]) {
        for (dst, src) in out
            .iter_mut()
            .zip(player.runtime().skinning_matrices().iter())
        {
            let pmx_mat = Mat4::from_cols_array(&src.to_cols_array());
            *dst = pmx_skinning_matrix_to_myth(pmx_mat, self.scale);
        }
    }

    /// Uploads converted right-handed skinning matrices from `player` into `skeleton.joint_matrices`.
    pub fn sync_skeleton_matrices(&self, player: &MmdPlayer, skeleton: &mut Skeleton) {
        let src_matrices = player.runtime().skinning_matrices();
        let mut dst_matrices = skeleton.joint_matrices.write();
        let mut changed = false;
        for (dst, src) in dst_matrices.iter_mut().zip(src_matrices.iter()) {
            let pmx_mat = Mat4::from_cols_array(&src.to_cols_array());
            let myth_mat = pmx_skinning_matrix_to_myth(pmx_mat, self.scale);
            if bytemuck::bytes_of(dst) != bytemuck::bytes_of(&myth_mat) {
                *dst = myth_mat;
                changed = true;
            }
        }
        if !changed {
            dst_matrices.skip_sync();
        }
    }

    fn evaluate_morphed_positions(&mut self, model: &MmdModel, player: &MmdPlayer) {
        // Restore only the vertices touched on the previous frame instead of copying all vertices.
        for &idx in &self.dirty_vertices {
            if let (Some(dst), Some(&src)) = (
                self.scratch_positions.get_mut(idx),
                self.base_positions.get(idx),
            ) {
                *dst = src;
            }
        }
        self.dirty_vertices.clear();

        let weights = player.morph_weights();
        for (morph, &weight) in model.parsed().morphs.iter().zip(weights.iter()) {
            if weight.abs() <= 1e-6 || morph.vertex_offsets.is_empty() {
                continue;
            }
            for offset in &morph.vertex_offsets {
                let idx = offset.vertex_index as usize;
                if let Some(pos) = self.scratch_positions.get_mut(idx) {
                    let delta = pmx_position_to_myth(offset.position, self.scale);
                    pos[0] += delta[0] * weight;
                    pos[1] += delta[1] * weight;
                    pos[2] += delta[2] * weight;
                    self.dirty_vertices.push(idx);
                }
            }
        }
    }
}

/// Converts a PMX left-handed position to Myth right-handed coordinates scaled by `scale`.
#[inline]
#[must_use]
pub fn pmx_position_to_myth(pos: [f32; 3], scale: f32) -> [f32; 3] {
    [pos[0] * scale, pos[1] * scale, -pos[2] * scale]
}

/// Converts a PMX left-handed normal to a normalized Myth right-handed normal.
#[inline]
#[must_use]
pub fn pmx_normal_to_myth(normal: [f32; 3]) -> [f32; 3] {
    Vec3::new(normal[0], normal[1], -normal[2])
        .try_normalize()
        .unwrap_or(Vec3::Y)
        .to_array()
}

/// Converts a PMX left-handed skinning matrix to Myth right-handed space (`S * M * S^-1`).
#[inline]
#[must_use]
pub fn pmx_skinning_matrix_to_myth(m: Mat4, scale: f32) -> Mat4 {
    // S = diag(s, s, -s, 1): upper-left 3x3 negates Z row and Z column; translation scales by (s, s, -s).
    let mut cols = m.to_cols_array_2d();
    cols[0][2] = -cols[0][2];
    cols[1][2] = -cols[1][2];
    cols[2][0] = -cols[2][0];
    cols[2][1] = -cols[2][1];
    cols[3][0] *= scale;
    cols[3][1] *= scale;
    cols[3][2] = -cols[3][2] * scale;
    Mat4::from_cols_array_2d(&cols)
}

impl MmdModel {
    /// Converts this model into `myth_resources::Geometry`, submesh slices, and toon materials
    /// using right-handed coordinates scaled by [`MMD_TO_METERS`].
    ///
    /// # Errors
    /// Returns [`MmdError::InvalidGeometry`] if PMX vertex, index, or material group arrays are
    /// malformed or bone count exceeds `u16` joint index limits.
    pub fn to_myth_geometry(&self) -> Result<MmdMythGeometry, MmdError> {
        self.to_myth_geometry_with_scale(MMD_TO_METERS)
    }

    /// Converts this model into `myth_resources::Geometry`, submesh slices, and toon materials
    /// using right-handed coordinates scaled by `scale`.
    ///
    /// # Errors
    /// Returns [`MmdError::InvalidGeometry`] if `scale` is non-finite/non-positive, PMX geometry
    /// arrays are inconsistent, or bone count exceeds `u16` joint index limits.
    pub fn to_myth_geometry_with_scale(&self, scale: f32) -> Result<MmdMythGeometry, MmdError> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(MmdError::InvalidGeometry(
                "scale must be finite and positive".to_owned(),
            ));
        }

        let geom_src = &self.parsed().geometry;
        let vertex_count = validate_pmx_vertex_arrays(geom_src, self.bone_count())?;
        let positions = convert_positions(&geom_src.positions, vertex_count, scale);
        let normals = convert_normals(&geom_src.normals, vertex_count);
        let uvs = convert_uvs(&geom_src.uvs, vertex_count);
        let skinning = convert_skinning(
            &geom_src.skin_indices,
            &geom_src.skin_weights,
            vertex_count,
            self.bone_count(),
        )?;
        let indices = convert_indices(&geom_src.indices);
        let materials: Vec<MmdToonMaterial> = self
            .materials()
            .iter()
            .map(MmdToonMaterial::from_pmx_material)
            .collect();
        let submeshes = build_submeshes(geom_src, indices.len(), materials.len())?;

        let mut geometry = Geometry::new();
        geometry.set_attribute(
            "position",
            Attribute::new_planar(&positions, VertexFormat::Float32x3),
        );
        geometry.set_attribute(
            "normal",
            Attribute::new_planar(&normals, VertexFormat::Float32x3),
        );
        geometry.set_attribute("uv", Attribute::new_planar(&uvs, VertexFormat::Float32x2));
        geometry.set_attribute(
            "joints",
            Attribute::new_planar(&skinning.joints, VertexFormat::Uint16x4),
        );
        geometry.set_attribute(
            "weights",
            Attribute::new_planar(&skinning.weights, VertexFormat::Float32x4),
        );
        geometry.set_indices_u32(&indices);

        let vertex_morph_indices: Vec<usize> = self
            .parsed()
            .morphs
            .iter()
            .enumerate()
            .filter(|(_, m)| !m.vertex_offsets.is_empty())
            .map(|(i, _)| i)
            .collect();
        if !vertex_morph_indices.is_empty() && vertex_count > 0 {
            let target_count = u32::try_from(vertex_morph_indices.len()).map_err(|_| {
                MmdError::InvalidGeometry("vertex morph target count overflow".to_owned())
            })?;
            let vert_count_u32 = u32::try_from(vertex_count)
                .map_err(|_| MmdError::InvalidGeometry("vertex count exceeds u32".to_owned()))?;
            let total_floats = vertex_morph_indices
                .len()
                .checked_mul(vertex_count)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| {
                    MmdError::InvalidGeometry("GPU morph storage size overflow".to_owned())
                })?;
            let mut morph_positions = vec![0.0f32; total_floats];
            for (target_idx, &morph_idx) in vertex_morph_indices.iter().enumerate() {
                let target_base = target_idx * vertex_count * 3;
                for offset in &self.parsed().morphs[morph_idx].vertex_offsets {
                    let v = offset.vertex_index as usize;
                    if v < vertex_count {
                        let dst = target_base + v * 3;
                        let delta = pmx_position_to_myth(offset.position, scale);
                        morph_positions[dst] += delta[0];
                        morph_positions[dst + 1] += delta[1];
                        morph_positions[dst + 2] += delta[2];
                    }
                }
            }
            geometry
                .set_morph_storage_data(
                    target_count,
                    vert_count_u32,
                    Some(morph_positions),
                    None,
                    None,
                )
                .map_err(|msg| MmdError::InvalidGeometry(msg.to_owned()))?;
        }

        Ok(MmdMythGeometry {
            geometry,
            submeshes,
            materials,
            vertex_morph_indices,
            scale,
            base_positions: positions,
            indices,
        })
    }
}

fn validate_pmx_vertex_arrays(
    geom: &mmd_anim_format::pmx::PmxParsedGeometry,
    bone_count: usize,
) -> Result<usize, MmdError> {
    if bone_count > usize::from(u16::MAX) + 1 {
        return Err(MmdError::InvalidGeometry(format!(
            "bone count {bone_count} exceeds u16 joint index limit"
        )));
    }
    if !geom.positions.len().is_multiple_of(3) {
        return Err(MmdError::InvalidGeometry(
            "positions length is not a multiple of 3".to_owned(),
        ));
    }
    let vertex_count = geom.positions.len() / 3;
    if geom.normals.len() != vertex_count * 3 {
        return Err(MmdError::InvalidGeometry(
            "normals length does not match vertex count".to_owned(),
        ));
    }
    if geom.uvs.len() != vertex_count * 2 {
        return Err(MmdError::InvalidGeometry(
            "uvs length does not match vertex count".to_owned(),
        ));
    }
    if geom.skin_indices.len() != vertex_count * 4 || geom.skin_weights.len() != vertex_count * 4 {
        return Err(MmdError::InvalidGeometry(
            "skinning attribute length does not match vertex count".to_owned(),
        ));
    }
    if !geom.indices.len().is_multiple_of(3) {
        return Err(MmdError::InvalidGeometry(
            "indices length is not a multiple of 3".to_owned(),
        ));
    }
    Ok(vertex_count)
}

fn convert_positions(raw: &[f32], vertex_count: usize, scale: f32) -> Vec<[f32; 3]> {
    let mut out = Vec::with_capacity(vertex_count);
    for &chunk in raw.as_chunks::<3>().0 {
        out.push(pmx_position_to_myth(chunk, scale));
    }
    out
}

fn convert_normals(raw: &[f32], vertex_count: usize) -> Vec<[f32; 3]> {
    let mut out = Vec::with_capacity(vertex_count);
    for &chunk in raw.as_chunks::<3>().0 {
        out.push(pmx_normal_to_myth(chunk));
    }
    out
}

fn convert_uvs(raw: &[f32], vertex_count: usize) -> Vec<[f32; 2]> {
    let mut out = Vec::with_capacity(vertex_count);
    for &chunk in raw.as_chunks::<2>().0 {
        out.push(chunk);
    }
    out
}

struct SkinningAttributes {
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
}

fn convert_skinning(
    raw_indices: &[u32],
    raw_weights: &[f32],
    vertex_count: usize,
    bone_count: usize,
) -> Result<SkinningAttributes, MmdError> {
    let max_bone = u32::try_from(bone_count.saturating_sub(1)).unwrap_or(0);
    let mut joints = Vec::with_capacity(vertex_count);
    let mut weights = Vec::with_capacity(vertex_count);

    for (idx_chunk, w_chunk) in raw_indices
        .as_chunks::<4>()
        .0
        .iter()
        .zip(raw_weights.as_chunks::<4>().0)
    {
        let mut j = [0u16; 4];
        for (dst, &src) in j.iter_mut().zip(idx_chunk.iter()) {
            let clamped = src.min(max_bone);
            *dst = u16::try_from(clamped).map_err(|_| {
                MmdError::InvalidGeometry(format!("joint index {clamped} overflows u16"))
            })?;
        }

        let mut w = [
            w_chunk[0].max(0.0),
            w_chunk[1].max(0.0),
            w_chunk[2].max(0.0),
            w_chunk[3].max(0.0),
        ];
        let sum = w[0] + w[1] + w[2] + w[3];
        if sum > 1e-6 {
            let inv = 1.0 / sum;
            for item in &mut w {
                *item *= inv;
            }
        } else {
            w = [1.0, 0.0, 0.0, 0.0];
        }

        joints.push(j);
        weights.push(w);
    }
    Ok(SkinningAttributes { joints, weights })
}

fn convert_indices(raw: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(raw.len());
    // Negating Z flips handedness; swap winding from PMX CW to Myth CCW.
    for &[i0, i1, i2] in raw.as_chunks::<3>().0 {
        out.push(i0);
        out.push(i2);
        out.push(i1);
    }
    out
}

fn build_submeshes(
    geom: &mmd_anim_format::pmx::PmxParsedGeometry,
    index_count: usize,
    material_count: usize,
) -> Result<Vec<MmdMythSubmesh>, MmdError> {
    let mut submeshes = Vec::with_capacity(geom.material_groups.len());
    for group in &geom.material_groups {
        let end = group
            .start
            .checked_add(group.count)
            .ok_or_else(|| MmdError::InvalidGeometry("material group range overflow".to_owned()))?;
        if end > index_count {
            return Err(MmdError::InvalidGeometry(format!(
                "material group range {}..{} exceeds index count {index_count}",
                group.start, end
            )));
        }
        if group.material_index >= material_count {
            return Err(MmdError::InvalidGeometry(format!(
                "material index {} out of bounds ({material_count})",
                group.material_index
            )));
        }
        let start_u32 = u32::try_from(group.start)
            .map_err(|_| MmdError::InvalidGeometry("submesh start overflows u32".to_owned()))?;
        let end_u32 = u32::try_from(end)
            .map_err(|_| MmdError::InvalidGeometry("submesh end overflows u32".to_owned()))?;
        submeshes.push(MmdMythSubmesh {
            material_index: group.material_index,
            index_range: start_u32..end_u32,
        });
    }
    Ok(submeshes)
}
