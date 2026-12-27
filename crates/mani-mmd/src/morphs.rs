use std::collections::HashMap;

use glam::{Quat, Vec3};
use mani_anim::{MorphState, Pose, safe_normalize_quat};
use mani_core::StaticVertex;

use crate::ik::scale_rotation;
use crate::pmx::MmdMaterial;

/// Maximum nesting depth when expanding PMX group or flip morphs.
pub const MAX_GROUP_DEPTH: usize = 8;

const WEIGHT_EPSILON: f32 = 1e-6;
const UV_CHANNEL_COUNT: u8 = 5;
const ALL_UV_CHANNELS_MASK: u8 = (1u8 << UV_CHANNEL_COUNT) - 1;

/// Blending operation for an MMD material morph offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MmdMaterialMorphOp {
    Multiply,
    Add,
}

/// Per-material modulation entry inside a PMX material morph.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MmdMaterialMorphOffset {
    /// Target material index, or `None` to affect all materials.
    pub material_index: Option<u32>,
    pub op: MmdMaterialMorphOp,
    pub diffuse: [f32; 4],
    pub specular: [f32; 3],
    pub specular_power: f32,
    pub ambient: [f32; 3],
    pub edge_color: [f32; 4],
    /// Dimensionless multiplier for [`MmdMaterialMorphOp::Multiply`], or meters for [`MmdMaterialMorphOp::Add`].
    pub edge_size: f32,
    pub tex_tint: [f32; 4],
    pub sphere_tint: [f32; 4],
    pub toon_tint: [f32; 4],
}

/// Bone offset entry inside a PMX bone morph, already converted to right-handed meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MmdBoneMorphOffset {
    pub bone_index: u32,
    pub translation: Vec3,
    pub rotation: Quat,
}

/// UV offset entry inside a PMX UV morph (channel 0 = primary UV, 1..=4 = additional UVs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MmdUvMorphOffset {
    pub vertex_index: u32,
    pub channel: u8,
    pub offset: [f32; 4],
}

/// Weighted reference to a child morph inside a PMX group or flip morph.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MmdGroupMorphOffset {
    pub morph_index: u32,
    pub weight: f32,
}

/// Payload for a single PMX morph entry.
#[derive(Debug, Clone, PartialEq)]
pub enum MmdMorphData {
    Vertex,
    Group(Vec<MmdGroupMorphOffset>),
    Flip(Vec<MmdGroupMorphOffset>),
    Bone(Vec<MmdBoneMorphOffset>),
    Material(Vec<MmdMaterialMorphOffset>),
    Uv(Vec<MmdUvMorphOffset>),
    Unsupported,
}

/// Single morph entry stored in [`MmdMorphTable`].
#[derive(Debug, Clone, PartialEq)]
pub struct MmdMorphEntry {
    pub name: String,
    pub panel: u8,
    /// Corresponding target index in `MorphTargetSet` when this morph drives vertex deltas.
    pub vertex_target_index: Option<u32>,
    pub data: MmdMorphData,
}

/// Parsed table of all PMX morphs (vertex, group, bone, material, UV).
#[derive(Debug, Clone, Default)]
pub struct MmdMorphTable {
    entries: Vec<MmdMorphEntry>,
    name_to_index: HashMap<String, usize>,
}

impl MmdMorphTable {
    /// Builds a morph table and name lookup index.
    #[must_use]
    pub fn new(entries: Vec<MmdMorphEntry>) -> Self {
        let mut name_to_index = HashMap::with_capacity(entries.len());
        for (index, entry) in entries.iter().enumerate() {
            name_to_index.entry(entry.name.clone()).or_insert(index);
        }
        Self {
            entries,
            name_to_index,
        }
    }

    #[inline]
    #[must_use]
    pub fn entries(&self) -> &[MmdMorphEntry] {
        &self.entries
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn find_morph(&self, name: &str) -> Option<usize> {
        self.name_to_index.get(name).copied()
    }

    #[inline]
    #[must_use]
    pub fn entry(&self, index: usize) -> Option<&MmdMorphEntry> {
        self.entries.get(index)
    }
}

/// Runtime evaluated material parameters including texture, sphere, and toon tint factors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MmdMaterialOverride {
    pub diffuse: [f32; 4],
    pub specular: [f32; 3],
    pub specular_power: f32,
    pub ambient: [f32; 3],
    pub edge_color: [f32; 4],
    pub edge_size_meters: f32,
    pub tex_tint: [f32; 4],
    pub tex_add_tint: [f32; 4],
    pub sphere_tint: [f32; 4],
    pub sphere_add_tint: [f32; 4],
    pub toon_tint: [f32; 4],
    pub toon_add_tint: [f32; 4],
}

impl MmdMaterialOverride {
    /// Initializes an unmodified runtime override from a base [`MmdMaterial`].
    #[must_use]
    pub fn from_material(mat: &MmdMaterial) -> Self {
        Self {
            diffuse: mat.diffuse,
            specular: mat.specular,
            specular_power: mat.specular_power,
            ambient: mat.ambient,
            edge_color: mat.edge_color,
            edge_size_meters: mat.edge_size_meters,
            tex_tint: [1.0, 1.0, 1.0, 1.0],
            tex_add_tint: [0.0, 0.0, 0.0, 0.0],
            sphere_tint: [1.0, 1.0, 1.0, 1.0],
            sphere_add_tint: [0.0, 0.0, 0.0, 0.0],
            toon_tint: [1.0, 1.0, 1.0, 1.0],
            toon_add_tint: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Reusable scratch-buffer evaluator for PMX group, flip, material, bone, UV, and vertex morphs.
#[derive(Debug, Clone)]
pub struct MmdMorphEvaluator {
    raw_weights: Vec<f32>,
    effective_weights: Vec<f32>,
    material_mul: Vec<MaterialAccum>,
    material_add: Vec<MaterialAccum>,
    weights_dirty: bool,
    materials_dirty: bool,
    uvs_dirty_mask: u8,
}

impl MmdMorphEvaluator {
    /// Pre-allocates weight buffers for `table`.
    #[must_use]
    pub fn new(table: &MmdMorphTable) -> Self {
        let count = table.len();
        Self {
            raw_weights: vec![0.0; count],
            effective_weights: vec![0.0; count],
            material_mul: Vec::new(),
            material_add: Vec::new(),
            weights_dirty: false,
            materials_dirty: false,
            uvs_dirty_mask: ALL_UV_CHANNELS_MASK,
        }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.raw_weights.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.raw_weights.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn raw_weights(&self) -> &[f32] {
        &self.raw_weights
    }

    #[inline]
    #[must_use]
    pub fn effective_weights(&self) -> &[f32] {
        &self.effective_weights
    }

    #[inline]
    #[must_use]
    pub fn is_weights_dirty(&self) -> bool {
        self.weights_dirty
    }

    #[inline]
    #[must_use]
    pub fn is_materials_dirty(&self) -> bool {
        self.materials_dirty
    }

    #[inline]
    pub fn clear_materials_dirty(&mut self) {
        self.materials_dirty = false;
    }

    #[inline]
    #[must_use]
    pub fn is_uvs_dirty(&self) -> bool {
        self.uvs_dirty_mask != 0
    }

    #[inline]
    pub fn clear_uvs_dirty(&mut self) {
        self.uvs_dirty_mask = 0;
    }

    /// Returns `true` if UV channel `channel` (`0..=4`) has pending morph changes.
    #[inline]
    #[must_use]
    pub fn is_uv_channel_dirty(&self, channel: u8) -> bool {
        if channel >= UV_CHANNEL_COUNT {
            return false;
        }
        (self.uvs_dirty_mask & (1u8 << channel)) != 0
    }

    /// Clears the dirty bit for UV channel `channel` (`0..=4`).
    #[inline]
    pub fn clear_uv_channel_dirty(&mut self, channel: u8) {
        if channel < UV_CHANNEL_COUNT {
            self.uvs_dirty_mask &= !(1u8 << channel);
        }
    }

    /// Copies sampled weights from a `mani_anim::MorphState` into `raw_weights`.
    pub fn sync_from_morph_state(&mut self, state: &MorphState) {
        let weights = state.weights();
        let count = self.raw_weights.len().min(weights.len());
        for (index, &weight) in weights[..count].iter().enumerate() {
            self.set_weight(index, weight);
        }
    }

    /// Sets the raw weight for morph `index`, marking dirty when the value changes.
    pub fn set_weight(&mut self, index: usize, weight: f32) -> bool {
        let Some(slot) = self.raw_weights.get_mut(index) else {
            return false;
        };
        let sanitized = if weight.is_finite() { weight } else { 0.0 };
        if (*slot - sanitized).abs() > WEIGHT_EPSILON {
            *slot = sanitized;
            self.weights_dirty = true;
        }
        true
    }

    /// Sets the raw weight for the morph named `name`, returning `false` if not found.
    pub fn set_weight_by_name(&mut self, table: &MmdMorphTable, name: &str, weight: f32) -> bool {
        let Some(index) = table.find_morph(name) else {
            return false;
        };
        self.set_weight(index, weight)
    }

    /// Resets all raw weights to zero, marking dirty if any weight was non-zero.
    pub fn reset(&mut self) {
        for slot in &mut self.raw_weights {
            if slot.abs() > WEIGHT_EPSILON {
                *slot = 0.0;
                self.weights_dirty = true;
            }
        }
    }

    /// Expands group and flip morphs into `effective_weights` without heap allocations.
    pub fn evaluate_groups(&mut self, table: &MmdMorphTable) {
        if !self.weights_dirty {
            return;
        }
        let count = self.raw_weights.len().min(table.len());
        let had_active_mat = has_active_material_morph(table, &self.effective_weights[..count]);
        let prev_uv_mask = active_uv_channel_mask(table, &self.effective_weights[..count]);
        self.effective_weights.fill(0.0);

        let mut ancestors = [0usize; MAX_GROUP_DEPTH];
        for index in 0..count {
            let weight = self.raw_weights[index];
            if weight.abs() <= WEIGHT_EPSILON {
                continue;
            }
            expand_morph_recursive(
                table,
                index,
                weight,
                0,
                &mut ancestors,
                &mut self.effective_weights,
            );
        }

        self.weights_dirty = false;
        if had_active_mat || has_active_material_morph(table, &self.effective_weights[..count]) {
            self.materials_dirty = true;
        }
        let next_uv_mask = active_uv_channel_mask(table, &self.effective_weights[..count]);
        self.uvs_dirty_mask |= prev_uv_mask | next_uv_mask;
    }

    /// Syncs expanded vertex morph weights into a `mani_anim::MorphState`.
    pub fn sync_vertex_morphs(&self, table: &MmdMorphTable, state: &mut MorphState) {
        let count = self.effective_weights.len().min(table.len());
        for index in 0..count {
            if let Some(target_idx) = table.entries[index].vertex_target_index {
                state.set_weight_checked(target_idx as usize, self.effective_weights[index]);
            }
        }
    }

    /// Applies expanded bone morph offsets directly onto `pose` local transforms.
    pub fn apply_bone_morphs(&self, table: &MmdMorphTable, pose: &mut Pose) {
        let count = self.effective_weights.len().min(table.len());
        let local = pose.local_transforms_mut();
        let bone_count = local.len();

        for index in 0..count {
            let weight = self.effective_weights[index];
            if weight.abs() <= WEIGHT_EPSILON {
                continue;
            }
            let MmdMorphData::Bone(offsets) = &table.entries[index].data else {
                continue;
            };
            for offset in offsets {
                let bone_idx = offset.bone_index as usize;
                if bone_idx >= bone_count {
                    continue;
                }
                local[bone_idx].position += offset.translation * weight;
                let scaled_rot = scale_rotation(offset.rotation, weight);
                local[bone_idx].rotation =
                    safe_normalize_quat(local[bone_idx].rotation * scaled_rot);
            }
        }
    }

    /// Applies expanded material morphs (multiply before add) onto a slice of [`MmdMaterial`].
    ///
    /// Returns `true` when materials were updated and clears the materials dirty flag.
    pub fn apply_material_morphs(
        &mut self,
        table: &MmdMorphTable,
        base_materials: &[MmdMaterial],
        out_materials: &mut [MmdMaterial],
    ) -> bool {
        if !self.materials_dirty {
            return false;
        }
        let mat_count = base_materials.len().min(out_materials.len());
        self.accumulate_material_morphs(table, mat_count);

        for mat_idx in 0..mat_count {
            let base = &base_materials[mat_idx];
            let mul = &self.material_mul[mat_idx];
            let add = &self.material_add[mat_idx];
            let dst = &mut out_materials[mat_idx];
            dst.diffuse = combine_rgba_clamped(base.diffuse, mul.diffuse, add.diffuse);
            dst.specular = combine_rgb_non_neg(base.specular, mul.specular, add.specular);
            dst.specular_power =
                (base.specular_power * mul.specular_power + add.specular_power).max(0.0);
            dst.ambient = combine_rgb_non_neg(base.ambient, mul.ambient, add.ambient);
            dst.edge_color = combine_rgba_clamped(base.edge_color, mul.edge_color, add.edge_color);
            dst.edge_size_meters = (base.edge_size_meters * mul.edge_size + add.edge_size).max(0.0);
        }
        self.materials_dirty = false;
        true
    }

    /// Applies expanded material morphs (multiply before add) onto [`MmdMaterialOverride`] slots.
    ///
    /// Returns `true` when overrides were updated and clears the materials dirty flag.
    pub fn apply_material_overrides(
        &mut self,
        table: &MmdMorphTable,
        base_materials: &[MmdMaterial],
        out_overrides: &mut [MmdMaterialOverride],
    ) -> bool {
        if !self.materials_dirty {
            return false;
        }
        let mat_count = base_materials.len().min(out_overrides.len());
        self.accumulate_material_morphs(table, mat_count);

        for mat_idx in 0..mat_count {
            let base = &base_materials[mat_idx];
            let mul = &self.material_mul[mat_idx];
            let add = &self.material_add[mat_idx];
            out_overrides[mat_idx] = MmdMaterialOverride {
                diffuse: combine_rgba_clamped(base.diffuse, mul.diffuse, add.diffuse),
                specular: combine_rgb_non_neg(base.specular, mul.specular, add.specular),
                specular_power: (base.specular_power * mul.specular_power + add.specular_power)
                    .max(0.0),
                ambient: combine_rgb_non_neg(base.ambient, mul.ambient, add.ambient),
                edge_color: combine_rgba_clamped(base.edge_color, mul.edge_color, add.edge_color),
                edge_size_meters: (base.edge_size_meters * mul.edge_size + add.edge_size).max(0.0),
                tex_tint: mul.tex_tint,
                tex_add_tint: add.tex_tint,
                sphere_tint: mul.sphere_tint,
                sphere_add_tint: add.sphere_tint,
                toon_tint: mul.toon_tint,
                toon_add_tint: add.toon_tint,
            };
        }
        self.materials_dirty = false;
        true
    }

    fn accumulate_material_morphs(&mut self, table: &MmdMorphTable, mat_count: usize) {
        self.material_mul
            .resize(mat_count, MaterialAccum::identity_mul());
        self.material_mul.fill(MaterialAccum::identity_mul());
        self.material_add
            .resize(mat_count, MaterialAccum::zero_add());
        self.material_add.fill(MaterialAccum::zero_add());

        let count = self.effective_weights.len().min(table.len());
        for index in 0..count {
            let weight = self.effective_weights[index];
            if weight.abs() <= WEIGHT_EPSILON {
                continue;
            }
            let MmdMorphData::Material(offsets) = &table.entries[index].data else {
                continue;
            };
            for offset in offsets {
                match (offset.material_index, offset.op) {
                    (Some(target), MmdMaterialMorphOp::Multiply) => {
                        if let Some(acc) = self.material_mul.get_mut(target as usize) {
                            acc.apply_mul(offset, weight);
                        }
                    }
                    (Some(target), MmdMaterialMorphOp::Add) => {
                        if let Some(acc) = self.material_add.get_mut(target as usize) {
                            acc.apply_add(offset, weight);
                        }
                    }
                    (None, MmdMaterialMorphOp::Multiply) => {
                        for acc in &mut self.material_mul {
                            acc.apply_mul(offset, weight);
                        }
                    }
                    (None, MmdMaterialMorphOp::Add) => {
                        for acc in &mut self.material_add {
                            acc.apply_add(offset, weight);
                        }
                    }
                }
            }
        }
    }

    /// Applies expanded UV morph offsets for `channel` onto `out_uvs` without allocations.
    pub fn apply_uv_morphs(
        &self,
        table: &MmdMorphTable,
        channel: u8,
        base_uvs: &[[f32; 4]],
        out_uvs: &mut [[f32; 4]],
    ) {
        let vertex_count = base_uvs.len().min(out_uvs.len());
        out_uvs[..vertex_count].copy_from_slice(&base_uvs[..vertex_count]);

        let count = self.effective_weights.len().min(table.len());
        for index in 0..count {
            let weight = self.effective_weights[index];
            if weight.abs() <= WEIGHT_EPSILON {
                continue;
            }
            let MmdMorphData::Uv(offsets) = &table.entries[index].data else {
                continue;
            };
            for offset in offsets {
                if offset.channel != channel {
                    continue;
                }
                let v_idx = offset.vertex_index as usize;
                if v_idx >= vertex_count {
                    continue;
                }
                for c in 0..4 {
                    out_uvs[v_idx][c] += offset.offset[c] * weight;
                }
            }
        }
    }

    /// Applies UV morph offsets for `channel` only when that channel is dirty, returning `true` if updated.
    pub fn apply_uv_morphs_if_dirty(
        &mut self,
        table: &MmdMorphTable,
        channel: u8,
        base_uvs: &[[f32; 4]],
        out_uvs: &mut [[f32; 4]],
    ) -> bool {
        if !self.is_uv_channel_dirty(channel) {
            return false;
        }
        self.apply_uv_morphs(table, channel, base_uvs, out_uvs);
        self.clear_uv_channel_dirty(channel);
        true
    }

    /// Applies channel-0 UV morph offsets directly onto `out_vertices[i].uv` when channel 0 is dirty.
    ///
    /// Preserves vertex positions, normals, and tangents already written into `out_vertices`.
    pub fn apply_uv_morphs_to_vertices(
        &mut self,
        table: &MmdMorphTable,
        base_vertices: &[StaticVertex],
        out_vertices: &mut [StaticVertex],
    ) -> bool {
        if !self.is_uv_channel_dirty(0) {
            return false;
        }
        let vertex_count = base_vertices.len().min(out_vertices.len());
        for i in 0..vertex_count {
            out_vertices[i].uv = base_vertices[i].uv;
        }

        let count = self.effective_weights.len().min(table.len());
        for index in 0..count {
            let weight = self.effective_weights[index];
            if weight.abs() <= WEIGHT_EPSILON {
                continue;
            }
            let MmdMorphData::Uv(offsets) = &table.entries[index].data else {
                continue;
            };
            for offset in offsets {
                if offset.channel != 0 {
                    continue;
                }
                let v_idx = offset.vertex_index as usize;
                if v_idx >= vertex_count {
                    continue;
                }
                out_vertices[v_idx].uv[0] += offset.offset[0] * weight;
                out_vertices[v_idx].uv[1] += offset.offset[1] * weight;
            }
        }

        self.clear_uv_channel_dirty(0);
        true
    }
}

fn has_active_material_morph(table: &MmdMorphTable, effective_weights: &[f32]) -> bool {
    for (index, &weight) in effective_weights.iter().enumerate() {
        if weight.abs() > WEIGHT_EPSILON
            && matches!(table.entries[index].data, MmdMorphData::Material(_))
        {
            return true;
        }
    }
    false
}

fn active_uv_channel_mask(table: &MmdMorphTable, effective_weights: &[f32]) -> u8 {
    let mut mask = 0u8;
    for (index, &weight) in effective_weights.iter().enumerate() {
        if weight.abs() <= WEIGHT_EPSILON {
            continue;
        }
        let MmdMorphData::Uv(offsets) = &table.entries[index].data else {
            continue;
        };
        for offset in offsets {
            if offset.channel < UV_CHANNEL_COUNT {
                mask |= 1u8 << offset.channel;
            }
        }
    }
    mask
}

fn flip_child_index(weight: f32, child_count: usize) -> usize {
    assert!(child_count > 0);
    let clamped = weight.clamp(0.0, 1.0);
    let scaled = clamped * (child_count as f32);
    let mut idx = 0usize;
    while idx + 1 < child_count && ((idx + 1) as f32) <= scaled {
        idx += 1;
    }
    idx
}

fn expand_morph_recursive(
    table: &MmdMorphTable,
    index: usize,
    weight: f32,
    depth: usize,
    ancestors: &mut [usize; MAX_GROUP_DEPTH],
    effective: &mut [f32],
) {
    if depth >= MAX_GROUP_DEPTH || index >= effective.len() || index >= table.len() {
        return;
    }
    if ancestors[..depth].contains(&index) {
        return;
    }
    ancestors[depth] = index;

    match &table.entries[index].data {
        MmdMorphData::Group(children) => {
            for child in children {
                let child_weight = weight * child.weight;
                if child_weight.abs() <= WEIGHT_EPSILON {
                    continue;
                }
                expand_morph_recursive(
                    table,
                    child.morph_index as usize,
                    child_weight,
                    depth + 1,
                    ancestors,
                    effective,
                );
            }
        }
        MmdMorphData::Flip(children) => {
            if children.is_empty() || weight <= WEIGHT_EPSILON {
                return;
            }
            let idx = flip_child_index(weight, children.len());
            let child = children[idx];
            if child.weight.abs() <= WEIGHT_EPSILON {
                return;
            }
            expand_morph_recursive(
                table,
                child.morph_index as usize,
                child.weight,
                depth + 1,
                ancestors,
                effective,
            );
        }
        MmdMorphData::Vertex
        | MmdMorphData::Bone(_)
        | MmdMorphData::Material(_)
        | MmdMorphData::Uv(_)
        | MmdMorphData::Unsupported => {
            effective[index] += weight;
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct MaterialAccum {
    diffuse: [f32; 4],
    specular: [f32; 3],
    specular_power: f32,
    ambient: [f32; 3],
    edge_color: [f32; 4],
    edge_size: f32,
    tex_tint: [f32; 4],
    sphere_tint: [f32; 4],
    toon_tint: [f32; 4],
}

impl MaterialAccum {
    const fn identity_mul() -> Self {
        Self {
            diffuse: [1.0; 4],
            specular: [1.0; 3],
            specular_power: 1.0,
            ambient: [1.0; 3],
            edge_color: [1.0; 4],
            edge_size: 1.0,
            tex_tint: [1.0; 4],
            sphere_tint: [1.0; 4],
            toon_tint: [1.0; 4],
        }
    }

    const fn zero_add() -> Self {
        Self {
            diffuse: [0.0; 4],
            specular: [0.0; 3],
            specular_power: 0.0,
            ambient: [0.0; 3],
            edge_color: [0.0; 4],
            edge_size: 0.0,
            tex_tint: [0.0; 4],
            sphere_tint: [0.0; 4],
            toon_tint: [0.0; 4],
        }
    }

    fn apply_mul(&mut self, offset: &MmdMaterialMorphOffset, weight: f32) {
        mul_arr4(&mut self.diffuse, offset.diffuse, weight);
        mul_arr3(&mut self.specular, offset.specular, weight);
        self.specular_power *= 1.0 + (offset.specular_power - 1.0) * weight;
        mul_arr3(&mut self.ambient, offset.ambient, weight);
        mul_arr4(&mut self.edge_color, offset.edge_color, weight);
        self.edge_size *= 1.0 + (offset.edge_size - 1.0) * weight;
        mul_arr4(&mut self.tex_tint, offset.tex_tint, weight);
        mul_arr4(&mut self.sphere_tint, offset.sphere_tint, weight);
        mul_arr4(&mut self.toon_tint, offset.toon_tint, weight);
    }

    fn apply_add(&mut self, offset: &MmdMaterialMorphOffset, weight: f32) {
        add_arr4(&mut self.diffuse, offset.diffuse, weight);
        add_arr3(&mut self.specular, offset.specular, weight);
        self.specular_power += offset.specular_power * weight;
        add_arr3(&mut self.ambient, offset.ambient, weight);
        add_arr4(&mut self.edge_color, offset.edge_color, weight);
        self.edge_size += offset.edge_size * weight;
        add_arr4(&mut self.tex_tint, offset.tex_tint, weight);
        add_arr4(&mut self.sphere_tint, offset.sphere_tint, weight);
        add_arr4(&mut self.toon_tint, offset.toon_tint, weight);
    }
}

#[inline]
fn mul_arr3(dst: &mut [f32; 3], factor: [f32; 3], weight: f32) {
    for i in 0..3 {
        dst[i] *= 1.0 + (factor[i] - 1.0) * weight;
    }
}

#[inline]
fn mul_arr4(dst: &mut [f32; 4], factor: [f32; 4], weight: f32) {
    for i in 0..4 {
        dst[i] *= 1.0 + (factor[i] - 1.0) * weight;
    }
}

#[inline]
fn add_arr3(dst: &mut [f32; 3], delta: [f32; 3], weight: f32) {
    for i in 0..3 {
        dst[i] += delta[i] * weight;
    }
}

#[inline]
fn add_arr4(dst: &mut [f32; 4], delta: [f32; 4], weight: f32) {
    for i in 0..4 {
        dst[i] += delta[i] * weight;
    }
}

#[inline]
fn combine_rgb_non_neg(base: [f32; 3], mul: [f32; 3], add: [f32; 3]) -> [f32; 3] {
    [
        (base[0] * mul[0] + add[0]).max(0.0),
        (base[1] * mul[1] + add[1]).max(0.0),
        (base[2] * mul[2] + add[2]).max(0.0),
    ]
}

#[inline]
fn combine_rgba_clamped(base: [f32; 4], mul: [f32; 4], add: [f32; 4]) -> [f32; 4] {
    [
        (base[0] * mul[0] + add[0]).max(0.0),
        (base[1] * mul[1] + add[1]).max(0.0),
        (base[2] * mul[2] + add[2]).max(0.0),
        (base[3] * mul[3] + add[3]).clamp(0.0, 1.0),
    ]
}

#[cfg(test)]
mod tests {
    use crate::pmx::MmdSphereMode;

    use super::*;

    fn test_material() -> MmdMaterial {
        MmdMaterial {
            name: "body".to_owned(),
            diffuse: [0.8, 0.4, 0.2, 1.0],
            specular: [0.5, 0.5, 0.5],
            specular_power: 10.0,
            ambient: [0.2, 0.2, 0.2],
            double_sided: false,
            cast_shadow: true,
            receive_shadow: true,
            draw_edge: true,
            edge_color: [0.0, 0.0, 0.0, 1.0],
            edge_size_meters: 0.01,
            albedo_texture: None,
            sphere_texture: None,
            sphere_mode: MmdSphereMode::None,
            toon_texture: None,
            shared_toon_index: None,
        }
    }

    #[test]
    fn group_morph_expands_with_bounded_depth_and_applies_multiply_before_add() {
        // Entry 0: Add (+0.1 to diffuse R)
        // Entry 1: Multiply (0.5 on diffuse R) - placed AFTER Add to prove order independence.
        // Entry 2: Group referencing 0 (1.0) and 1 (1.0)
        // Entry 3: Self-referencing cyclic group to verify MAX_GROUP_DEPTH bounds recursion.
        let add_offset = MmdMaterialMorphOffset {
            material_index: None,
            op: MmdMaterialMorphOp::Add,
            diffuse: [0.1, 0.0, 0.0, 0.0],
            specular: [0.0; 3],
            specular_power: 0.0,
            ambient: [0.0; 3],
            edge_color: [0.0; 4],
            edge_size: 0.0,
            tex_tint: [0.0; 4],
            sphere_tint: [0.0; 4],
            toon_tint: [0.0; 4],
        };
        let mul_offset = MmdMaterialMorphOffset {
            material_index: Some(0),
            op: MmdMaterialMorphOp::Multiply,
            diffuse: [0.5, 1.0, 1.0, 1.0],
            specular: [1.0; 3],
            specular_power: 1.0,
            ambient: [1.0; 3],
            edge_color: [1.0; 4],
            edge_size: 1.0,
            tex_tint: [1.0; 4],
            sphere_tint: [1.0; 4],
            toon_tint: [1.0; 4],
        };

        let table = MmdMorphTable::new(vec![
            MmdMorphEntry {
                name: "add_red".to_owned(),
                panel: 0,
                vertex_target_index: None,
                data: MmdMorphData::Material(vec![add_offset]),
            },
            MmdMorphEntry {
                name: "half_red".to_owned(),
                panel: 0,
                vertex_target_index: None,
                data: MmdMorphData::Material(vec![mul_offset]),
            },
            MmdMorphEntry {
                name: "combo".to_owned(),
                panel: 0,
                vertex_target_index: None,
                data: MmdMorphData::Group(vec![
                    MmdGroupMorphOffset {
                        morph_index: 0,
                        weight: 1.0,
                    },
                    MmdGroupMorphOffset {
                        morph_index: 1,
                        weight: 1.0,
                    },
                ]),
            },
            MmdMorphEntry {
                name: "cycle".to_owned(),
                panel: 0,
                vertex_target_index: None,
                data: MmdMorphData::Group(vec![MmdGroupMorphOffset {
                    morph_index: 3,
                    weight: 1.0,
                }]),
            },
        ]);

        let mut eval = MmdMorphEvaluator::new(&table);
        assert!(eval.set_weight_by_name(&table, "combo", 1.0));
        assert!(eval.set_weight_by_name(&table, "cycle", 1.0));
        eval.evaluate_groups(&table);
        assert!(eval.is_materials_dirty());

        let base = vec![test_material()];
        let mut out = base.clone();
        assert!(eval.apply_material_morphs(&table, &base, &mut out));
        assert!(!eval.is_materials_dirty());
        // Calling again with no weight changes must be a no-op.
        assert!(!eval.apply_material_morphs(&table, &base, &mut out));

        // Multiply before add: 0.8 * 0.5 + 0.1 = 0.5 (not (0.8 + 0.1) * 0.5 = 0.45).
        assert!((out[0].diffuse[0] - 0.5).abs() < 1e-6);
        assert!((out[0].diffuse[1] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn group_morph_syncs_vertex_state_and_applies_bone_morph_to_pose() {
        use mani_anim::{Bone, Skeleton};
        use mani_core::Transform;

        let skeleton = Skeleton::new(vec![Bone {
            name: "head".to_owned(),
            parent: None,
            rest_local: Transform::IDENTITY,
            inverse_bind: glam::Mat4::IDENTITY,
        }]);
        let mut pose = Pose::from_skeleton(&skeleton);
        let mut morph_state = MorphState::new(3);

        let table = MmdMorphTable::new(vec![
            MmdMorphEntry {
                name: "smile".to_owned(),
                panel: 1,
                vertex_target_index: Some(0),
                data: MmdMorphData::Vertex,
            },
            MmdMorphEntry {
                name: "nod".to_owned(),
                panel: 1,
                vertex_target_index: None,
                data: MmdMorphData::Bone(vec![MmdBoneMorphOffset {
                    bone_index: 0,
                    translation: Vec3::new(0.0, 2.0, 0.0),
                    rotation: Quat::from_rotation_x(0.8),
                }]),
            },
            MmdMorphEntry {
                name: "happy_nod".to_owned(),
                panel: 1,
                vertex_target_index: None,
                data: MmdMorphData::Group(vec![
                    MmdGroupMorphOffset {
                        morph_index: 0,
                        weight: 0.6,
                    },
                    MmdGroupMorphOffset {
                        morph_index: 1,
                        weight: 0.5,
                    },
                ]),
            },
        ]);

        let mut eval = MmdMorphEvaluator::new(&table);
        eval.set_weight(2, 1.0);
        eval.evaluate_groups(&table);
        eval.sync_vertex_morphs(&table, &mut morph_state);
        eval.apply_bone_morphs(&table, &mut pose);

        assert!((morph_state.weight(0).unwrap_or(0.0) - 0.6).abs() < 1e-6);
        assert!((pose.local_transforms()[0].position - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-5);
        let (axis, angle) = pose.local_transforms()[0].rotation.to_axis_angle();
        assert!((axis.x * angle - 0.4).abs() < 1e-5);
    }

    #[test]
    fn uv_morphs_dirty_flag_tracks_activation_and_reset() {
        let table = MmdMorphTable::new(vec![
            MmdMorphEntry {
                name: "vertex_only".to_owned(),
                panel: 0,
                vertex_target_index: Some(0),
                data: MmdMorphData::Vertex,
            },
            MmdMorphEntry {
                name: "scroll_u".to_owned(),
                panel: 0,
                vertex_target_index: None,
                data: MmdMorphData::Uv(vec![MmdUvMorphOffset {
                    vertex_index: 0,
                    channel: 0,
                    offset: [0.5, 0.0, 0.0, 0.0],
                }]),
            },
        ]);

        let base = vec![[0.25, 0.5, 0.0, 0.0]];
        let mut out = vec![[0.0; 4]];
        let mut eval = MmdMorphEvaluator::new(&table);

        // First call initializes out_uvs and clears uvs_dirty.
        assert!(eval.apply_uv_morphs_if_dirty(&table, 0, &base, &mut out));
        assert_eq!(out[0][0], 0.25);
        assert!(!eval.apply_uv_morphs_if_dirty(&table, 0, &base, &mut out));

        // Changing a non-UV morph keeps uvs_dirty false.
        eval.set_weight(0, 1.0);
        eval.evaluate_groups(&table);
        assert!(!eval.apply_uv_morphs_if_dirty(&table, 0, &base, &mut out));

        // Activating a UV morph marks dirty and applies offset.
        eval.set_weight(1, 0.5);
        eval.evaluate_groups(&table);
        assert!(eval.apply_uv_morphs_if_dirty(&table, 0, &base, &mut out));
        assert!((out[0][0] - 0.5).abs() < 1e-6);

        // Resetting back to zero marks dirty again so out_uvs returns to base.
        eval.set_weight(1, 0.0);
        eval.evaluate_groups(&table);
        assert!(eval.apply_uv_morphs_if_dirty(&table, 0, &base, &mut out));
        assert!((out[0][0] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn flip_morph_selects_single_child_and_cycle_does_not_inflate_siblings() {
        // 0: leaf A (vertex), 1: leaf B (vertex), 2: flip(0, 1)
        // 3: cyclic group referencing 0 (1.0) and 4 (1.0), 4: cyclic group referencing 3 (1.0)
        let table = MmdMorphTable::new(vec![
            MmdMorphEntry {
                name: "a".to_owned(),
                panel: 0,
                vertex_target_index: Some(0),
                data: MmdMorphData::Vertex,
            },
            MmdMorphEntry {
                name: "b".to_owned(),
                panel: 0,
                vertex_target_index: Some(1),
                data: MmdMorphData::Vertex,
            },
            MmdMorphEntry {
                name: "flip".to_owned(),
                panel: 0,
                vertex_target_index: None,
                data: MmdMorphData::Flip(vec![
                    MmdGroupMorphOffset {
                        morph_index: 0,
                        weight: 1.0,
                    },
                    MmdGroupMorphOffset {
                        morph_index: 1,
                        weight: 1.0,
                    },
                ]),
            },
            MmdMorphEntry {
                name: "cycle_a".to_owned(),
                panel: 0,
                vertex_target_index: None,
                data: MmdMorphData::Group(vec![
                    MmdGroupMorphOffset {
                        morph_index: 0,
                        weight: 1.0,
                    },
                    MmdGroupMorphOffset {
                        morph_index: 4,
                        weight: 1.0,
                    },
                ]),
            },
            MmdMorphEntry {
                name: "cycle_b".to_owned(),
                panel: 0,
                vertex_target_index: None,
                data: MmdMorphData::Group(vec![MmdGroupMorphOffset {
                    morph_index: 3,
                    weight: 1.0,
                }]),
            },
        ]);

        let mut eval = MmdMorphEvaluator::new(&table);
        eval.set_weight(2, 0.25);
        eval.evaluate_groups(&table);
        assert!((eval.effective_weights()[0] - 1.0).abs() < 1e-6);
        assert_eq!(eval.effective_weights()[1], 0.0);
        // Vertex-only morph changes must not mark materials dirty.
        assert!(!eval.is_materials_dirty());

        eval.set_weight(2, 0.75);
        eval.evaluate_groups(&table);
        assert_eq!(eval.effective_weights()[0], 0.0);
        assert!((eval.effective_weights()[1] - 1.0).abs() < 1e-6);

        // Cyclic group must visit sibling leaf A exactly once (weight 1.0, not repeated up to MAX_GROUP_DEPTH).
        eval.reset();
        eval.set_weight(3, 1.0);
        eval.evaluate_groups(&table);
        assert!((eval.effective_weights()[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn uv_channels_track_dirty_independently_and_apply_to_vertices() {
        use glam::{Vec2, Vec4};

        let table = MmdMorphTable::new(vec![
            MmdMorphEntry {
                name: "uv0".to_owned(),
                panel: 0,
                vertex_target_index: None,
                data: MmdMorphData::Uv(vec![MmdUvMorphOffset {
                    vertex_index: 0,
                    channel: 0,
                    offset: [0.25, -0.5, 0.0, 0.0],
                }]),
            },
            MmdMorphEntry {
                name: "uv1".to_owned(),
                panel: 0,
                vertex_target_index: None,
                data: MmdMorphData::Uv(vec![MmdUvMorphOffset {
                    vertex_index: 0,
                    channel: 1,
                    offset: [0.5, 0.0, 0.0, 0.0],
                }]),
            },
        ]);

        let mut eval = MmdMorphEvaluator::new(&table);
        eval.clear_uvs_dirty();
        assert!(!eval.is_uv_channel_dirty(0));
        assert!(!eval.is_uv_channel_dirty(1));

        eval.set_weight(0, 1.0);
        eval.evaluate_groups(&table);
        assert!(eval.is_uv_channel_dirty(0));
        assert!(!eval.is_uv_channel_dirty(1));

        let base_verts = vec![StaticVertex::new(
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::Y,
            Vec2::new(0.5, 0.75),
            Vec4::W,
        )];
        let mut out_verts = base_verts.clone();
        out_verts[0].position = [9.0, 9.0, 9.0];

        assert!(eval.apply_uv_morphs_to_vertices(&table, &base_verts, &mut out_verts));
        assert!(!eval.is_uv_channel_dirty(0));
        // Preserves morphed position while updating channel-0 UV.
        assert_eq!(out_verts[0].position, [9.0, 9.0, 9.0]);
        assert!((out_verts[0].uv[0] - 0.75).abs() < 1e-6);
        assert!((out_verts[0].uv[1] - 0.25).abs() < 1e-6);
    }
}
