use std::collections::HashMap;

use glam::{Quat, Vec3};

use crate::anim::skeleton::{Skeleton, quat_scale_angle};
use crate::core::asset::{AlphaMode, Material};
use rmmd::MMD_TO_METERS;
use rmmd::pmx::{
    BoneMorphOffset, GroupMorphOffset, MaterialMorphOffset, MorphData as PmxMorphData, PmxModel,
};
use rmmd::vmd::{FPS as VMD_FPS, MorphFrame, VmdMotion};
use rmmd::vpd::VpdPose;

const MAX_GROUP_DEPTH: usize = 8;

#[derive(Clone, Debug)]
pub enum MorphDataOwned {
    Vertex,
    Uv,
    Group(Vec<GroupMorphOffset>),
    Flip(Vec<GroupMorphOffset>),
    Bone(Vec<BoneMorphOffset>),
    Material(Vec<MaterialMorphOffset>),
    Other,
}

#[derive(Clone, Debug)]
pub struct OwnedMorph {
    pub name_jp: String,
    pub name_en: String,
    pub data: MorphDataOwned,
}

#[derive(Clone, Debug)]
pub struct MorphTrack {
    pub morph_index: usize,
    pub frames: Vec<MorphFrame>,
}

pub struct VmdMorphClip {
    pub tracks: Vec<MorphTrack>,
}

impl VmdMorphClip {
    pub fn from_motions(state: &MorphState, motions: &[VmdMotion]) -> Self {
        let mut buckets: Vec<Vec<MorphFrame>> = vec![Vec::new(); state.morphs.len()];
        for motion in motions {
            for mf in &motion.morph_frames {
                if let Some(idx) = state.find_morph(&mf.morph_name) {
                    buckets[idx].push(mf.clone());
                }
            }
        }
        let mut tracks = Vec::new();
        for (idx, mut frames) in buckets.into_iter().enumerate() {
            if frames.is_empty() {
                continue;
            }
            frames.sort_by_key(|f| f.frame);
            tracks.push(MorphTrack {
                morph_index: idx,
                frames,
            });
        }
        Self { tracks }
    }
}

pub struct MorphState {
    pub morphs: Vec<OwnedMorph>,
    pub weights: Vec<f32>,
    pub effective_weights: Vec<f32>,
    last_vertex_weights: Vec<f32>,
    last_material_weights: Vec<f32>,
    groups_dirty: bool,
    name_map: HashMap<String, usize>,
}

impl MorphState {
    pub fn from_pmx(model: &PmxModel) -> Self {
        let count = model.morphs.len();
        let mut morphs = Vec::with_capacity(count);
        let mut name_map = HashMap::with_capacity(count * 2);

        for (i, m) in model.morphs.iter().enumerate() {
            let data = match &m.data {
                PmxMorphData::Vertex(_) => MorphDataOwned::Vertex,
                PmxMorphData::Uv(_) => MorphDataOwned::Uv,
                PmxMorphData::Group(v) => MorphDataOwned::Group(v.clone()),
                PmxMorphData::Flip(v) => MorphDataOwned::Flip(v.clone()),
                PmxMorphData::Bone(v) => MorphDataOwned::Bone(v.clone()),
                PmxMorphData::Material(v) => MorphDataOwned::Material(v.clone()),
                _ => MorphDataOwned::Other,
            };
            if !m.name_jp.is_empty() {
                name_map.entry(m.name_jp.clone()).or_insert(i);
            }
            if !m.name_en.is_empty() {
                name_map.entry(m.name_en.clone()).or_insert(i);
            }
            morphs.push(OwnedMorph {
                name_jp: m.name_jp.clone(),
                name_en: m.name_en.clone(),
                data,
            });
        }

        Self {
            morphs,
            weights: vec![0.0; count],
            effective_weights: vec![0.0; count],
            last_vertex_weights: vec![f32::NAN; count],
            last_material_weights: vec![f32::NAN; count],
            groups_dirty: true,
            name_map,
        }
    }

    pub fn find_morph(&self, name: &str) -> Option<usize> {
        self.name_map.get(name).copied()
    }

    pub fn clear_weights(&mut self) {
        self.weights.fill(0.0);
        self.groups_dirty = true;
    }

    pub fn set_weight(&mut self, index: usize, weight: f32) {
        if let Some(slot) = self.weights.get_mut(index) {
            *slot = weight;
            self.groups_dirty = true;
        }
    }

    pub fn set_weight_by_name(&mut self, name: &str, weight: f32) -> bool {
        if let Some(idx) = self.find_morph(name) {
            self.weights[idx] = weight;
            self.groups_dirty = true;
            true
        } else {
            false
        }
    }

    /// Returns `Some(&effective_weights)` when any vertex or UV morph weight changed since the last sync.
    pub fn sync_vertex_weights(&mut self) -> Option<&[f32]> {
        self.resolve_groups();
        let mut changed = false;
        for (i, morph) in self.morphs.iter().enumerate() {
            if matches!(morph.data, MorphDataOwned::Vertex | MorphDataOwned::Uv) {
                let w = self.effective_weights[i];
                if (w - self.last_vertex_weights[i]).abs() > 1e-6
                    || self.last_vertex_weights[i].is_nan()
                {
                    self.last_vertex_weights[i] = w;
                    changed = true;
                }
            }
        }
        if changed {
            Some(&self.effective_weights)
        } else {
            None
        }
    }

    pub fn apply_vmd(&mut self, clip: &VmdMorphClip, time_seconds: f32) {
        let frame_f = (time_seconds.max(0.0)) * VMD_FPS;
        for track in &clip.tracks {
            self.weights[track.morph_index] = sample_morph_track(&track.frames, frame_f);
        }
        self.groups_dirty = true;
    }

    pub fn apply_vpd(&mut self, pose: &VpdPose) {
        for mp in &pose.morphs {
            if let Some(idx) = self.find_morph(&mp.morph_name) {
                self.weights[idx] = mp.weight;
            }
        }
        self.groups_dirty = true;
    }

    pub fn resolve_groups(&mut self) {
        if !self.groups_dirty {
            return;
        }
        self.effective_weights.fill(0.0);
        for i in 0..self.morphs.len() {
            let w = self.weights[i];
            if w.abs() > 1e-6 {
                self.accumulate_morph(i, w, 0);
            }
        }
        self.groups_dirty = false;
    }

    fn accumulate_morph(&mut self, idx: usize, weight: f32, depth: usize) {
        if idx >= self.morphs.len() || depth >= MAX_GROUP_DEPTH {
            return;
        }
        match &self.morphs[idx].data {
            MorphDataOwned::Group(entries) => {
                let entries = entries.clone();
                for e in entries {
                    if e.morph_index >= 0 {
                        self.accumulate_morph(e.morph_index as usize, weight * e.weight, depth + 1);
                    }
                }
            }
            MorphDataOwned::Flip(entries) => {
                if !entries.is_empty() {
                    let chosen = ((weight.clamp(0.0, 1.0) * (entries.len() as f32)) as usize)
                        .min(entries.len() - 1);
                    let e = entries[chosen];
                    if e.morph_index >= 0 {
                        self.accumulate_morph(e.morph_index as usize, e.weight, depth + 1);
                    }
                }
            }
            _ => {
                self.effective_weights[idx] += weight;
            }
        }
    }

    pub fn apply_bone_morphs(&mut self, skel: &mut Skeleton) {
        self.resolve_groups();
        for (idx, morph) in self.morphs.iter().enumerate() {
            let w = self.effective_weights[idx];
            if w.abs() <= 1e-6 {
                continue;
            }
            if let MorphDataOwned::Bone(entries) = &morph.data {
                for e in entries {
                    if e.bone_index < 0 || (e.bone_index as usize) >= skel.bones.len() {
                        continue;
                    }
                    let b = &mut skel.bones[e.bone_index as usize];
                    b.local_pos += Vec3::new(
                        e.translation[0] * MMD_TO_METERS * w,
                        e.translation[1] * MMD_TO_METERS * w,
                        -e.translation[2] * MMD_TO_METERS * w,
                    );
                    let q = Quat::from_xyzw(
                        -e.rotation[0],
                        -e.rotation[1],
                        e.rotation[2],
                        e.rotation[3],
                    )
                    .normalize();
                    b.local_rot = (b.local_rot * quat_scale_angle(q, w)).normalize();
                }
            }
        }
    }

    /// Evaluates material morphs in PMX order (multiply pass before add pass).
    /// Returns `true` if any material morph weight changed since the previous call.
    pub fn apply_material_morphs(&mut self, base: &[Material], out: &mut [Material]) -> bool {
        self.resolve_groups();
        let mut changed = false;
        for (i, morph) in self.morphs.iter().enumerate() {
            if matches!(morph.data, MorphDataOwned::Material(_)) {
                let w = self.effective_weights[i];
                if (w - self.last_material_weights[i]).abs() > 1e-6
                    || self.last_material_weights[i].is_nan()
                {
                    self.last_material_weights[i] = w;
                    changed = true;
                }
            }
        }
        if !changed {
            return false;
        }

        for (dst, src) in out.iter_mut().zip(base.iter()) {
            dst.base_color = src.base_color;
            dst.specular_color = src.specular_color;
            dst.specular_power = src.specular_power;
            dst.ambient_color = src.ambient_color;
            dst.edge_color = src.edge_color;
            dst.edge_size = src.edge_size;
            dst.tex_mul_factor = src.tex_mul_factor;
            dst.tex_add_factor = src.tex_add_factor;
            dst.sphere_mul_factor = src.sphere_mul_factor;
            dst.sphere_add_factor = src.sphere_add_factor;
            dst.toon_mul_factor = src.toon_mul_factor;
            dst.toon_add_factor = src.toon_add_factor;
            dst.alpha_mode = src.alpha_mode;
            dst.draw_edge = src.draw_edge;
        }

        // PMX spec applies all multiplicative material morphs before additive ones.
        for pass_op in [0u8, 1u8] {
            for (idx, morph) in self.morphs.iter().enumerate() {
                let w = self.effective_weights[idx];
                if w.abs() <= 1e-6 {
                    continue;
                }
                if let MorphDataOwned::Material(entries) = &morph.data {
                    for e in entries {
                        let is_add = e.operation != 0;
                        if (pass_op == 0 && is_add) || (pass_op != 0 && !is_add) {
                            continue;
                        }
                        let range = if e.material_index < 0 {
                            0..out.len()
                        } else {
                            let mi = e.material_index as usize;
                            if mi >= out.len() {
                                continue;
                            }
                            mi..mi + 1
                        };
                        for m in &mut out[range] {
                            if !is_add {
                                for c in 0..4 {
                                    m.base_color[c] *= 1.0 + (e.diffuse[c] - 1.0) * w;
                                    m.edge_color[c] *= 1.0 + (e.edge_color[c] - 1.0) * w;
                                    m.tex_mul_factor[c] *= 1.0 + (e.texture_tint[c] - 1.0) * w;
                                    m.sphere_mul_factor[c] *= 1.0 + (e.sphere_tint[c] - 1.0) * w;
                                    m.toon_mul_factor[c] *= 1.0 + (e.toon_tint[c] - 1.0) * w;
                                }
                                for c in 0..3 {
                                    m.specular_color[c] *= 1.0 + (e.specular[c] - 1.0) * w;
                                    m.ambient_color[c] *= 1.0 + (e.ambient[c] - 1.0) * w;
                                }
                                m.specular_power *= 1.0 + (e.specular_power - 1.0) * w;
                                m.edge_size *= 1.0 + (e.edge_size - 1.0) * w;
                            } else {
                                for c in 0..4 {
                                    m.base_color[c] += e.diffuse[c] * w;
                                    m.edge_color[c] += e.edge_color[c] * w;
                                    m.tex_add_factor[c] += e.texture_tint[c] * w;
                                    m.sphere_add_factor[c] += e.sphere_tint[c] * w;
                                    m.toon_add_factor[c] += e.toon_tint[c] * w;
                                }
                                for c in 0..3 {
                                    m.specular_color[c] += e.specular[c] * w;
                                    m.ambient_color[c] += e.ambient[c] * w;
                                }
                                m.specular_power += e.specular_power * w;
                                m.edge_size += e.edge_size * MMD_TO_METERS * 0.02 * w;
                            }
                        }
                    }
                }
            }
        }

        for (dst, src) in out.iter_mut().zip(base.iter()) {
            dst.alpha_mode = if dst.base_color[3] < 0.995 {
                AlphaMode::Blend
            } else {
                src.alpha_mode
            };
            dst.draw_edge = src.draw_edge
                && dst.edge_size > 0.0
                && dst.base_color[3] >= 0.05
                && dst.edge_color[3] >= 0.05;
        }
        true
    }
}

fn sample_morph_track(frames: &[MorphFrame], frame_f: f32) -> f32 {
    if frames.is_empty() {
        return 0.0;
    }
    if frames.len() == 1 || frame_f <= frames[0].frame as f32 {
        return frames[0].weight;
    }
    let last = &frames[frames.len() - 1];
    if frame_f >= last.frame as f32 {
        return last.weight;
    }
    let hi = frames
        .partition_point(|f| (f.frame as f32) <= frame_f)
        .min(frames.len() - 1);
    let lo = hi.saturating_sub(1);
    let span = (frames[hi].frame as f32) - (frames[lo].frame as f32);
    let u = if span > 1e-5 {
        ((frame_f - frames[lo].frame as f32) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    frames[lo].weight + (frames[hi].weight - frames[lo].weight) * u
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_morphs_apply_multiply_before_add_and_track_dirty_state() {
        let mut state = MorphState {
            morphs: vec![
                OwnedMorph {
                    name_jp: "add".to_owned(),
                    name_en: String::new(),
                    data: MorphDataOwned::Material(vec![MaterialMorphOffset {
                        material_index: 0,
                        operation: 1,
                        diffuse: [0.5, 0.0, 0.0, 0.0],
                        specular: [0.0; 3],
                        specular_power: 0.0,
                        ambient: [0.0; 3],
                        edge_color: [0.0; 4],
                        edge_size: 0.0,
                        texture_tint: [0.0; 4],
                        sphere_tint: [0.0; 4],
                        toon_tint: [0.0; 4],
                    }]),
                },
                OwnedMorph {
                    name_jp: "mul".to_owned(),
                    name_en: String::new(),
                    data: MorphDataOwned::Material(vec![MaterialMorphOffset {
                        material_index: 0,
                        operation: 0,
                        diffuse: [0.5, 1.0, 1.0, 1.0],
                        specular: [1.0; 3],
                        specular_power: 1.0,
                        ambient: [1.0; 3],
                        edge_color: [1.0; 4],
                        edge_size: 1.0,
                        texture_tint: [1.0; 4],
                        sphere_tint: [1.0; 4],
                        toon_tint: [1.0; 4],
                    }]),
                },
            ],
            weights: vec![1.0, 1.0],
            effective_weights: vec![0.0, 0.0],
            last_vertex_weights: vec![f32::NAN; 2],
            last_material_weights: vec![f32::NAN; 2],
            groups_dirty: true,
            name_map: HashMap::new(),
        };

        let base = vec![Material {
            base_color: [1.0, 1.0, 1.0, 1.0],
            ..Default::default()
        }];
        let mut out = base.clone();

        assert!(state.apply_material_morphs(&base, &mut out));
        // Multiply (1.0 * 0.5 = 0.5) then add (+0.5 = 1.0), not (1.0 + 0.5) * 0.5 = 0.75.
        assert!((out[0].base_color[0] - 1.0).abs() < 1e-5);
        assert!(!state.apply_material_morphs(&base, &mut out));
    }

    #[test]
    fn quat_scale_angle_supports_negative_and_over_one_factors() {
        let q = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
        let doubled = quat_scale_angle(q, 2.0);
        let expected_double = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        assert!(doubled.dot(expected_double).abs() > 0.9999);

        let negated = quat_scale_angle(q, -1.0);
        let expected_neg = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_4);
        assert!(negated.dot(expected_neg).abs() > 0.9999);
    }
}
