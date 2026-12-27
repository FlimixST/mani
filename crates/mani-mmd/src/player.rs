use std::fmt;
use std::path::Path;
use std::sync::Arc;

use glam::Mat4;
use mmd_anim_format::{VpdParsedPose, parse_vpd_pose};
use mmd_anim_physics_bullet::{
    PmxBulletWorld, RuntimePhysicsBridgeExt, build_bullet_world_from_pmx,
};
use mmd_anim_runtime::{AnimationClip, BoneIndex, ClipFrameBounds, PhysicsMode, RuntimeInstance};

use crate::error::MmdError;
use crate::model::{MMD_TO_METERS, MmdMaterialOverride, MmdModel};

/// Standard MMD VMD keyframe rate in frames per second.
pub const MMD_FPS: f32 = 30.0;

/// VMD animation clip bound to a specific [`MmdModel`].
#[derive(Debug, Clone)]
pub struct MmdClip {
    inner: AnimationClip,
    visibility_keys: Vec<(f32, bool)>,
}

impl MmdClip {
    #[inline]
    #[must_use]
    pub(crate) fn from_runtime_clip(
        inner: AnimationClip,
        mut visibility_keys: Vec<(f32, bool)>,
    ) -> Self {
        visibility_keys.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self {
            inner,
            visibility_keys,
        }
    }

    /// Samples VMD model visibility at `frame` using step interpolation.
    ///
    /// Returns the last keyframe with `key_frame <= frame`, or `true` when no
    /// visibility keys exist, `frame` is before the first key, or `frame` is non-finite.
    #[inline]
    #[must_use]
    pub fn sample_visible(&self, frame: f32) -> bool {
        if self.visibility_keys.is_empty() || !frame.is_finite() {
            return true;
        }
        let idx = self
            .visibility_keys
            .partition_point(|&(key_frame, _)| key_frame <= frame);
        if idx == 0 {
            true
        } else {
            self.visibility_keys[idx - 1].1
        }
    }

    #[inline]
    #[must_use]
    pub fn as_runtime_clip(&self) -> &AnimationClip {
        &self.inner
    }

    #[inline]
    #[must_use]
    pub fn into_runtime_clip(self) -> AnimationClip {
        self.inner
    }

    /// Returns the earliest and latest authored frame numbers, or `None` if the clip is empty.
    #[inline]
    #[must_use]
    pub fn frame_bounds(&self) -> Option<ClipFrameBounds> {
        self.inner.frame_bounds()
    }

    /// Returns clip duration in seconds at [`MMD_FPS`] (30 fps).
    #[inline]
    #[must_use]
    pub fn duration_seconds(&self) -> f32 {
        self.inner
            .frame_bounds()
            .map_or(0.0, |bounds| bounds.end.max(0.0) / MMD_FPS)
    }

    #[inline]
    #[must_use]
    pub fn bone_track_count(&self) -> usize {
        self.inner.bone_track_count()
    }

    #[inline]
    #[must_use]
    pub fn morph_track_count(&self) -> usize {
        self.inner.morph_track_count()
    }
}

/// Parses a Shift-JIS VPD pose file from raw bytes.
///
/// # Errors
/// Returns [`MmdError::Import`] if the VPD syntax or header is invalid.
pub fn load_vpd_bytes(bytes: &[u8]) -> Result<VpdParsedPose, MmdError> {
    Ok(parse_vpd_pose(bytes)?)
}

/// Reads and parses a `.vpd` pose file from disk.
///
/// # Errors
/// Returns [`MmdError::Io`] on read failure or [`MmdError::Import`] on invalid VPD data.
pub fn load_vpd_file(path: impl AsRef<Path>) -> Result<VpdParsedPose, MmdError> {
    let bytes = std::fs::read(path)?;
    load_vpd_bytes(&bytes)
}

/// Per-instance MMD animation, IK, morph, and optional Bullet physics evaluator.
pub struct MmdPlayer {
    runtime: RuntimeInstance,
    physics: Option<PmxBulletWorld>,
}

impl fmt::Debug for MmdPlayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MmdPlayer")
            .field("bone_count", &self.runtime.model().bone_count())
            .field("morph_count", &self.runtime.model().morph_count())
            .field("physics_mode", &self.runtime.physics_mode())
            .field("has_physics", &self.physics.is_some())
            .finish()
    }
}

impl MmdPlayer {
    /// Creates a player initialized to the model's rest pose with physics disabled.
    #[must_use]
    pub fn new(model: &MmdModel) -> Self {
        let mut runtime = RuntimeInstance::new(Arc::clone(model.runtime_arena()));
        runtime.evaluate_rest_pose();
        Self {
            runtime,
            physics: None,
        }
    }

    /// Creates a player initialized to the rest pose with Bullet physics enabled in
    /// [`PhysicsMode::Live`].
    ///
    /// # Errors
    /// Returns [`MmdError::PhysicsBuild`] or [`MmdError::Bullet`] if Bullet world creation or
    /// initial settling fails.
    pub fn with_physics(model: &MmdModel) -> Result<Self, MmdError> {
        let mut runtime = RuntimeInstance::new(Arc::clone(model.runtime_arena()));
        runtime.evaluate_rest_pose();
        runtime.set_physics_mode(PhysicsMode::Live);

        let mut bullet = build_bullet_world_from_pmx(model.parsed())
            .map_err(|err| MmdError::PhysicsBuild(err.to_string()))?;
        bullet.reset_runtime_physics(&mut runtime)?;

        Ok(Self {
            runtime,
            physics: Some(bullet),
        })
    }

    #[inline]
    #[must_use]
    pub fn runtime(&self) -> &RuntimeInstance {
        &self.runtime
    }

    #[inline]
    pub fn runtime_mut(&mut self) -> &mut RuntimeInstance {
        &mut self.runtime
    }

    #[inline]
    #[must_use]
    pub fn physics(&self) -> Option<&PmxBulletWorld> {
        self.physics.as_ref()
    }

    #[inline]
    pub fn physics_mut(&mut self) -> Option<&mut PmxBulletWorld> {
        self.physics.as_mut()
    }

    #[inline]
    #[must_use]
    pub fn has_physics(&self) -> bool {
        self.physics.is_some()
    }

    #[inline]
    #[must_use]
    pub fn physics_mode(&self) -> PhysicsMode {
        self.runtime.physics_mode()
    }

    pub fn set_physics_mode(&mut self, mode: PhysicsMode) {
        self.runtime.set_physics_mode(mode);
    }

    /// Resets the skeleton to its rest pose, clears IK history, and settles Bullet physics if
    /// present.
    ///
    /// # Errors
    /// Returns [`MmdError::Bullet`] if Bullet reset fails.
    pub fn reset_pose(&mut self) -> Result<(), MmdError> {
        self.runtime.reset_ik_history();
        self.runtime.evaluate_rest_pose();
        self.reset_physics()
    }

    /// Resets and settles the Bullet physics world to match the current evaluated pose.
    ///
    /// # Errors
    /// Returns [`MmdError::Bullet`] if Bullet reset fails.
    pub fn reset_physics(&mut self) -> Result<(), MmdError> {
        if let Some(bullet) = &mut self.physics {
            bullet.reset_runtime_physics(&mut self.runtime)?;
        }
        Ok(())
    }

    /// Evaluates `clip` at `frame` and snaps/settles Bullet physics directly onto that pose
    /// with zero velocity so starting a clip, seeking, or looping never teleports colliders
    /// through cloth or hair.
    ///
    /// # Errors
    /// Returns [`MmdError::Bullet`] if Bullet reset fails.
    pub fn reset_to_clip_frame(&mut self, clip: &MmdClip, frame: f32) -> Result<(), MmdError> {
        self.runtime.reset_ik_history();
        if self.physics.is_some() && self.runtime.physics_mode().steps_backend() {
            self.runtime
                .evaluate_clip_frame_before_physics(clip.as_runtime_clip(), frame);
            self.reset_physics()?;
        } else {
            self.runtime
                .evaluate_clip_frame(clip.as_runtime_clip(), frame);
        }
        Ok(())
    }

    /// Evaluates `clip` at `frame` (30 fps MMD frames) and steps Bullet physics by `dt_seconds`
    /// when physics is attached and enabled.
    ///
    /// # Errors
    /// Returns [`MmdError::Bullet`] if Bullet stepping or transform readback fails.
    pub fn evaluate_frame(
        &mut self,
        clip: &MmdClip,
        frame: f32,
        dt_seconds: f32,
    ) -> Result<(), MmdError> {
        let should_step_physics =
            self.physics.is_some() && self.runtime.physics_mode().steps_backend();
        if should_step_physics {
            self.runtime
                .evaluate_clip_frame_before_physics(clip.as_runtime_clip(), frame);
            if let Some(bullet) = &mut self.physics {
                bullet.step_runtime_physics_with_runtime_clock(&mut self.runtime, dt_seconds)?;
            }
        } else {
            self.runtime
                .evaluate_clip_frame(clip.as_runtime_clip(), frame);
        }
        Ok(())
    }

    /// Applies a parsed VPD pose to matching bones, evaluates IK/append transforms, and resets
    /// Bullet physics if attached.
    ///
    /// # Errors
    /// Returns [`MmdError::Bullet`] if Bullet reset fails.
    pub fn apply_vpd(&mut self, model: &MmdModel, vpd: &VpdParsedPose) -> Result<(), MmdError> {
        self.runtime.reset_ik_history();
        self.runtime.pose_mut().reset_local_pose();
        for bone_pose in &vpd.bones {
            let Some(bone_index) = model.find_bone(&bone_pose.name) else {
                continue;
            };
            let pose = self.runtime.pose_mut();
            let mut translation = pose.local_position_offset(bone_index);
            translation.x = bone_pose.translation[0];
            translation.y = bone_pose.translation[1];
            translation.z = bone_pose.translation[2];
            pose.set_local_position_offset(bone_index, translation);

            let mut rotation = pose.local_rotation(bone_index);
            rotation.x = bone_pose.rotation[0];
            rotation.y = bone_pose.rotation[1];
            rotation.z = bone_pose.rotation[2];
            rotation.w = bone_pose.rotation[3];
            let normalized = if rotation.length_squared() > 1e-12 {
                rotation.normalize()
            } else {
                pose.local_rotation(bone_index)
            };
            pose.set_local_rotation(bone_index, normalized);
        }
        self.runtime.expand_morphs();
        self.runtime.evaluate_current_pose();
        self.reset_physics()
    }

    /// Copies evaluated skinning matrices into a caller-owned `glam::Mat4` slice without
    /// allocating.
    ///
    /// Converts across `glam` versions via column arrays because `mmd-anim-runtime` pins a newer
    /// `glam` release than the workspace.
    pub fn copy_skinning_matrices(&self, out: &mut [Mat4]) {
        for (dst, src) in out.iter_mut().zip(self.runtime.skinning_matrices().iter()) {
            *dst = Mat4::from_cols_array(&src.to_cols_array());
        }
    }

    /// Copies evaluated world matrices into a caller-owned `glam::Mat4` slice without allocating.
    pub fn copy_world_matrices(&self, out: &mut [Mat4]) {
        for (dst, src) in out.iter_mut().zip(self.runtime.world_matrices().iter()) {
            *dst = Mat4::from_cols_array(&src.to_cols_array());
        }
    }

    /// Returns the evaluated skinning matrix for `bone`, or `None` if out of bounds.
    #[must_use]
    pub fn skinning_matrix(&self, bone: BoneIndex) -> Option<Mat4> {
        self.runtime
            .skinning_matrices()
            .get(bone.as_usize())
            .map(|m| Mat4::from_cols_array(&m.to_cols_array()))
    }

    /// Returns the evaluated world matrix for `bone`, or `None` if out of bounds.
    #[must_use]
    pub fn world_matrix(&self, bone: BoneIndex) -> Option<Mat4> {
        self.runtime
            .world_matrices()
            .get(bone.as_usize())
            .map(|m| Mat4::from_cols_array(&m.to_cols_array()))
    }

    /// Returns the expanded morph weights for the current evaluated pose.
    #[inline]
    #[must_use]
    pub fn morph_weights(&self) -> &[f32] {
        self.runtime.morph_weights()
    }

    /// Applies active vertex morph offsets from `model` weighted by the current expanded morph
    /// weights onto `base_positions` (flat `[x, y, z, ...]` f32 coordinates) into `out_positions`.
    ///
    /// # Panics
    /// Panics if `base_positions.len() != out_positions.len()`.
    pub fn apply_vertex_morphs(
        &self,
        model: &MmdModel,
        base_positions: &[f32],
        out_positions: &mut [f32],
    ) {
        assert_eq!(base_positions.len(), out_positions.len());
        out_positions.copy_from_slice(base_positions);

        let weights = self.runtime.morph_weights();
        for (morph, &weight) in model.parsed().morphs.iter().zip(weights.iter()) {
            if weight.abs() <= 1e-6 || morph.vertex_offsets.is_empty() {
                continue;
            }
            for offset in &morph.vertex_offsets {
                let base = (offset.vertex_index as usize).saturating_mul(3);
                if let Some(xyz) = out_positions.get_mut(base..base + 3) {
                    xyz[0] += offset.position[0] * weight;
                    xyz[1] += offset.position[1] * weight;
                    xyz[2] += offset.position[2] * weight;
                }
            }
        }
    }

    /// Evaluates active PMX material morphs (multiply pass followed by add pass) into `out`.
    pub fn evaluate_material_morphs(&self, model: &MmdModel, out: &mut Vec<MmdMaterialOverride>) {
        let base_materials = model.materials();
        out.clear();
        out.extend(
            base_materials
                .iter()
                .map(MmdMaterialOverride::from_material),
        );

        let weights = self.runtime.morph_weights();
        let morphs = &model.parsed().morphs;

        // Pass 1: multiply material morphs (PMX operation == "multiply").
        for (morph, &weight) in morphs.iter().zip(weights.iter()) {
            if weight.abs() <= 1e-6 || morph.material_offsets.is_empty() {
                continue;
            }
            for offset in &morph.material_offsets {
                if offset.operation != "multiply" {
                    continue;
                }
                apply_material_morph_multiply(out, offset, weight);
            }
        }

        // Pass 2: additive material morphs (PMX operation == "add").
        for (morph, &weight) in morphs.iter().zip(weights.iter()) {
            if weight.abs() <= 1e-6 || morph.material_offsets.is_empty() {
                continue;
            }
            for offset in &morph.material_offsets {
                if offset.operation == "multiply" {
                    continue;
                }
                apply_material_morph_add(out, offset, weight);
            }
        }

        for ov in out.iter_mut() {
            ov.diffuse[3] = ov.diffuse[3].clamp(0.0, 1.0);
            ov.edge_color[3] = ov.edge_color[3].clamp(0.0, 1.0);
            ov.edge_size_meters = ov.edge_size_meters.max(0.0);
            ov.specular_power = ov.specular_power.max(0.0);
        }
    }
}

fn lerp_factor(offset: f32, weight: f32) -> f32 {
    1.0 + (offset - 1.0) * weight
}

fn apply_material_morph_multiply(
    out: &mut [MmdMaterialOverride],
    offset: &mmd_anim_format::pmx::PmxParsedMaterialMorphOffset,
    weight: f32,
) {
    let apply_one = |ov: &mut MmdMaterialOverride| {
        for i in 0..4 {
            ov.diffuse[i] *= lerp_factor(offset.diffuse[i], weight);
            ov.edge_color[i] *= lerp_factor(offset.edge_color[i], weight);
            ov.tex_tint[i] *= lerp_factor(offset.texture_factor[i], weight);
            ov.sphere_tint[i] *= lerp_factor(offset.sphere_texture_factor[i], weight);
            ov.toon_tint[i] *= lerp_factor(offset.toon_texture_factor[i], weight);
        }
        for i in 0..3 {
            ov.specular[i] *= lerp_factor(offset.specular[i], weight);
            ov.ambient[i] *= lerp_factor(offset.ambient[i], weight);
        }
        ov.specular_power *= lerp_factor(offset.specular_power, weight);
        ov.edge_size_meters *= lerp_factor(offset.edge_size, weight);
    };

    if offset.material_index < 0 {
        for ov in out.iter_mut() {
            apply_one(ov);
        }
    } else if let Ok(idx) = usize::try_from(offset.material_index)
        && let Some(ov) = out.get_mut(idx)
    {
        apply_one(ov);
    }
}

fn apply_material_morph_add(
    out: &mut [MmdMaterialOverride],
    offset: &mmd_anim_format::pmx::PmxParsedMaterialMorphOffset,
    weight: f32,
) {
    let edge_delta = offset.edge_size * MMD_TO_METERS * 0.02 * weight;
    let apply_one = |ov: &mut MmdMaterialOverride| {
        for i in 0..4 {
            ov.diffuse[i] += offset.diffuse[i] * weight;
            ov.edge_color[i] += offset.edge_color[i] * weight;
            ov.tex_add_tint[i] += offset.texture_factor[i] * weight;
            ov.sphere_add_tint[i] += offset.sphere_texture_factor[i] * weight;
            ov.toon_add_tint[i] += offset.toon_texture_factor[i] * weight;
        }
        for i in 0..3 {
            ov.specular[i] += offset.specular[i] * weight;
            ov.ambient[i] += offset.ambient[i] * weight;
        }
        ov.specular_power += offset.specular_power * weight;
        ov.edge_size_meters += edge_delta;
    };

    if offset.material_index < 0 {
        for ov in out.iter_mut() {
            apply_one(ov);
        }
    } else if let Ok(idx) = usize::try_from(offset.material_index)
        && let Some(ov) = out.get_mut(idx)
    {
        apply_one(ov);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_visible_step_interpolates_sorted_and_duplicate_keys() {
        let empty = MmdClip::from_runtime_clip(AnimationClip::new(Vec::new()), vec![]);
        assert!(empty.sample_visible(0.0));
        assert!(empty.sample_visible(120.0));

        // Unsorted keys with duplicate frame 30; last key at frame 30 must win.
        let clip = MmdClip::from_runtime_clip(
            AnimationClip::new(Vec::new()),
            vec![(60.0, true), (10.0, false), (30.0, true), (30.0, false)],
        );
        assert!(clip.sample_visible(0.0));
        assert!(clip.sample_visible(9.99));
        assert!(!clip.sample_visible(10.0));
        assert!(!clip.sample_visible(29.5));
        assert!(!clip.sample_visible(30.0));
        assert!(!clip.sample_visible(59.9));
        assert!(clip.sample_visible(60.0));
        assert!(clip.sample_visible(1000.0));
        assert!(clip.sample_visible(f32::NAN));
    }
}
