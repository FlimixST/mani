use crate::clip::AnimationClip;
use crate::morph::MorphState;
use crate::skeleton::{Pose, Skeleton};

/// How clip time behaves once it reaches the end of a clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlaybackMode {
    #[default]
    Loop,
    Clamp,
}

/// How an animation layer combines with the base pose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LayerBlendMode {
    #[default]
    Override,
    Additive,
}

/// Secondary animation layer blended on top of the primary clip.
#[derive(Debug, Clone)]
pub struct AnimationLayer {
    pub clip_index: usize,
    pub time: f32,
    pub speed: f32,
    pub weight: f32,
    pub mode: PlaybackMode,
    pub blend_mode: LayerBlendMode,
    pub bone_mask: Option<Vec<f32>>,
}

impl AnimationLayer {
    #[must_use]
    pub fn new(clip_index: usize, weight: f32, blend_mode: LayerBlendMode) -> Self {
        Self {
            clip_index,
            time: 0.0,
            speed: 1.0,
            weight,
            mode: PlaybackMode::Loop,
            blend_mode,
            bone_mask: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CrossfadeState {
    from_clip: usize,
    from_time: f32,
    from_mode: PlaybackMode,
    elapsed: f32,
    duration: f32,
}

/// Stateful skeletal animation player with pre-allocated scratch pose buffers.
///
/// Supports single-clip playback, looping/clamping, smooth crossfade transitions,
/// and masked override or additive layers without per-frame heap allocations.
#[derive(Debug, Clone)]
pub struct AnimationPlayer {
    current_clip: Option<usize>,
    current_time: f32,
    mode: PlaybackMode,
    speed: f32,
    paused: bool,
    crossfade: Option<CrossfadeState>,
    layers: Vec<AnimationLayer>,
    scratch_from: Pose,
    scratch_layer: Pose,
}

impl AnimationPlayer {
    /// Creates a player with scratch buffers sized for `skeleton`.
    #[must_use]
    pub fn new(skeleton: &Skeleton) -> Self {
        Self {
            current_clip: None,
            current_time: 0.0,
            mode: PlaybackMode::Loop,
            speed: 1.0,
            paused: false,
            crossfade: None,
            layers: Vec::new(),
            scratch_from: Pose::from_skeleton(skeleton),
            scratch_layer: Pose::from_skeleton(skeleton),
        }
    }

    /// Starts playing `clip_index` immediately, cancelling any active crossfade.
    pub fn play(&mut self, clip_index: usize, mode: PlaybackMode) {
        self.current_clip = Some(clip_index);
        self.current_time = 0.0;
        self.mode = mode;
        self.crossfade = None;
    }

    /// Smoothly crossfades from the active clip into `clip_index` over `duration` seconds.
    pub fn blend_to(&mut self, clip_index: usize, mode: PlaybackMode, duration: f32) {
        if !duration.is_finite() || duration <= 0.0 {
            self.play(clip_index, mode);
            return;
        }
        let Some(prev_clip) = self.current_clip else {
            self.play(clip_index, mode);
            return;
        };
        if prev_clip == clip_index {
            self.mode = mode;
            return;
        }

        self.crossfade = Some(CrossfadeState {
            from_clip: prev_clip,
            from_time: self.current_time,
            from_mode: self.mode,
            elapsed: 0.0,
            duration,
        });
        self.current_clip = Some(clip_index);
        self.current_time = 0.0;
        self.mode = mode;
    }

    #[inline]
    pub fn set_speed(&mut self, speed: f32) {
        if speed.is_finite() {
            self.speed = speed;
        }
    }

    #[inline]
    #[must_use]
    pub fn speed(&self) -> f32 {
        self.speed
    }

    #[inline]
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    #[inline]
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    #[inline]
    #[must_use]
    pub fn current_clip(&self) -> Option<usize> {
        self.current_clip
    }

    #[inline]
    #[must_use]
    pub fn current_time(&self) -> f32 {
        self.current_time
    }

    #[inline]
    #[must_use]
    pub fn is_blending(&self) -> bool {
        self.crossfade.is_some()
    }

    pub fn add_layer(&mut self, layer: AnimationLayer) -> usize {
        let index = self.layers.len();
        self.layers.push(layer);
        index
    }

    #[inline]
    #[must_use]
    pub fn layers(&self) -> &[AnimationLayer] {
        &self.layers
    }

    #[inline]
    #[must_use]
    pub fn layers_mut(&mut self) -> &mut [AnimationLayer] {
        &mut self.layers
    }

    pub fn clear_layers(&mut self) {
        self.layers.clear();
    }

    /// Advances playback timers for the primary clip, active crossfade, and all layers.
    pub fn update(&mut self, dt: f32, clips: &[AnimationClip]) {
        if self.paused || !dt.is_finite() || dt == 0.0 {
            return;
        }
        let scaled_dt = dt * self.speed;

        if let Some(clip_idx) = self.current_clip
            && let Some(clip) = clips.get(clip_idx)
        {
            self.current_time =
                advance_time(self.current_time, scaled_dt, clip.duration, self.mode);
        }

        if let Some(mut fade) = self.crossfade {
            fade.elapsed += dt.abs();
            if fade.elapsed >= fade.duration {
                self.crossfade = None;
            } else {
                if let Some(from_clip) = clips.get(fade.from_clip) {
                    fade.from_time = advance_time(
                        fade.from_time,
                        scaled_dt,
                        from_clip.duration,
                        fade.from_mode,
                    );
                }
                self.crossfade = Some(fade);
            }
        }

        for layer in &mut self.layers {
            if let Some(clip) = clips.get(layer.clip_index) {
                let layer_dt = dt * layer.speed;
                layer.time = advance_time(layer.time, layer_dt, clip.duration, layer.mode);
            }
        }
    }

    /// Evaluates the current animation state into `out_pose` without heap allocations.
    pub fn evaluate(
        &mut self,
        clips: &[AnimationClip],
        skeleton: &Skeleton,
        out_pose: &mut Pose,
        mut morph_state: Option<&mut MorphState>,
    ) {
        match self.current_clip.and_then(|idx| clips.get(idx)) {
            Some(clip) => {
                clip.sample_pose(self.current_time, skeleton, out_pose);
                if let Some(ref mut morphs) = morph_state {
                    clip.sample_morphs(self.current_time, morphs);
                }
            }
            None => {
                out_pose.reset_to_rest(skeleton);
            }
        }

        if let Some(fade) = self.crossfade
            && let Some(from_clip) = clips.get(fade.from_clip)
        {
            from_clip.sample_pose(fade.from_time, skeleton, &mut self.scratch_from);
            let t = (fade.elapsed / fade.duration).clamp(0.0, 1.0);
            // Smoothstep easing avoids velocity pops at crossfade endpoints.
            let smooth = t * t * (3.0 - 2.0 * t);
            // Blend from `scratch_from` toward `out_pose` and write back to `out_pose`.
            blend_in_place(&self.scratch_from, out_pose, smooth);
        }

        for layer in &self.layers {
            if layer.weight <= 0.0 {
                continue;
            }
            let Some(clip) = clips.get(layer.clip_index) else {
                continue;
            };
            clip.sample_pose(layer.time, skeleton, &mut self.scratch_layer);
            let mask = layer.bone_mask.as_deref();
            match layer.blend_mode {
                LayerBlendMode::Override => {
                    Pose::apply_override(out_pose, &self.scratch_layer, layer.weight, mask);
                }
                LayerBlendMode::Additive => {
                    Pose::apply_additive(
                        out_pose,
                        &self.scratch_layer,
                        skeleton,
                        layer.weight,
                        mask,
                    );
                }
            }
            if let Some(ref mut morphs) = morph_state {
                clip.sample_morphs(layer.time, morphs);
            }
        }

        out_pose.compute_matrices(skeleton);
    }
}

fn blend_in_place(from: &Pose, target_and_out: &mut Pose, weight: f32) {
    let from_local = from.local_transforms();
    let dst_local = target_and_out.local_transforms_mut();
    let count = from_local.len().min(dst_local.len());
    let t = weight.clamp(0.0, 1.0);

    for i in 0..count {
        let a = from_local[i];
        let b = dst_local[i];
        dst_local[i].position = a.position.lerp(b.position, t);
        dst_local[i].rotation = crate::skeleton::safe_slerp(a.rotation, b.rotation, t);
        dst_local[i].scale = a.scale.lerp(b.scale, t);
    }
}

fn advance_time(time: f32, dt: f32, duration: f32, mode: PlaybackMode) -> f32 {
    if !duration.is_finite() || duration <= 0.0 {
        return 0.0;
    }
    let next = time + dt;
    match mode {
        PlaybackMode::Loop => next.rem_euclid(duration),
        PlaybackMode::Clamp => next.clamp(0.0, duration),
    }
}

#[cfg(test)]
mod tests {
    use glam::{Mat4, Vec3};
    use mani_core::Transform;

    use super::*;
    use crate::clip::{BoneTrack, Interpolation, KeyframeTrack};
    use crate::skeleton::Bone;

    fn test_skeleton() -> Skeleton {
        Skeleton::new(vec![
            Bone {
                name: "root".to_owned(),
                parent: None,
                rest_local: Transform::IDENTITY,
                inverse_bind: Mat4::IDENTITY,
            },
            Bone {
                name: "arm".to_owned(),
                parent: Some(0),
                rest_local: Transform::IDENTITY,
                inverse_bind: Mat4::IDENTITY,
            },
        ])
    }

    fn translation_clip(name: &str, bone_index: u32, start: Vec3, end: Vec3) -> AnimationClip {
        AnimationClip {
            name: name.to_owned(),
            duration: 1.0,
            bone_tracks: vec![BoneTrack {
                bone_index,
                translation: Some(KeyframeTrack {
                    times: vec![0.0, 1.0],
                    values: vec![start, end],
                    interpolation: Interpolation::Linear,
                }),
                rotation: None,
                scale: None,
            }],
            morph_tracks: Vec::new(),
        }
    }

    #[test]
    fn crossfade_blends_smoothly_and_reuses_pose_buffers() {
        let skeleton = test_skeleton();
        let clips = vec![
            translation_clip("idle", 0, Vec3::ZERO, Vec3::ZERO),
            translation_clip(
                "walk",
                0,
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::new(10.0, 0.0, 0.0),
            ),
        ];

        let mut pose = Pose::from_skeleton(&skeleton);
        let initial_ptr = pose.skin_matrices().as_ptr();

        let mut player = AnimationPlayer::new(&skeleton);
        player.play(0, PlaybackMode::Loop);
        player.blend_to(1, PlaybackMode::Loop, 1.0);
        player.update(0.5, &clips);
        assert!(player.is_blending());

        player.evaluate(&clips, &skeleton, &mut pose, None);
        // Smoothstep(0.5) == 0.5, so position should be halfway between 0 and 10.
        assert!((pose.local_transforms()[0].position.x - 5.0).abs() < 1e-4);
        // Buffer pointer unchanged confirms no reallocation during evaluation.
        assert_eq!(pose.skin_matrices().as_ptr(), initial_ptr);

        player.update(0.5, &clips);
        assert!(!player.is_blending());
        player.evaluate(&clips, &skeleton, &mut pose, None);
        assert!((pose.local_transforms()[0].position.x - 10.0).abs() < 1e-4);
    }

    #[test]
    fn masked_additive_layer_modifies_only_targeted_bone() {
        let skeleton = test_skeleton();
        let clips = vec![
            translation_clip(
                "base",
                0,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
            ),
            translation_clip(
                "wave",
                1,
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
            ),
        ];

        let mut pose = Pose::from_skeleton(&skeleton);
        let mut player = AnimationPlayer::new(&skeleton);
        player.play(0, PlaybackMode::Clamp);

        let mut layer = AnimationLayer::new(1, 0.5, LayerBlendMode::Additive);
        layer.bone_mask = Some(vec![0.0, 1.0]);
        player.add_layer(layer);

        player.evaluate(&clips, &skeleton, &mut pose, None);
        assert!((pose.local_transforms()[0].position.x - 1.0).abs() < 1e-5);
        assert!((pose.local_transforms()[1].position.y - 1.0).abs() < 1e-5);
    }
}
