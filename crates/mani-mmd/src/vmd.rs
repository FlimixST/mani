use std::collections::HashMap;
use std::path::Path;

use glam::{Quat, Vec3};
use mani_anim::{
    AnimationClip, BoneTrack, CubicBezier2D, Interpolation, KeyframeTrack, MorphState,
    MorphTargetSet, MorphTrack, Pose, Skeleton, safe_normalize_quat,
};
use rmmd::vmd::{Bezier, FPS as VMD_FPS, VmdMotion};
use rmmd::vpd::VpdPose;

use crate::coords::{mmd_pos_to_rh, mmd_quat_to_rh};
use crate::error::MmdError;
use crate::ik::MmdRigSolver;
use crate::morphs::MmdMorphTable;

/// Single step-interpolated visibility and IK toggle keyframe extracted from VMD `show_ik_frames`.
#[derive(Debug, Clone, PartialEq)]
pub struct VmdShowIkKey {
    pub time: f32,
    pub visible: bool,
    /// `(bone_index, enabled)` pairs resolved against the target [`Skeleton`].
    pub ik_states: Vec<(u32, bool)>,
}

/// Time-ordered step track of VMD model visibility and per-bone IK enable states.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VmdShowIkTrack {
    keys: Vec<VmdShowIkKey>,
}

impl VmdShowIkTrack {
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn keys(&self) -> &[VmdShowIkKey] {
        &self.keys
    }

    /// Samples `(visible, ik_states)` at `time` using step interpolation.
    ///
    /// Returns `(true, &[])` when the track is empty or `time` precedes the first keyframe.
    #[must_use]
    pub fn sample(&self, time: f32) -> (bool, &[(u32, bool)]) {
        if self.keys.is_empty() || !time.is_finite() || time < self.keys[0].time {
            return (true, &[]);
        }
        let idx = self
            .keys
            .partition_point(|k| k.time <= time)
            .saturating_sub(1);
        let key = &self.keys[idx];
        (key.visible, &key.ik_states)
    }

    /// Applies sampled IK enable states at `time` to `solver` and returns model visibility.
    pub fn apply_to_solver(&self, time: f32, solver: &mut MmdRigSolver) -> bool {
        let (visible, ik_states) = self.sample(time);
        for &(bone_index, enabled) in ik_states {
            solver.set_ik_enabled_by_bone(bone_index as usize, enabled);
        }
        visible
    }
}

/// Extracts a step-interpolated [`VmdShowIkTrack`] from `motion` resolved against `skeleton`.
#[must_use]
pub fn extract_vmd_show_ik(motion: &VmdMotion, skeleton: &Skeleton) -> VmdShowIkTrack {
    if motion.show_ik_frames.is_empty() {
        return VmdShowIkTrack::default();
    }

    let mut ordered: Vec<&rmmd::vmd::ShowIkFrame> = motion.show_ik_frames.iter().collect();
    ordered.sort_by_key(|f| f.frame);

    let mut keys: Vec<VmdShowIkKey> = Vec::with_capacity(ordered.len());
    let mut last_frame: Option<u32> = None;

    for frame in ordered {
        let time = (frame.frame as f32) / VMD_FPS;
        let mut ik_states = Vec::with_capacity(frame.ik_states.len());
        for state in &frame.ik_states {
            if let Some(bone_index) = skeleton.find_bone(&state.bone_name) {
                ik_states.push((bone_index, state.enable));
            }
        }

        let key = VmdShowIkKey {
            time,
            visible: frame.show,
            ik_states,
        };
        if last_frame == Some(frame.frame) {
            if let Some(slot) = keys.last_mut() {
                *slot = key;
            }
        } else {
            keys.push(key);
            last_frame = Some(frame.frame);
        }
    }

    VmdShowIkTrack { keys }
}

/// Loads a VMD motion file from disk and converts it into a standard [`AnimationClip`].
///
/// # Errors
/// Returns [`MmdError::VmdLoad`] if the file cannot be read or parsed.
pub fn load_vmd_file(
    path: impl AsRef<Path>,
    skeleton: &Skeleton,
    morphs: Option<&MorphTargetSet>,
) -> Result<AnimationClip, MmdError> {
    let motion = rmmd::vmd::load_file(path)?;
    Ok(vmd_to_clip(&motion, skeleton, morphs))
}

/// Loads a VMD motion file from disk and maps morph tracks against all entries in `morph_table`.
///
/// # Errors
/// Returns [`MmdError::VmdLoad`] if the file cannot be read or parsed.
pub fn load_vmd_file_with_mmd_morphs(
    path: impl AsRef<Path>,
    skeleton: &Skeleton,
    morph_table: &MmdMorphTable,
) -> Result<AnimationClip, MmdError> {
    let motion = rmmd::vmd::load_file(path)?;
    Ok(vmd_to_clip_with_mmd_morphs(&motion, skeleton, morph_table))
}

/// Parses raw VMD bytes and converts them into a standard [`AnimationClip`].
///
/// # Errors
/// Returns [`MmdError::VmdParse`] if the buffer is not valid VMD data.
pub fn load_vmd_bytes(
    bytes: &[u8],
    skeleton: &Skeleton,
    morphs: Option<&MorphTargetSet>,
) -> Result<AnimationClip, MmdError> {
    let motion = rmmd::vmd::parse(bytes)?;
    Ok(vmd_to_clip(&motion, skeleton, morphs))
}

/// Parses raw VMD bytes and maps morph tracks against all entries in `morph_table`.
///
/// # Errors
/// Returns [`MmdError::VmdParse`] if the buffer is not valid VMD data.
pub fn load_vmd_bytes_with_mmd_morphs(
    bytes: &[u8],
    skeleton: &Skeleton,
    morph_table: &MmdMorphTable,
) -> Result<AnimationClip, MmdError> {
    let motion = rmmd::vmd::parse(bytes)?;
    Ok(vmd_to_clip_with_mmd_morphs(&motion, skeleton, morph_table))
}

/// Converts a parsed [`VmdMotion`] into a unified [`AnimationClip`] for `mani_anim::AnimationPlayer`.
///
/// Bone translations are converted from MMD deltas into local bone transforms by adding each
/// bone's rest local position. Unknown bones and morph names are skipped cleanly.
#[must_use]
pub fn vmd_to_clip(
    motion: &VmdMotion,
    skeleton: &Skeleton,
    morphs: Option<&MorphTargetSet>,
) -> AnimationClip {
    let bone_tracks = build_bone_tracks(motion, skeleton);
    let morph_tracks = match morphs {
        Some(target_set) => build_morph_tracks(motion, |name| target_set.find_target(name)),
        None => Vec::new(),
    };
    assemble_clip(motion, bone_tracks, morph_tracks)
}

/// Converts a parsed [`VmdMotion`] into an [`AnimationClip`] with morph tracks targeting all
/// indices in `morph_table` (Group, Flip, Vertex, Bone, Material, and UV morphs).
///
/// Pair with `MmdMorphEvaluator::sync_from_morph_state` so `AnimationPlayer` drives every
/// PMX morph category even when the model has zero vertex morphs.
#[must_use]
pub fn vmd_to_clip_with_mmd_morphs(
    motion: &VmdMotion,
    skeleton: &Skeleton,
    morph_table: &MmdMorphTable,
) -> AnimationClip {
    let bone_tracks = build_bone_tracks(motion, skeleton);
    let morph_tracks = build_morph_tracks(motion, |name| morph_table.find_morph(name));
    assemble_clip(motion, bone_tracks, morph_tracks)
}

fn assemble_clip(
    motion: &VmdMotion,
    bone_tracks: Vec<BoneTrack>,
    morph_tracks: Vec<MorphTrack>,
) -> AnimationClip {
    let mut duration = motion.duration_seconds().max(0.0);
    for track in &bone_tracks {
        if let Some(ref tr) = track.translation {
            duration = duration.max(tr.duration());
        }
        if let Some(ref rot) = track.rotation {
            duration = duration.max(rot.duration());
        }
    }
    for track in &morph_tracks {
        duration = duration.max(track.weights.duration());
    }

    AnimationClip {
        name: motion.model_name.clone(),
        duration,
        bone_tracks,
        morph_tracks,
    }
}

#[inline]
const fn to_bezier(b: Bezier) -> CubicBezier2D {
    CubicBezier2D::new(b.x1, b.y1, b.x2, b.y2)
}

struct BoneKey {
    frame: u32,
    pos: Vec3,
    rot: Quat,
    trans_curves: [CubicBezier2D; 3],
    rot_curve: CubicBezier2D,
}

fn build_bone_tracks(motion: &VmdMotion, skeleton: &Skeleton) -> Vec<BoneTrack> {
    let mut grouped: HashMap<u32, Vec<BoneKey>> = HashMap::new();

    for frame in &motion.bone_frames {
        let Some(bone_index) = skeleton.find_bone(&frame.bone_name) else {
            continue;
        };
        let Some(bone) = skeleton.bone(bone_index) else {
            continue;
        };
        let pos = bone.rest_local.position + mmd_pos_to_rh(frame.translation);
        let rot = safe_normalize_quat(bone.rest_local.rotation * mmd_quat_to_rh(frame.rotation));
        grouped.entry(bone_index).or_default().push(BoneKey {
            frame: frame.frame,
            pos,
            rot,
            trans_curves: [
                to_bezier(frame.interp_x),
                to_bezier(frame.interp_y),
                to_bezier(frame.interp_z),
            ],
            rot_curve: to_bezier(frame.interp_r),
        });
    }

    let mut bone_ids: Vec<u32> = grouped.keys().copied().collect();
    bone_ids.sort_unstable();

    let mut tracks = Vec::with_capacity(bone_ids.len());
    for bone_index in bone_ids {
        let Some(mut keys) = grouped.remove(&bone_index) else {
            continue;
        };
        keys.sort_by_key(|k| k.frame);

        // Deduplicate identical frame numbers, keeping the last authored keyframe.
        let mut times = Vec::with_capacity(keys.len());
        let mut translations = Vec::with_capacity(keys.len());
        let mut rotations = Vec::with_capacity(keys.len());
        let mut trans_curves = Vec::with_capacity(keys.len());
        let mut rot_curves = Vec::with_capacity(keys.len());
        let mut last_frame: Option<u32> = None;

        for key in keys {
            let time = (key.frame as f32) / VMD_FPS;
            if last_frame == Some(key.frame) {
                if let Some(slot) = translations.last_mut() {
                    *slot = key.pos;
                }
                if let Some(slot) = rotations.last_mut() {
                    *slot = key.rot;
                }
                if let Some(slot) = trans_curves.last_mut() {
                    *slot = key.trans_curves;
                }
                if let Some(slot) = rot_curves.last_mut() {
                    *slot = key.rot_curve;
                }
            } else {
                times.push(time);
                translations.push(key.pos);
                rotations.push(key.rot);
                trans_curves.push(key.trans_curves);
                rot_curves.push(key.rot_curve);
                last_frame = Some(key.frame);
            }
        }

        let trans_all_linear = times.len() <= 1
            || trans_curves
                .iter()
                .all(|c| c[0].is_linear() && c[1].is_linear() && c[2].is_linear());
        let rot_all_linear = times.len() <= 1 || rot_curves.iter().all(|c| c.is_linear());

        let trans_interp = if trans_all_linear {
            Interpolation::Linear
        } else {
            Interpolation::BezierVec3(trans_curves)
        };
        let rot_interp = if rot_all_linear {
            Interpolation::Linear
        } else {
            Interpolation::Bezier(rot_curves)
        };

        tracks.push(BoneTrack {
            bone_index,
            translation: Some(KeyframeTrack {
                times: times.clone(),
                values: translations,
                interpolation: trans_interp,
            }),
            rotation: Some(KeyframeTrack {
                times,
                values: rotations,
                interpolation: rot_interp,
            }),
            scale: None,
        });
    }

    tracks
}

fn build_morph_tracks(
    motion: &VmdMotion,
    find_target: impl Fn(&str) -> Option<usize>,
) -> Vec<MorphTrack> {
    let mut grouped: HashMap<u32, Vec<(u32, f32)>> = HashMap::new();

    for frame in &motion.morph_frames {
        let Some(target_idx) = find_target(&frame.morph_name) else {
            continue;
        };
        let Ok(target_u32) = u32::try_from(target_idx) else {
            continue;
        };
        let weight = if frame.weight.is_finite() {
            frame.weight
        } else {
            0.0
        };
        grouped
            .entry(target_u32)
            .or_default()
            .push((frame.frame, weight));
    }

    let mut target_ids: Vec<u32> = grouped.keys().copied().collect();
    target_ids.sort_unstable();

    let mut tracks = Vec::with_capacity(target_ids.len());
    for target_index in target_ids {
        let Some(mut keys) = grouped.remove(&target_index) else {
            continue;
        };
        keys.sort_by_key(|&(frame_no, _)| frame_no);

        let mut times = Vec::with_capacity(keys.len());
        let mut values = Vec::with_capacity(keys.len());
        let mut last_frame: Option<u32> = None;

        for (frame_no, weight) in keys {
            let time = (frame_no as f32) / VMD_FPS;
            if last_frame == Some(frame_no) {
                if let Some(slot) = values.last_mut() {
                    *slot = weight;
                }
            } else {
                times.push(time);
                values.push(weight);
                last_frame = Some(frame_no);
            }
        }

        tracks.push(MorphTrack {
            target_index,
            weights: KeyframeTrack {
                times,
                values,
                interpolation: Interpolation::Linear,
            },
        });
    }

    tracks
}

/// Loads a VPD pose file from disk and builds a [`Pose`] override for `skeleton`.
///
/// # Errors
/// Returns [`MmdError::VpdLoad`] if the file cannot be read or parsed.
pub fn load_vpd_file(path: impl AsRef<Path>, skeleton: &Skeleton) -> Result<Pose, MmdError> {
    let vpd = rmmd::vpd::load_file(path)?;
    Ok(vpd_to_pose(&vpd, skeleton))
}

/// Parses raw VPD bytes and builds a [`Pose`] override for `skeleton`.
///
/// # Errors
/// Returns [`MmdError::VpdParse`] if the buffer is not valid VPD data.
pub fn load_vpd_bytes(bytes: &[u8], skeleton: &Skeleton) -> Result<Pose, MmdError> {
    let vpd = rmmd::vpd::parse(bytes)?;
    Ok(vpd_to_pose(&vpd, skeleton))
}

/// Builds a new [`Pose`] from `skeleton`'s rest pose with all matching VPD bone overrides applied.
#[must_use]
pub fn vpd_to_pose(vpd: &VpdPose, skeleton: &Skeleton) -> Pose {
    let mut pose = Pose::from_skeleton(skeleton);
    apply_vpd_to_pose(vpd, skeleton, &mut pose);
    pose
}

/// Resets `pose` to rest, applies matching VPD bone overrides, and recomputes pose matrices.
pub fn apply_vpd_to_pose(vpd: &VpdPose, skeleton: &Skeleton, pose: &mut Pose) {
    pose.reset_to_rest(skeleton);
    let local = pose.local_transforms_mut();

    for entry in &vpd.bones {
        let Some(bone_id) = skeleton.find_bone(&entry.bone_name) else {
            continue;
        };
        let Some(bone) = skeleton.bone(bone_id) else {
            continue;
        };
        if let Some(dst) = local.get_mut(bone_id as usize) {
            dst.position = bone.rest_local.position + mmd_pos_to_rh(entry.translation);
            dst.rotation =
                safe_normalize_quat(bone.rest_local.rotation * mmd_quat_to_rh(entry.rotation));
        }
    }

    pose.compute_matrices(skeleton);
}

/// Writes all matching VPD morph weights into `state`.
pub fn apply_vpd_morphs(vpd: &VpdPose, morphs: &MorphTargetSet, state: &mut MorphState) {
    for entry in &vpd.morphs {
        if let Some(target_idx) = morphs.find_target(&entry.morph_name) {
            let _ = state.set_weight_checked(target_idx, entry.weight);
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::Mat4;
    use mani_anim::Bone;
    use mani_core::Transform;
    use rmmd::vmd::{BoneFrame, IkState, MorphFrame, ShowIkFrame};
    use rmmd::vpd::BonePose;

    use crate::morphs::{MmdMorphData, MmdMorphEntry, MmdMorphEvaluator};

    use super::*;

    fn test_skeleton() -> Skeleton {
        Skeleton::new(vec![Bone {
            name: "center".to_owned(),
            parent: None,
            rest_local: Transform::from_position(Vec3::new(0.0, 1.0, 0.0)),
            inverse_bind: Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)),
        }])
    }

    #[test]
    fn vmd_converts_into_playable_animation_clip() {
        let skeleton = test_skeleton();
        let linear = Bezier {
            x1: 20,
            y1: 20,
            x2: 107,
            y2: 107,
        };
        let motion = VmdMotion {
            model_name: "test".to_owned(),
            bone_frames: vec![
                BoneFrame {
                    bone_name: "center".to_owned(),
                    frame: 0,
                    translation: [0.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    interp_x: linear,
                    interp_y: linear,
                    interp_z: linear,
                    interp_r: linear,
                },
                BoneFrame {
                    bone_name: "center".to_owned(),
                    frame: 30,
                    translation: [10.0, 0.0, -5.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    interp_x: linear,
                    interp_y: linear,
                    interp_z: linear,
                    interp_r: linear,
                },
            ],
            morph_frames: vec![MorphFrame {
                morph_name: "unused".to_owned(),
                frame: 15,
                weight: 0.5,
            }],
            max_frame: 30,
            ..VmdMotion::default()
        };

        let clip = vmd_to_clip(&motion, &skeleton, None);
        assert_eq!(clip.bone_tracks.len(), 1);
        assert!((clip.duration - 1.0).abs() < 1e-5);
        assert_eq!(
            clip.bone_tracks[0]
                .translation
                .as_ref()
                .map(|t| &t.interpolation),
            Some(&Interpolation::Linear)
        );

        let mut pose = Pose::from_skeleton(&skeleton);
        clip.sample_pose(0.5, &skeleton, &mut pose);
        let sampled = pose.local_transforms()[0].position;
        let expected = Vec3::new(0.4, 1.0, 0.2);
        assert!((sampled - expected).length() < 1e-5);
    }

    #[test]
    fn vmd_populates_bezier_interpolation_and_mmd_morph_table_tracks() {
        let skeleton = test_skeleton();
        let linear = Bezier {
            x1: 20,
            y1: 20,
            x2: 107,
            y2: 107,
        };
        let ease_out = Bezier {
            x1: 0,
            y1: 127,
            x2: 64,
            y2: 127,
        };
        let motion = VmdMotion {
            model_name: "bezier_test".to_owned(),
            bone_frames: vec![
                BoneFrame {
                    bone_name: "center".to_owned(),
                    frame: 0,
                    translation: [0.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    interp_x: linear,
                    interp_y: linear,
                    interp_z: linear,
                    interp_r: linear,
                },
                BoneFrame {
                    bone_name: "center".to_owned(),
                    frame: 30,
                    translation: [12.5, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    interp_x: ease_out,
                    interp_y: linear,
                    interp_z: linear,
                    interp_r: ease_out,
                },
            ],
            morph_frames: vec![
                MorphFrame {
                    morph_name: "mat_fade".to_owned(),
                    frame: 0,
                    weight: 0.0,
                },
                MorphFrame {
                    morph_name: "mat_fade".to_owned(),
                    frame: 30,
                    weight: 1.0,
                },
            ],
            show_ik_frames: vec![
                ShowIkFrame {
                    frame: 0,
                    show: true,
                    ik_states: vec![IkState {
                        bone_name: "center".to_owned(),
                        enable: true,
                    }],
                },
                ShowIkFrame {
                    frame: 15,
                    show: false,
                    ik_states: vec![IkState {
                        bone_name: "center".to_owned(),
                        enable: false,
                    }],
                },
            ],
            max_frame: 30,
            ..VmdMotion::default()
        };

        let table = MmdMorphTable::new(vec![MmdMorphEntry {
            name: "mat_fade".to_owned(),
            panel: 0,
            vertex_target_index: None,
            data: MmdMorphData::Material(Vec::new()),
        }]);

        let clip = vmd_to_clip_with_mmd_morphs(&motion, &skeleton, &table);
        assert!(matches!(
            clip.bone_tracks[0]
                .translation
                .as_ref()
                .map(|t| &t.interpolation),
            Some(Interpolation::BezierVec3(_))
        ));
        assert!(matches!(
            clip.bone_tracks[0]
                .rotation
                .as_ref()
                .map(|t| &t.interpolation),
            Some(Interpolation::Bezier(_))
        ));

        let mut pose = Pose::from_skeleton(&skeleton);
        clip.sample_pose(0.5, &skeleton, &mut pose);
        // Ease-out curve must advance past linear midpoint (0.5 m) at t=0.5s.
        assert!(pose.local_transforms()[0].position.x > 0.7);

        let mut state = MorphState::new(table.len());
        clip.sample_morphs(0.5, &mut state);
        let mut eval = MmdMorphEvaluator::new(&table);
        eval.sync_from_morph_state(&state);
        eval.evaluate_groups(&table);
        assert!((eval.effective_weights()[0] - 0.5).abs() < 1e-5);

        let show_ik = extract_vmd_show_ik(&motion, &skeleton);
        assert_eq!(show_ik.sample(0.1), (true, &[(0, true)][..]));
        assert_eq!(show_ik.sample(0.6), (false, &[(0, false)][..]));
    }

    #[test]
    fn vpd_applies_pose_override_in_right_handed_meters() {
        let skeleton = test_skeleton();
        let vpd = VpdPose {
            parent_file: "model.pmx".to_owned(),
            bones: vec![BonePose {
                bone_name: "center".to_owned(),
                translation: [0.0, 12.5, -12.5],
                rotation: [0.0, 0.0, 0.0, 1.0],
            }],
            morphs: Vec::new(),
        };

        let pose = vpd_to_pose(&vpd, &skeleton);
        let pos = pose.local_transforms()[0].position;
        assert!((pos - Vec3::new(0.0, 2.0, 1.0)).length() < 1e-5);
    }
}
