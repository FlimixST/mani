use std::collections::HashMap;
use std::path::Path;

use glam::{Quat, Vec3};
use mani_anim::{
    AnimationClip, BoneTrack, Interpolation, KeyframeTrack, MorphState, MorphTargetSet, MorphTrack,
    Pose, Skeleton, safe_normalize_quat,
};
use rmmd::vmd::{FPS as VMD_FPS, VmdMotion};
use rmmd::vpd::VpdPose;

use crate::coords::{mmd_pos_to_rh, mmd_quat_to_rh};
use crate::error::MmdError;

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
        Some(target_set) => build_morph_tracks(motion, target_set),
        None => Vec::new(),
    };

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

fn build_bone_tracks(motion: &VmdMotion, skeleton: &Skeleton) -> Vec<BoneTrack> {
    let mut grouped: HashMap<u32, Vec<(u32, Vec3, Quat)>> = HashMap::new();

    for frame in &motion.bone_frames {
        let Some(bone_index) = skeleton.find_bone(&frame.bone_name) else {
            continue;
        };
        let Some(bone) = skeleton.bone(bone_index) else {
            continue;
        };
        let pos = bone.rest_local.position + mmd_pos_to_rh(frame.translation);
        let rot = safe_normalize_quat(bone.rest_local.rotation * mmd_quat_to_rh(frame.rotation));
        grouped
            .entry(bone_index)
            .or_default()
            .push((frame.frame, pos, rot));
    }

    let mut bone_ids: Vec<u32> = grouped.keys().copied().collect();
    bone_ids.sort_unstable();

    let mut tracks = Vec::with_capacity(bone_ids.len());
    for bone_index in bone_ids {
        let Some(mut keys) = grouped.remove(&bone_index) else {
            continue;
        };
        keys.sort_by_key(|&(frame_no, _, _)| frame_no);

        // Deduplicate identical frame numbers, keeping the last authored keyframe.
        let mut times = Vec::with_capacity(keys.len());
        let mut translations = Vec::with_capacity(keys.len());
        let mut rotations = Vec::with_capacity(keys.len());
        let mut last_frame: Option<u32> = None;

        for (frame_no, pos, rot) in keys {
            let time = (frame_no as f32) / VMD_FPS;
            if last_frame == Some(frame_no) {
                if let Some(slot) = translations.last_mut() {
                    *slot = pos;
                }
                if let Some(slot) = rotations.last_mut() {
                    *slot = rot;
                }
            } else {
                times.push(time);
                translations.push(pos);
                rotations.push(rot);
                last_frame = Some(frame_no);
            }
        }

        tracks.push(BoneTrack {
            bone_index,
            translation: Some(KeyframeTrack {
                times: times.clone(),
                values: translations,
                interpolation: Interpolation::Linear,
            }),
            rotation: Some(KeyframeTrack {
                times,
                values: rotations,
                interpolation: Interpolation::Linear,
            }),
            scale: None,
        });
    }

    tracks
}

fn build_morph_tracks(motion: &VmdMotion, morphs: &MorphTargetSet) -> Vec<MorphTrack> {
    let mut grouped: HashMap<u32, Vec<(u32, f32)>> = HashMap::new();

    for frame in &motion.morph_frames {
        let Some(target_idx) = morphs.find_target(&frame.morph_name) else {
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
    use rmmd::vmd::{Bezier, BoneFrame, MorphFrame};
    use rmmd::vpd::BonePose;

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

        let mut pose = Pose::from_skeleton(&skeleton);
        clip.sample_pose(0.5, &skeleton, &mut pose);
        let sampled = pose.local_transforms()[0].position;
        let expected = Vec3::new(0.4, 1.0, 0.2);
        assert!((sampled - expected).length() < 1e-5);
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
