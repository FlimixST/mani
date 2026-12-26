use glam::{Quat, Vec3};

use crate::morph::MorphState;
use crate::skeleton::{Pose, Skeleton, safe_normalize_quat, safe_slerp};

/// Interpolation mode between consecutive keyframes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolation {
    Step,
    #[default]
    Linear,
    CubicSpline,
}

/// Time-ordered keyframe channel for a single animated property.
///
/// For `Step` and `Linear`, `values.len() == times.len()`.
/// For `CubicSpline`, `values.len() == times.len() * 3`, stored as
/// `[in_tangent, value, out_tangent]` per keyframe.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyframeTrack<T> {
    pub times: Vec<f32>,
    pub values: Vec<T>,
    pub interpolation: Interpolation,
}

impl<T> KeyframeTrack<T> {
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.times.is_empty() || self.values.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn duration(&self) -> f32 {
        self.times.last().copied().unwrap_or(0.0).max(0.0)
    }
}

/// Animation track targeting a single bone's local TRS channels.
#[derive(Debug, Clone, PartialEq)]
pub struct BoneTrack {
    pub bone_index: u32,
    pub translation: Option<KeyframeTrack<Vec3>>,
    pub rotation: Option<KeyframeTrack<Quat>>,
    pub scale: Option<KeyframeTrack<Vec3>>,
}

/// Animation track targeting a single morph target weight.
#[derive(Debug, Clone, PartialEq)]
pub struct MorphTrack {
    pub target_index: u32,
    pub weights: KeyframeTrack<f32>,
}

/// Format-agnostic skeletal and morph animation clip.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    pub bone_tracks: Vec<BoneTrack>,
    pub morph_tracks: Vec<MorphTrack>,
}

impl AnimationClip {
    /// Evaluates bone tracks at `time` into `pose` without heap allocations.
    ///
    /// Resets `pose` to the skeleton's rest transforms first so unanimated channels
    /// stay at rest pose. Does not compute world or skinning matrices.
    pub fn sample_pose(&self, time: f32, skeleton: &Skeleton, pose: &mut Pose) {
        pose.reset_to_rest(skeleton);
        let local = pose.local_transforms_mut();

        for track in &self.bone_tracks {
            let Some(dst) = local.get_mut(track.bone_index as usize) else {
                continue;
            };
            if let Some(ref tr) = track.translation
                && let Some(pos) = sample_vec3(tr, time)
            {
                dst.position = pos;
            }
            if let Some(ref rot) = track.rotation
                && let Some(q) = sample_quat(rot, time)
            {
                dst.rotation = q;
            }
            if let Some(ref sc) = track.scale
                && let Some(s) = sample_vec3(sc, time)
            {
                dst.scale = s;
            }
        }
    }

    /// Evaluates morph tracks at `time` and writes weights into `state`.
    pub fn sample_morphs(&self, time: f32, state: &mut MorphState) {
        for track in &self.morph_tracks {
            if let Some(weight) = sample_f32(&track.weights, time) {
                let _ = state.set_weight_checked(track.target_index as usize, weight);
            }
        }
    }
}

/// Samples a `Vec3` track at `time` using binary search (`partition_point`).
#[must_use]
pub fn sample_vec3(track: &KeyframeTrack<Vec3>, time: f32) -> Option<Vec3> {
    let key_count = track.times.len();
    if key_count == 0 || track.values.is_empty() {
        return None;
    }

    match track.interpolation {
        Interpolation::CubicSpline => sample_cubic_vec3(track, time),
        Interpolation::Step | Interpolation::Linear => {
            let count = key_count.min(track.values.len());
            if count == 1 || time <= track.times[0] {
                return Some(track.values[0]);
            }
            if time >= track.times[count - 1] {
                return Some(track.values[count - 1]);
            }

            let next = track.times[..count].partition_point(|&t| t <= time);
            let prev = next.saturating_sub(1);
            if track.interpolation == Interpolation::Step {
                return Some(track.values[prev]);
            }
            let t = segment_factor(track.times[prev], track.times[next], time);
            Some(track.values[prev].lerp(track.values[next], t))
        }
    }
}

/// Samples a `Quat` track at `time` with safe normalization.
#[must_use]
pub fn sample_quat(track: &KeyframeTrack<Quat>, time: f32) -> Option<Quat> {
    let key_count = track.times.len();
    if key_count == 0 || track.values.is_empty() {
        return None;
    }

    match track.interpolation {
        Interpolation::CubicSpline => sample_cubic_quat(track, time),
        Interpolation::Step | Interpolation::Linear => {
            let count = key_count.min(track.values.len());
            if count == 1 || time <= track.times[0] {
                return Some(safe_normalize_quat(track.values[0]));
            }
            if time >= track.times[count - 1] {
                return Some(safe_normalize_quat(track.values[count - 1]));
            }

            let next = track.times[..count].partition_point(|&t| t <= time);
            let prev = next.saturating_sub(1);
            if track.interpolation == Interpolation::Step {
                return Some(safe_normalize_quat(track.values[prev]));
            }
            let t = segment_factor(track.times[prev], track.times[next], time);
            Some(safe_slerp(track.values[prev], track.values[next], t))
        }
    }
}

/// Samples a scalar `f32` track at `time` using binary search (`partition_point`).
#[must_use]
pub fn sample_f32(track: &KeyframeTrack<f32>, time: f32) -> Option<f32> {
    let key_count = track.times.len();
    if key_count == 0 || track.values.is_empty() {
        return None;
    }

    match track.interpolation {
        Interpolation::CubicSpline => sample_cubic_f32(track, time),
        Interpolation::Step | Interpolation::Linear => {
            let count = key_count.min(track.values.len());
            if count == 1 || time <= track.times[0] {
                return Some(track.values[0]);
            }
            if time >= track.times[count - 1] {
                return Some(track.values[count - 1]);
            }

            let next = track.times[..count].partition_point(|&t| t <= time);
            let prev = next.saturating_sub(1);
            if track.interpolation == Interpolation::Step {
                return Some(track.values[prev]);
            }
            let t = segment_factor(track.times[prev], track.times[next], time);
            Some(track.values[prev] + (track.values[next] - track.values[prev]) * t)
        }
    }
}

#[inline]
fn segment_factor(t0: f32, t1: f32, time: f32) -> f32 {
    let dt = t1 - t0;
    if dt <= 1e-8 || !dt.is_finite() {
        0.0
    } else {
        ((time - t0) / dt).clamp(0.0, 1.0)
    }
}

#[inline]
fn hermite_basis(t: f32) -> (f32, f32, f32, f32) {
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    (h00, h10, h01, h11)
}

fn sample_cubic_vec3(track: &KeyframeTrack<Vec3>, time: f32) -> Option<Vec3> {
    let count = track.times.len().min(track.values.len() / 3);
    if count == 0 {
        return None;
    }
    if count == 1 || time <= track.times[0] {
        return Some(track.values[1]);
    }
    if time >= track.times[count - 1] {
        return Some(track.values[(count - 1) * 3 + 1]);
    }

    let next = track.times[..count].partition_point(|&t| t <= time);
    let prev = next.saturating_sub(1);
    let dt = track.times[next] - track.times[prev];
    let t = segment_factor(track.times[prev], track.times[next], time);
    let (h00, h10, h01, h11) = hermite_basis(t);

    let v0 = track.values[prev * 3 + 1];
    let out_tan = track.values[prev * 3 + 2] * dt;
    let in_tan = track.values[next * 3] * dt;
    let v1 = track.values[next * 3 + 1];
    Some(v0 * h00 + out_tan * h10 + v1 * h01 + in_tan * h11)
}

fn sample_cubic_quat(track: &KeyframeTrack<Quat>, time: f32) -> Option<Quat> {
    let count = track.times.len().min(track.values.len() / 3);
    if count == 0 {
        return None;
    }
    if count == 1 || time <= track.times[0] {
        return Some(safe_normalize_quat(track.values[1]));
    }
    if time >= track.times[count - 1] {
        return Some(safe_normalize_quat(track.values[(count - 1) * 3 + 1]));
    }

    let next = track.times[..count].partition_point(|&t| t <= time);
    let prev = next.saturating_sub(1);
    let dt = track.times[next] - track.times[prev];
    let t = segment_factor(track.times[prev], track.times[next], time);
    let (h00, h10, h01, h11) = hermite_basis(t);

    let v0 = track.values[prev * 3 + 1];
    let out_tan = track.values[prev * 3 + 2] * dt;
    let in_tan = track.values[next * 3] * dt;
    let v1 = track.values[next * 3 + 1];
    let blended = v0 * h00 + out_tan * h10 + v1 * h01 + in_tan * h11;
    Some(safe_normalize_quat(blended))
}

fn sample_cubic_f32(track: &KeyframeTrack<f32>, time: f32) -> Option<f32> {
    let count = track.times.len().min(track.values.len() / 3);
    if count == 0 {
        return None;
    }
    if count == 1 || time <= track.times[0] {
        return Some(track.values[1]);
    }
    if time >= track.times[count - 1] {
        return Some(track.values[(count - 1) * 3 + 1]);
    }

    let next = track.times[..count].partition_point(|&t| t <= time);
    let prev = next.saturating_sub(1);
    let dt = track.times[next] - track.times[prev];
    let t = segment_factor(track.times[prev], track.times[next], time);
    let (h00, h10, h01, h11) = hermite_basis(t);

    let v0 = track.values[prev * 3 + 1];
    let out_tan = track.values[prev * 3 + 2] * dt;
    let in_tan = track.values[next * 3] * dt;
    let v1 = track.values[next * 3 + 1];
    Some(v0 * h00 + out_tan * h10 + v1 * h01 + in_tan * h11)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_vec3_supports_step_linear_and_cubic_spline() {
        let linear = KeyframeTrack {
            times: vec![0.0, 2.0],
            values: vec![Vec3::ZERO, Vec3::new(2.0, 4.0, 6.0)],
            interpolation: Interpolation::Linear,
        };
        let mid = sample_vec3(&linear, 1.0).unwrap();
        assert!((mid - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);

        let step = KeyframeTrack {
            interpolation: Interpolation::Step,
            ..linear
        };
        assert_eq!(sample_vec3(&step, 1.9).unwrap(), Vec3::ZERO);
        assert_eq!(sample_vec3(&step, 2.0).unwrap(), Vec3::new(2.0, 4.0, 6.0));

        let cubic = KeyframeTrack {
            times: vec![0.0, 1.0],
            values: vec![
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::X,
                Vec3::X,
                Vec3::X,
                Vec3::ZERO,
            ],
            interpolation: Interpolation::CubicSpline,
        };
        let cubic_mid = sample_vec3(&cubic, 0.5).unwrap();
        assert!((cubic_mid.x - 0.5).abs() < 1e-5);
    }
}
