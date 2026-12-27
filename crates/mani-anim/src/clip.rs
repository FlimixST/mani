use glam::{Quat, Vec3};

use crate::morph::MorphState;
use crate::skeleton::{Pose, Skeleton, safe_normalize_quat, safe_slerp};

/// Normalized 2D cubic Bezier curve using VMD 0..=127 control points.
///
/// Maps normalized segment time `x in [0, 1]` through control points
/// `(0, 0) -> (x1/127, y1/127) -> (x2/127, y2/127) -> (1, 1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CubicBezier2D {
    pub x1: u8,
    pub y1: u8,
    pub x2: u8,
    pub y2: u8,
}

impl CubicBezier2D {
    pub const LINEAR: Self = Self {
        x1: 20,
        y1: 20,
        x2: 107,
        y2: 107,
    };

    #[inline]
    #[must_use]
    pub const fn new(x1: u8, y1: u8, x2: u8, y2: u8) -> Self {
        Self { x1, y1, x2, y2 }
    }

    #[inline]
    #[must_use]
    pub const fn is_linear(self) -> bool {
        let x1 = if self.x1 > 127 { 127 } else { self.x1 };
        let y1 = if self.y1 > 127 { 127 } else { self.y1 };
        let x2 = if self.x2 > 127 { 127 } else { self.x2 };
        let y2 = if self.y2 > 127 { 127 } else { self.y2 };
        x1 == y1 && x2 == y2
    }

    /// Evaluates the curve `y(x)` for normalized time `x in [0.0, 1.0]`.
    #[must_use]
    pub fn eval(self, x: f32) -> f32 {
        if !x.is_finite() || x <= 0.0 {
            return 0.0;
        }
        if x >= 1.0 {
            return 1.0;
        }
        if self.is_linear() {
            return x;
        }

        const INV_127: f32 = 1.0 / 127.0;
        let x1 = f32::from(self.x1.min(127)) * INV_127;
        let y1 = f32::from(self.y1.min(127)) * INV_127;
        let x2 = f32::from(self.x2.min(127)) * INV_127;
        let y2 = f32::from(self.y2.min(127)) * INV_127;

        let cx = 3.0 * x1;
        let bx = 3.0 * (x2 - x1) - cx;
        let ax = 1.0 - cx - bx;

        // Safeguarded Newton-Raphson with bisection fallback for flat tangents.
        let mut lo = 0.0_f32;
        let mut hi = 1.0_f32;
        let mut u = x;
        for _ in 0..16 {
            let x_val = ((ax * u + bx) * u + cx) * u;
            let err = x_val - x;
            if err.abs() <= 1e-5 {
                break;
            }
            if err < 0.0 {
                lo = u;
            } else {
                hi = u;
            }
            let dx = (3.0 * ax * u + 2.0 * bx) * u + cx;
            let next = if dx.abs() > 1e-6 {
                u - err / dx
            } else {
                0.5 * (lo + hi)
            };
            u = if next > lo && next < hi {
                next
            } else {
                0.5 * (lo + hi)
            };
        }

        let cy = 3.0 * y1;
        let by = 3.0 * (y2 - y1) - cy;
        let ay = 1.0 - cy - by;
        (((ay * u + by) * u + cy) * u).clamp(0.0, 1.0)
    }
}

impl Default for CubicBezier2D {
    fn default() -> Self {
        Self::LINEAR
    }
}

/// Interpolation mode between consecutive keyframes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Interpolation {
    Step,
    #[default]
    Linear,
    CubicSpline,
    /// Per-keyframe 1D Bezier curve; `curves[next]` governs segment `[prev, next]`.
    Bezier(Vec<CubicBezier2D>),
    /// Per-keyframe 3-axis Bezier curves; `curves[next]` governs segment `[prev, next]`.
    BezierVec3(Vec<[CubicBezier2D; 3]>),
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

/// Reusable per-track keyframe cursor hints for O(1) sequential playback.
#[derive(Debug, Clone, Default)]
pub(crate) struct ClipCursor {
    clip_index: Option<usize>,
    bone_cursors: Vec<[usize; 3]>,
    morph_cursors: Vec<usize>,
}

impl ClipCursor {
    pub(crate) fn sync_for_clip(&mut self, clip_index: usize, clip: &AnimationClip) {
        if self.clip_index != Some(clip_index)
            || self.bone_cursors.len() != clip.bone_tracks.len()
            || self.morph_cursors.len() != clip.morph_tracks.len()
        {
            self.clip_index = Some(clip_index);
            self.bone_cursors.clear();
            self.bone_cursors.resize(clip.bone_tracks.len(), [0; 3]);
            self.morph_cursors.clear();
            self.morph_cursors.resize(clip.morph_tracks.len(), 0);
        }
    }

    pub(crate) fn bone_cursors_mut(&mut self) -> &mut [[usize; 3]] {
        &mut self.bone_cursors
    }

    pub(crate) fn morph_cursors_mut(&mut self) -> &mut [usize] {
        &mut self.morph_cursors
    }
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

    /// Evaluates bone tracks using per-track cursor hints to avoid repeated binary searches.
    pub(crate) fn sample_pose_with_cursors(
        &self,
        time: f32,
        skeleton: &Skeleton,
        pose: &mut Pose,
        bone_cursors: &mut [[usize; 3]],
    ) {
        pose.reset_to_rest(skeleton);
        let local = pose.local_transforms_mut();

        for (track_idx, track) in self.bone_tracks.iter().enumerate() {
            let Some(dst) = local.get_mut(track.bone_index as usize) else {
                continue;
            };
            let mut fallback = [0usize; 3];
            let cursors = bone_cursors.get_mut(track_idx).unwrap_or(&mut fallback);
            if let Some(ref tr) = track.translation
                && let Some(pos) = sample_vec3_hinted(tr, time, &mut cursors[0])
            {
                dst.position = pos;
            }
            if let Some(ref rot) = track.rotation
                && let Some(q) = sample_quat_hinted(rot, time, &mut cursors[1])
            {
                dst.rotation = q;
            }
            if let Some(ref sc) = track.scale
                && let Some(s) = sample_vec3_hinted(sc, time, &mut cursors[2])
            {
                dst.scale = s;
            }
        }
    }

    /// Resets and evaluates only bones whose mask weight is positive.
    pub(crate) fn sample_pose_masked_with_cursors(
        &self,
        time: f32,
        skeleton: &Skeleton,
        pose: &mut Pose,
        mask: &[f32],
        bone_cursors: &mut [[usize; 3]],
    ) {
        pose.reset_masked_to_rest(skeleton, mask);
        let local = pose.local_transforms_mut();

        for (track_idx, track) in self.bone_tracks.iter().enumerate() {
            let bone_idx = track.bone_index as usize;
            let bone_weight = mask.get(bone_idx).copied().unwrap_or(1.0);
            if bone_weight <= 0.0 {
                continue;
            }
            let Some(dst) = local.get_mut(bone_idx) else {
                continue;
            };
            let mut fallback = [0usize; 3];
            let cursors = bone_cursors.get_mut(track_idx).unwrap_or(&mut fallback);
            if let Some(ref tr) = track.translation
                && let Some(pos) = sample_vec3_hinted(tr, time, &mut cursors[0])
            {
                dst.position = pos;
            }
            if let Some(ref rot) = track.rotation
                && let Some(q) = sample_quat_hinted(rot, time, &mut cursors[1])
            {
                dst.rotation = q;
            }
            if let Some(ref sc) = track.scale
                && let Some(s) = sample_vec3_hinted(sc, time, &mut cursors[2])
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

    /// Evaluates morph tracks using per-track cursor hints.
    pub(crate) fn sample_morphs_with_cursors(
        &self,
        time: f32,
        state: &mut MorphState,
        morph_cursors: &mut [usize],
    ) {
        for (track_idx, track) in self.morph_tracks.iter().enumerate() {
            let mut fallback = 0usize;
            let cursor = morph_cursors.get_mut(track_idx).unwrap_or(&mut fallback);
            if let Some(weight) = sample_f32_hinted(&track.weights, time, cursor) {
                let _ = state.set_weight_checked(track.target_index as usize, weight);
            }
        }
    }
}

/// Samples a `Vec3` track at `time` using binary search (`partition_point`).
#[must_use]
pub fn sample_vec3(track: &KeyframeTrack<Vec3>, time: f32) -> Option<Vec3> {
    let mut hint = 0;
    sample_vec3_hinted(track, time, &mut hint)
}

/// Samples a `Quat` track at `time` with safe normalization.
#[must_use]
pub fn sample_quat(track: &KeyframeTrack<Quat>, time: f32) -> Option<Quat> {
    let mut hint = 0;
    sample_quat_hinted(track, time, &mut hint)
}

/// Samples a scalar `f32` track at `time` using binary search (`partition_point`).
#[must_use]
pub fn sample_f32(track: &KeyframeTrack<f32>, time: f32) -> Option<f32> {
    let mut hint = 0;
    sample_f32_hinted(track, time, &mut hint)
}

fn sample_vec3_hinted(track: &KeyframeTrack<Vec3>, time: f32, hint: &mut usize) -> Option<Vec3> {
    let key_count = track.times.len();
    if key_count == 0 || track.values.is_empty() {
        return None;
    }

    match &track.interpolation {
        Interpolation::CubicSpline => sample_cubic_vec3(track, time, hint),
        Interpolation::Step
        | Interpolation::Linear
        | Interpolation::Bezier(_)
        | Interpolation::BezierVec3(_) => {
            let count = key_count.min(track.values.len());
            if count == 1 || time <= track.times[0] {
                *hint = 0;
                return Some(track.values[0]);
            }
            if time >= track.times[count - 1] {
                *hint = count.saturating_sub(2);
                return Some(track.values[count - 1]);
            }

            let (prev, next) = find_segment_hinted(&track.times[..count], time, hint);
            let t = segment_factor(track.times[prev], track.times[next], time);
            match &track.interpolation {
                Interpolation::Step => Some(track.values[prev]),
                Interpolation::Linear => Some(track.values[prev].lerp(track.values[next], t)),
                Interpolation::Bezier(curves) => {
                    let bt = curves.get(next).map_or(t, |c| c.eval(t));
                    Some(track.values[prev].lerp(track.values[next], bt))
                }
                Interpolation::BezierVec3(curves) => {
                    let a = track.values[prev];
                    let b = track.values[next];
                    if let Some(c) = curves.get(next) {
                        let tx = c[0].eval(t);
                        let ty = c[1].eval(t);
                        let tz = c[2].eval(t);
                        Some(Vec3::new(
                            a.x + (b.x - a.x) * tx,
                            a.y + (b.y - a.y) * ty,
                            a.z + (b.z - a.z) * tz,
                        ))
                    } else {
                        Some(a.lerp(b, t))
                    }
                }
                Interpolation::CubicSpline => unreachable!(),
            }
        }
    }
}

fn sample_quat_hinted(track: &KeyframeTrack<Quat>, time: f32, hint: &mut usize) -> Option<Quat> {
    let key_count = track.times.len();
    if key_count == 0 || track.values.is_empty() {
        return None;
    }

    match &track.interpolation {
        Interpolation::CubicSpline => sample_cubic_quat(track, time, hint),
        Interpolation::Step
        | Interpolation::Linear
        | Interpolation::Bezier(_)
        | Interpolation::BezierVec3(_) => {
            let count = key_count.min(track.values.len());
            if count == 1 || time <= track.times[0] {
                *hint = 0;
                return Some(safe_normalize_quat(track.values[0]));
            }
            if time >= track.times[count - 1] {
                *hint = count.saturating_sub(2);
                return Some(safe_normalize_quat(track.values[count - 1]));
            }

            let (prev, next) = find_segment_hinted(&track.times[..count], time, hint);
            let t = segment_factor(track.times[prev], track.times[next], time);
            match &track.interpolation {
                Interpolation::Step => Some(safe_normalize_quat(track.values[prev])),
                Interpolation::Linear => {
                    Some(safe_slerp(track.values[prev], track.values[next], t))
                }
                Interpolation::Bezier(curves) => {
                    let bt = curves.get(next).map_or(t, |c| c.eval(t));
                    Some(safe_slerp(track.values[prev], track.values[next], bt))
                }
                Interpolation::BezierVec3(curves) => {
                    let bt = curves.get(next).map_or(t, |c| c[0].eval(t));
                    Some(safe_slerp(track.values[prev], track.values[next], bt))
                }
                Interpolation::CubicSpline => unreachable!(),
            }
        }
    }
}

fn sample_f32_hinted(track: &KeyframeTrack<f32>, time: f32, hint: &mut usize) -> Option<f32> {
    let key_count = track.times.len();
    if key_count == 0 || track.values.is_empty() {
        return None;
    }

    match &track.interpolation {
        Interpolation::CubicSpline => sample_cubic_f32(track, time, hint),
        Interpolation::Step
        | Interpolation::Linear
        | Interpolation::Bezier(_)
        | Interpolation::BezierVec3(_) => {
            let count = key_count.min(track.values.len());
            if count == 1 || time <= track.times[0] {
                *hint = 0;
                return Some(track.values[0]);
            }
            if time >= track.times[count - 1] {
                *hint = count.saturating_sub(2);
                return Some(track.values[count - 1]);
            }

            let (prev, next) = find_segment_hinted(&track.times[..count], time, hint);
            let t = segment_factor(track.times[prev], track.times[next], time);
            match &track.interpolation {
                Interpolation::Step => Some(track.values[prev]),
                Interpolation::Linear => {
                    Some(track.values[prev] + (track.values[next] - track.values[prev]) * t)
                }
                Interpolation::Bezier(curves) => {
                    let bt = curves.get(next).map_or(t, |c| c.eval(t));
                    Some(track.values[prev] + (track.values[next] - track.values[prev]) * bt)
                }
                Interpolation::BezierVec3(curves) => {
                    let bt = curves.get(next).map_or(t, |c| c[0].eval(t));
                    Some(track.values[prev] + (track.values[next] - track.values[prev]) * bt)
                }
                Interpolation::CubicSpline => unreachable!(),
            }
        }
    }
}

/// Checks the current and next keyframe segments in O(1) before falling back to binary search.
#[inline]
fn find_segment_hinted(times: &[f32], time: f32, hint: &mut usize) -> (usize, usize) {
    let count = times.len();
    let h = *hint;
    if h + 1 < count && times[h] <= time && time < times[h + 1] {
        return (h, h + 1);
    }
    if h + 2 < count && times[h + 1] <= time && time < times[h + 2] {
        *hint = h + 1;
        return (h + 1, h + 2);
    }
    let next = times.partition_point(|&t| t <= time);
    let prev = next.saturating_sub(1);
    *hint = prev;
    (prev, next)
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

fn sample_cubic_vec3(track: &KeyframeTrack<Vec3>, time: f32, hint: &mut usize) -> Option<Vec3> {
    let count = track.times.len().min(track.values.len() / 3);
    if count == 0 {
        return None;
    }
    if count == 1 || time <= track.times[0] {
        *hint = 0;
        return Some(track.values[1]);
    }
    if time >= track.times[count - 1] {
        *hint = count.saturating_sub(2);
        return Some(track.values[(count - 1) * 3 + 1]);
    }

    let (prev, next) = find_segment_hinted(&track.times[..count], time, hint);
    let dt = track.times[next] - track.times[prev];
    let t = segment_factor(track.times[prev], track.times[next], time);
    let (h00, h10, h01, h11) = hermite_basis(t);

    let v0 = track.values[prev * 3 + 1];
    let out_tan = track.values[prev * 3 + 2] * dt;
    let in_tan = track.values[next * 3] * dt;
    let v1 = track.values[next * 3 + 1];
    Some(v0 * h00 + out_tan * h10 + v1 * h01 + in_tan * h11)
}

fn sample_cubic_quat(track: &KeyframeTrack<Quat>, time: f32, hint: &mut usize) -> Option<Quat> {
    let count = track.times.len().min(track.values.len() / 3);
    if count == 0 {
        return None;
    }
    if count == 1 || time <= track.times[0] {
        *hint = 0;
        return Some(safe_normalize_quat(track.values[1]));
    }
    if time >= track.times[count - 1] {
        *hint = count.saturating_sub(2);
        return Some(safe_normalize_quat(track.values[(count - 1) * 3 + 1]));
    }

    let (prev, next) = find_segment_hinted(&track.times[..count], time, hint);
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

fn sample_cubic_f32(track: &KeyframeTrack<f32>, time: f32, hint: &mut usize) -> Option<f32> {
    let count = track.times.len().min(track.values.len() / 3);
    if count == 0 {
        return None;
    }
    if count == 1 || time <= track.times[0] {
        *hint = 0;
        return Some(track.values[1]);
    }
    if time >= track.times[count - 1] {
        *hint = count.saturating_sub(2);
        return Some(track.values[(count - 1) * 3 + 1]);
    }

    let (prev, next) = find_segment_hinted(&track.times[..count], time, hint);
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

    #[test]
    fn cursor_hint_matches_binary_search_across_sequential_and_seek_queries() {
        let track = KeyframeTrack {
            times: vec![0.0, 1.0, 2.0, 2.0, 3.5, 5.0],
            values: vec![0.0, 10.0, 20.0, 25.0, 40.0, 50.0],
            interpolation: Interpolation::Linear,
        };
        let mut hint = 0usize;
        let query_times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 4.0, 5.0, 0.25, 3.6, 1.9];
        for &t in &query_times {
            let hinted = sample_f32_hinted(&track, t, &mut hint).unwrap();
            let direct = sample_f32(&track, t).unwrap();
            assert!((hinted - direct).abs() < 1e-6);
        }
    }

    #[test]
    fn cubic_bezier_evaluates_linear_ease_and_hold_curves() {
        let linear = CubicBezier2D::LINEAR;
        for &x in &[0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            assert!((linear.eval(x) - x).abs() < 1e-5);
        }

        // Symmetric ease-in-out curve passes through (0.5, 0.5) and stays slow near endpoints.
        let ease = CubicBezier2D::new(64, 0, 63, 127);
        assert!((ease.eval(0.5) - 0.5).abs() < 1e-2);
        assert!(ease.eval(0.2) < 0.15);
        assert!(ease.eval(0.8) > 0.85);

        // Hold curve [127, 0, 127, 0] stays near 0 through most of the interval and reaches 1 at end.
        let hold = CubicBezier2D::new(127, 0, 127, 0);
        assert!(hold.eval(0.5) < 0.02);
        assert_eq!(hold.eval(1.0), 1.0);
        assert_eq!(hold.eval(0.0), 0.0);

        // Per-axis BezierVec3 uses curve[next] on segment [prev, next].
        let track = KeyframeTrack {
            times: vec![0.0, 1.0],
            values: vec![Vec3::ZERO, Vec3::ONE],
            interpolation: Interpolation::BezierVec3(vec![
                [CubicBezier2D::LINEAR; 3],
                [linear, hold, ease],
            ]),
        };
        let mid = sample_vec3(&track, 0.5).unwrap();
        assert!((mid.x - 0.5).abs() < 1e-5);
        assert!(mid.y < 0.02);
        assert!((mid.z - 0.5).abs() < 1e-2);
    }
}
