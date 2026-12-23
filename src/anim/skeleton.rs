use std::collections::HashMap;

use glam::{EulerRot, Mat4, Quat, Vec3};

use rmmd::MMD_TO_METERS;
use rmmd::pmx::{BoneFlags, IkData, PmxModel};
use rmmd::vmd::{BoneFrame, FPS as VMD_FPS, VmdMotion};
use rmmd::vpd::VpdPose;

pub const MAX_IK_LOOPS: usize = 64;

#[derive(Clone, Debug)]
pub struct BoneState {
    pub name: String,
    pub parent_index: i32,
    pub first_child: i32,
    pub next_sibling: i32,
    pub layer: i32,
    pub rest_pos: Vec3,
    pub local_offset: Vec3,
    pub after_physics: bool,
    pub flags: BoneFlags,
    pub inherit_parent_index: i32,
    pub inherit_weight: f32,
    pub ik: Option<IkData>,
    pub ik_enabled: bool,

    pub local_pos: Vec3,
    pub local_rot: Quat,
    pub append_pos: Vec3,
    pub append_rot: Quat,
    pub ik_rot: Quat,
}

#[derive(Clone, Debug)]
pub struct BoneTrack {
    pub bone_index: usize,
    pub frames: Vec<BoneFrame>,
}

#[derive(Copy, Clone, Debug)]
pub struct IkKey {
    pub frame: u32,
    pub enable: bool,
}

#[derive(Clone, Debug)]
pub struct IkTrack {
    pub bone_index: usize,
    pub frames: Vec<IkKey>,
}

#[derive(Copy, Clone, Debug)]
pub struct ShowKey {
    pub frame: u32,
    pub show: bool,
}

pub struct VmdBoneClip {
    pub tracks: Vec<BoneTrack>,
    pub ik_tracks: Vec<IkTrack>,
    pub show_frames: Vec<ShowKey>,
    pub duration_seconds: f32,
}

impl VmdBoneClip {
    pub fn from_motions(skel: &Skeleton, motions: &[VmdMotion]) -> Self {
        let mut buckets: Vec<Vec<BoneFrame>> = vec![Vec::new(); skel.bones.len()];
        let mut ik_buckets: Vec<Vec<IkKey>> = vec![Vec::new(); skel.bones.len()];
        let mut show_frames = Vec::new();
        let mut max_dur = 0.0f32;

        for motion in motions {
            max_dur = max_dur.max(motion.duration_seconds());
            for bf in &motion.bone_frames {
                if let Some(bone_idx) = skel.find_bone(&bf.bone_name) {
                    buckets[bone_idx].push(bf.clone());
                }
            }
            for sf in &motion.show_ik_frames {
                show_frames.push(ShowKey {
                    frame: sf.frame,
                    show: sf.show,
                });
                for st in &sf.ik_states {
                    if let Some(bone_idx) = skel.find_bone(&st.bone_name) {
                        ik_buckets[bone_idx].push(IkKey {
                            frame: sf.frame,
                            enable: st.enable,
                        });
                    }
                }
            }
        }

        let mut tracks = Vec::new();
        for (idx, mut frames) in buckets.into_iter().enumerate() {
            if frames.is_empty() {
                continue;
            }
            frames.sort_by_key(|f| f.frame);
            tracks.push(BoneTrack {
                bone_index: idx,
                frames,
            });
        }

        let mut ik_tracks = Vec::new();
        for (idx, mut frames) in ik_buckets.into_iter().enumerate() {
            if frames.is_empty() {
                continue;
            }
            frames.sort_by_key(|f| f.frame);
            ik_tracks.push(IkTrack {
                bone_index: idx,
                frames,
            });
        }

        show_frames.sort_by_key(|f| f.frame);

        Self {
            tracks,
            ik_tracks,
            show_frames,
            duration_seconds: max_dur,
        }
    }
}

pub struct Skeleton {
    pub bones: Vec<BoneState>,
    pub eval_order: Vec<usize>,
    pub topo_order: Vec<usize>,
    pub world_matrices: Vec<Mat4>,
    pub skin_matrices: Vec<[f32; 16]>,
    pub visible: bool,
    name_map: HashMap<String, usize>,
    subtree_stack: Vec<usize>,
}

impl Skeleton {
    pub fn from_pmx(model: &PmxModel) -> Self {
        let count = model.bones.len();
        let mut bones = Vec::with_capacity(count);
        let mut name_map = HashMap::with_capacity(count * 2);

        let rest_positions: Vec<Vec3> = model
            .bones
            .iter()
            .map(|b| {
                Vec3::new(
                    b.position[0] * MMD_TO_METERS,
                    b.position[1] * MMD_TO_METERS,
                    -b.position[2] * MMD_TO_METERS,
                )
            })
            .collect();

        for (i, b) in model.bones.iter().enumerate() {
            let mut parent_index = b.parent_index;
            if parent_index < 0 || (parent_index as usize) >= count || parent_index as usize == i {
                parent_index = -1;
            }
            let rest_pos = rest_positions[i];
            let local_offset = if parent_index >= 0 {
                rest_pos - rest_positions[parent_index as usize]
            } else {
                rest_pos
            };
            let name = if !b.name_jp.is_empty() {
                b.name_jp.clone()
            } else {
                b.name_en.clone()
            };
            if !b.name_jp.is_empty() {
                name_map.entry(b.name_jp.clone()).or_insert(i);
            }
            if !b.name_en.is_empty() {
                name_map.entry(b.name_en.clone()).or_insert(i);
            }

            bones.push(BoneState {
                name,
                parent_index,
                first_child: -1,
                next_sibling: -1,
                layer: b.layer,
                rest_pos,
                local_offset,
                after_physics: b.flags.after_physics,
                flags: b.flags,
                inherit_parent_index: b.inherit_parent_index,
                inherit_weight: b.inherit_weight,
                ik: b.ik.clone(),
                ik_enabled: true,
                local_pos: Vec3::ZERO,
                local_rot: Quat::IDENTITY,
                append_pos: Vec3::ZERO,
                append_rot: Quat::IDENTITY,
                ik_rot: Quat::IDENTITY,
            });
        }

        for i in 0..count {
            if has_parent_cycle(&bones, i) {
                bones[i].parent_index = -1;
                bones[i].local_offset = bones[i].rest_pos;
            }
        }

        // Build intrusive child/sibling links for allocation-free O(subtree) updates.
        for i in (0..count).rev() {
            let p = bones[i].parent_index;
            if p >= 0 && (p as usize) < count {
                let pi = p as usize;
                bones[i].next_sibling = bones[pi].first_child;
                bones[pi].first_child = i as i32;
            }
        }

        let mut eval_order: Vec<usize> = (0..count).collect();
        eval_order.sort_by_key(|&i| (bones[i].after_physics, bones[i].layer, i));

        let topo_order = build_topo_order(&bones);
        let world_matrices = vec![Mat4::IDENTITY; count];
        let skin_matrices = vec![Mat4::IDENTITY.to_cols_array(); count.max(1)];

        let mut skel = Self {
            bones,
            eval_order,
            topo_order,
            world_matrices,
            skin_matrices,
            visible: true,
            name_map,
            subtree_stack: Vec::with_capacity(count.min(256)),
        };
        skel.update_before_physics();
        skel.update_after_physics();
        skel
    }

    pub fn find_bone(&self, name: &str) -> Option<usize> {
        self.name_map.get(name).copied()
    }

    pub fn reset_pose(&mut self) {
        self.visible = true;
        for b in &mut self.bones {
            b.local_pos = Vec3::ZERO;
            b.local_rot = Quat::IDENTITY;
            b.append_pos = Vec3::ZERO;
            b.append_rot = Quat::IDENTITY;
            b.ik_rot = Quat::IDENTITY;
            b.ik_enabled = true;
        }
    }

    pub fn apply_vmd(&mut self, clip: &VmdBoneClip, time_seconds: f32) {
        let frame_f = (time_seconds.max(0.0)) * VMD_FPS;

        for track in &clip.tracks {
            let (pos, rot) = sample_bone_track(&track.frames, frame_f);
            let b = &mut self.bones[track.bone_index];
            b.local_pos = pos;
            b.local_rot = rot;
        }

        for ik_track in &clip.ik_tracks {
            if let Some(last) = ik_track.frames.iter().rfind(|k| (k.frame as f32) <= frame_f) {
                self.bones[ik_track.bone_index].ik_enabled = last.enable;
            }
        }

        if let Some(last_show) = clip.show_frames.iter().rfind(|k| (k.frame as f32) <= frame_f) {
            self.visible = last_show.show;
        }
    }

    pub fn apply_vpd(&mut self, pose: &VpdPose) {
        for bp in &pose.bones {
            if let Some(idx) = self.find_bone(&bp.bone_name) {
                let b = &mut self.bones[idx];
                b.local_pos = Vec3::new(
                    bp.translation[0] * MMD_TO_METERS,
                    bp.translation[1] * MMD_TO_METERS,
                    -bp.translation[2] * MMD_TO_METERS,
                );
                // Mirror quaternion across Z plane (left-handed MMD -> right-handed).
                b.local_rot =
                    Quat::from_xyzw(-bp.rotation[0], -bp.rotation[1], bp.rotation[2], bp.rotation[3])
                        .normalize();
            }
        }
    }

    pub fn update_before_physics(&mut self) {
        for idx in 0..self.bones.len() {
            self.bones[idx].append_pos = Vec3::ZERO;
            self.bones[idx].append_rot = Quat::IDENTITY;
            self.bones[idx].ik_rot = Quat::IDENTITY;
        }
        self.evaluate_pass(false);
    }

    pub fn update_after_physics(&mut self) {
        self.evaluate_pass(true);
        self.compute_skin_matrices();
    }

    pub fn compute_skin_matrices(&mut self) {
        for (i, b) in self.bones.iter().enumerate() {
            let inv_rest = Mat4::from_translation(-b.rest_pos);
            self.skin_matrices[i] = (self.world_matrices[i] * inv_rest).to_cols_array();
        }
    }

    fn evaluate_pass(&mut self, after_physics: bool) {
        for ei in 0..self.eval_order.len() {
            let idx = self.eval_order[ei];
            if self.bones[idx].after_physics != after_physics {
                continue;
            }
            self.update_append(idx);
            self.update_bone_world(idx);
            if self.bones[idx].flags.ik && self.bones[idx].ik_enabled {
                self.solve_ik(idx);
            }
        }
    }

    fn update_append(&mut self, idx: usize) {
        let flags = self.bones[idx].flags;
        let parent = self.bones[idx].inherit_parent_index;
        let weight = self.bones[idx].inherit_weight;
        if parent < 0 || (parent as usize) >= self.bones.len() {
            return;
        }
        let p = parent as usize;
        if flags.inherit_rotation {
            let src_rot = if flags.inherit_local {
                self.bones[p].local_rot
            } else {
                self.bones[p].ik_rot * self.bones[p].local_rot * self.bones[p].append_rot
            };
            self.bones[idx].append_rot = quat_scale_angle(src_rot.normalize(), weight);
        }
        if flags.inherit_translation {
            let src_pos = if flags.inherit_local {
                self.bones[p].local_pos
            } else {
                self.bones[p].local_pos + self.bones[p].append_pos
            };
            self.bones[idx].append_pos = src_pos * weight;
        }
    }

    pub fn update_bone_world(&mut self, idx: usize) {
        let b = &self.bones[idx];
        let pos = b.local_offset + b.local_pos + b.append_pos;
        let rot = (b.ik_rot * b.local_rot * b.append_rot).normalize();
        let local = Mat4::from_rotation_translation(rot, pos);
        let parent = b.parent_index;
        self.world_matrices[idx] = if parent >= 0 && (parent as usize) < self.world_matrices.len() {
            self.world_matrices[parent as usize] * local
        } else {
            local
        };
    }

    /// Recomputes world matrices for `root_idx` and all its descendants.
    pub fn update_subtree_from(&mut self, root_idx: usize) {
        if root_idx >= self.bones.len() {
            return;
        }
        self.subtree_stack.clear();
        self.subtree_stack.push(root_idx);
        while let Some(idx) = self.subtree_stack.pop() {
            self.update_bone_world(idx);
            let mut child = self.bones[idx].first_child;
            while child >= 0 {
                let ci = child as usize;
                self.subtree_stack.push(ci);
                child = self.bones[ci].next_sibling;
            }
        }
    }

    /// Recomputes world matrices for all descendants of `root_idx` without overwriting `root_idx` itself.
    pub fn update_descendants_of(&mut self, root_idx: usize) {
        if root_idx >= self.bones.len() {
            return;
        }
        self.subtree_stack.clear();
        let mut child = self.bones[root_idx].first_child;
        while child >= 0 {
            let ci = child as usize;
            self.subtree_stack.push(ci);
            child = self.bones[ci].next_sibling;
        }
        while let Some(idx) = self.subtree_stack.pop() {
            self.update_bone_world(idx);
            let mut c = self.bones[idx].first_child;
            while c >= 0 {
                let ci = c as usize;
                self.subtree_stack.push(ci);
                c = self.bones[ci].next_sibling;
            }
        }
    }

    fn solve_ik(&mut self, ik_bone_idx: usize) {
        let Some(ik) = self.bones[ik_bone_idx].ik.clone() else {
            return;
        };
        if ik.target_index < 0 || (ik.target_index as usize) >= self.bones.len() {
            return;
        }
        let target_idx = ik.target_index as usize;
        let loops = (ik.loop_count.max(1) as usize).min(MAX_IK_LOOPS);
        let ik_pos = self.world_matrices[ik_bone_idx].w_axis.truncate();

        let mut best_dist_sq = self.world_matrices[target_idx]
            .w_axis
            .truncate()
            .distance_squared(ik_pos);
        let mut best_rots: Vec<Quat> = ik
            .links
            .iter()
            .map(|l| {
                if l.bone_index >= 0 && (l.bone_index as usize) < self.bones.len() {
                    self.bones[l.bone_index as usize].ik_rot
                } else {
                    Quat::IDENTITY
                }
            })
            .collect();

        for iter in 0..loops {
            for link in &ik.links {
                if link.bone_index < 0 || (link.bone_index as usize) >= self.bones.len() {
                    continue;
                }
                let link_idx = link.bone_index as usize;
                let effector_pos = self.world_matrices[target_idx].w_axis.truncate();
                if effector_pos.distance_squared(ik_pos) < 1e-8 {
                    return;
                }

                let inv_link = self.world_matrices[link_idx].inverse();
                let local_eff = inv_link.transform_point3(effector_pos);
                let local_ik = inv_link.transform_point3(ik_pos);

                if link.has_limits {
                    // Convert MMD left-handed angle limits to right-handed space (X and Y flip, Z keeps sign).
                    let min_e = Vec3::new(
                        -link.limit_max_rad[0],
                        -link.limit_max_rad[1],
                        link.limit_min_rad[2],
                    );
                    let max_e = Vec3::new(
                        -link.limit_min_rad[0],
                        -link.limit_min_rad[1],
                        link.limit_max_rad[2],
                    );

                    let span_x = (max_e.x - min_e.x).abs();
                    let span_y = (max_e.y - min_e.y).abs();
                    let span_z = (max_e.z - min_e.z).abs();
                    let active_axes =
                        u8::from(span_x > 1e-4) + u8::from(span_y > 1e-4) + u8::from(span_z > 1e-4);

                    if active_axes == 1 {
                        let axis_idx = if span_x > 1e-4 {
                            0
                        } else if span_y > 1e-4 {
                            1
                        } else {
                            2
                        };
                        if let Some(angle) =
                            solve_ik_plane(local_eff, local_ik, axis_idx, ik.limit_rad)
                        {
                            let mut axis_vec = Vec3::ZERO;
                            axis_vec[axis_idx] = 1.0;
                            let delta = Quat::from_axis_angle(axis_vec, angle);
                            let prev_rot = self.bones[link_idx].ik_rot;
                            let combined = (prev_rot * delta).normalize();
                            let prev_e = Vec3::from(prev_rot.to_euler(EulerRot::XYZ));
                            let mut e = decompose_euler_continuous(combined, prev_e);
                            if iter == 0 && min_e[axis_idx] > 0.0 && max_e[axis_idx] > 0.0 {
                                e[axis_idx] = e[axis_idx].abs();
                            }
                            e = e.clamp(min_e, max_e);
                            self.bones[link_idx].ik_rot =
                                Quat::from_euler(EulerRot::XYZ, e.x, e.y, e.z).normalize();
                            self.update_subtree_from(link_idx);
                        }
                        continue;
                    }

                    let eff_dir = local_eff.normalize_or_zero();
                    let ik_dir = local_ik.normalize_or_zero();
                    let dot = eff_dir.dot(ik_dir).clamp(-1.0, 1.0);
                    let angle = dot.acos().min(ik.limit_rad);
                    if angle < 1e-5 {
                        continue;
                    }
                    let axis = eff_dir.cross(ik_dir);
                    if axis.length_squared() < 1e-10 {
                        continue;
                    }
                    let delta = Quat::from_axis_angle(axis.normalize(), angle);
                    let prev_rot = self.bones[link_idx].ik_rot;
                    let combined = (prev_rot * delta).normalize();
                    let prev_e = Vec3::from(prev_rot.to_euler(EulerRot::XYZ));
                    let mut e = decompose_euler_continuous(combined, prev_e);
                    if iter == 0 && min_e.x > 0.0 && max_e.x > 0.0 {
                        e.x = e.x.abs();
                    }
                    e = e.clamp(min_e, max_e);
                    self.bones[link_idx].ik_rot =
                        Quat::from_euler(EulerRot::XYZ, e.x, e.y, e.z).normalize();
                } else {
                    let eff_dir = local_eff.normalize_or_zero();
                    let ik_dir = local_ik.normalize_or_zero();
                    let dot = eff_dir.dot(ik_dir).clamp(-1.0, 1.0);
                    let angle = dot.acos().min(ik.limit_rad);
                    if angle < 1e-5 {
                        continue;
                    }
                    let axis = eff_dir.cross(ik_dir);
                    if axis.length_squared() < 1e-10 {
                        continue;
                    }
                    let delta = Quat::from_axis_angle(axis.normalize(), angle);
                    self.bones[link_idx].ik_rot = (self.bones[link_idx].ik_rot * delta).normalize();
                }

                self.update_subtree_from(link_idx);
            }

            let dist_sq = self.world_matrices[target_idx]
                .w_axis
                .truncate()
                .distance_squared(ik_pos);
            if dist_sq < best_dist_sq {
                best_dist_sq = dist_sq;
                for (slot, link) in best_rots.iter_mut().zip(ik.links.iter()) {
                    if link.bone_index >= 0 && (link.bone_index as usize) < self.bones.len() {
                        *slot = self.bones[link.bone_index as usize].ik_rot;
                    }
                }
            }
        }

        let final_dist_sq = self.world_matrices[target_idx]
            .w_axis
            .truncate()
            .distance_squared(ik_pos);
        if final_dist_sq > best_dist_sq {
            for (saved, link) in best_rots.iter().zip(ik.links.iter()) {
                if link.bone_index >= 0 && (link.bone_index as usize) < self.bones.len() {
                    let li = link.bone_index as usize;
                    self.bones[li].ik_rot = *saved;
                    self.update_subtree_from(li);
                }
            }
        }
    }
}

/// Scales a unit quaternion's rotation angle by `factor` (supports negative and `> 1` weights).
pub fn quat_scale_angle(q: Quat, factor: f32) -> Quat {
    if factor.abs() <= 1e-6 {
        return Quat::IDENTITY;
    }
    let qn = if q.w < 0.0 { -q } else { q }.normalize();
    let half_angle = qn.w.clamp(-1.0, 1.0).acos();
    let sin_half = half_angle.sin();
    if sin_half < 1e-6 {
        return Quat::IDENTITY;
    }
    let axis = Vec3::new(qn.x, qn.y, qn.z) / sin_half;
    Quat::from_axis_angle(axis, half_angle * 2.0 * factor).normalize()
}

fn solve_ik_plane(local_eff: Vec3, local_ik: Vec3, axis_idx: usize, limit_rad: f32) -> Option<f32> {
    let (e0, e1, t0, t1) = match axis_idx {
        0 => (local_eff.y, local_eff.z, local_ik.y, local_ik.z),
        1 => (local_eff.z, local_eff.x, local_ik.z, local_ik.x),
        _ => (local_eff.x, local_eff.y, local_ik.x, local_ik.y),
    };
    let len_e = e0.hypot(e1);
    let len_t = t0.hypot(t1);
    if len_e < 1e-6 || len_t < 1e-6 {
        return None;
    }
    let cross = e0 * t1 - e1 * t0;
    let dot = e0 * t0 + e1 * t1;
    let angle = cross.atan2(dot).clamp(-limit_rad, limit_rad);
    if angle.abs() < 1e-5 {
        None
    } else {
        Some(angle)
    }
}

fn decompose_euler_continuous(q: Quat, reference: Vec3) -> Vec3 {
    let (rx, ry, rz) = q.to_euler(EulerRot::XYZ);
    let pi = std::f32::consts::PI;
    let two_pi = std::f32::consts::TAU;
    let base = [
        Vec3::new(rx, ry, rz),
        Vec3::new(rx + pi, pi - ry, rz + pi),
    ];

    let mut best = base[0];
    let mut best_cost = f32::INFINITY;
    for b in base {
        let wrapped = Vec3::new(
            wrap_near(b.x, reference.x, two_pi),
            wrap_near(b.y, reference.y, two_pi),
            wrap_near(b.z, reference.z, two_pi),
        );
        let cost = (wrapped - reference).length_squared();
        if cost < best_cost {
            best_cost = cost;
            best = wrapped;
        }
    }
    best
}

fn wrap_near(angle: f32, target: f32, period: f32) -> f32 {
    let diff = (angle - target + period * 0.5).rem_euclid(period) - period * 0.5;
    target + diff
}

fn has_parent_cycle(bones: &[BoneState], start: usize) -> bool {
    let mut cur = bones[start].parent_index;
    let mut steps = 0usize;
    while cur >= 0 && (cur as usize) < bones.len() {
        if cur as usize == start {
            return true;
        }
        cur = bones[cur as usize].parent_index;
        steps += 1;
        if steps > bones.len() {
            return true;
        }
    }
    false
}

fn sample_bone_track(frames: &[BoneFrame], frame_f: f32) -> (Vec3, Quat) {
    let to_rh = |f: &BoneFrame| -> (Vec3, Quat) {
        let p = Vec3::new(
            f.translation[0] * MMD_TO_METERS,
            f.translation[1] * MMD_TO_METERS,
            -f.translation[2] * MMD_TO_METERS,
        );
        let q = Quat::from_xyzw(-f.rotation[0], -f.rotation[1], f.rotation[2], f.rotation[3])
            .normalize();
        (p, q)
    };

    if frames.is_empty() {
        return (Vec3::ZERO, Quat::IDENTITY);
    }
    if frames.len() == 1 || frame_f <= frames[0].frame as f32 {
        return to_rh(&frames[0]);
    }
    let last = &frames[frames.len() - 1];
    if frame_f >= last.frame as f32 {
        return to_rh(last);
    }

    let hi = frames
        .partition_point(|f| (f.frame as f32) <= frame_f)
        .min(frames.len() - 1);
    let lo = hi.saturating_sub(1);
    let f0 = &frames[lo];
    let f1 = &frames[hi];
    let span = (f1.frame as f32) - (f0.frame as f32);
    let u = if span > 1e-5 {
        ((frame_f - f0.frame as f32) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let (p0, q0) = to_rh(f0);
    let (p1, q1) = to_rh(f1);
    let tx = f1.interp_x.eval(u);
    let ty = f1.interp_y.eval(u);
    let tz = f1.interp_z.eval(u);
    let tr = f1.interp_r.eval(u);

    let pos = Vec3::new(
        p0.x + (p1.x - p0.x) * tx,
        p0.y + (p1.y - p0.y) * ty,
        p0.z + (p1.z - p0.z) * tz,
    );
    let rot = q0.slerp(q1, tr).normalize();
    (pos, rot)
}

fn build_topo_order(bones: &[BoneState]) -> Vec<usize> {
    let n = bones.len();
    let mut visited = vec![0u8; n];
    let mut order = Vec::with_capacity(n);

    fn visit(idx: usize, bones: &[BoneState], visited: &mut [u8], order: &mut Vec<usize>) {
        if visited[idx] != 0 {
            return;
        }
        visited[idx] = 1;
        let p = bones[idx].parent_index;
        if p >= 0 && (p as usize) < bones.len() {
            visit(p as usize, bones, visited, order);
        }
        visited[idx] = 2;
        order.push(idx);
    }

    for i in 0..n {
        visit(i, bones, &mut visited, &mut order);
    }
    order
}
