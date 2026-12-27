use std::collections::VecDeque;
use std::f32::consts::{PI, TAU};
use std::ops::Range;

use glam::{EulerRot, Mat3, Mat4, Quat, Vec3};
use mani_anim::{Bone, Pose, Skeleton, safe_normalize_quat};
use mani_core::Transform;

/// Hard upper bound on CCD iterations per IK chain.
pub const MAX_IK_LOOPS: u32 = 128;

const IK_DISTANCE_EPSILON_SQ: f32 = 1e-10;
const ANGLE_EPSILON: f32 = 1e-6;
const HINGE_EPSILON: f32 = 1e-5;

/// Single bone link in an MMD CCD IK chain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MmdIkLink {
    pub bone_index: u32,
    /// Optional right-handed `(min_rad, max_rad)` angular limits per axis `[x, y, z]`.
    pub angle_limits: Option<([f32; 3], [f32; 3])>,
}

/// MMD CCD IK chain definition in right-handed space.
#[derive(Debug, Clone, PartialEq)]
pub struct MmdIkChain {
    /// Target bone whose world position defines the IK goal.
    pub ik_bone_index: u32,
    /// End-effector bone moved toward `ik_bone_index`.
    pub effector_bone_index: u32,
    /// Maximum CCD iterations (capped at [`MAX_IK_LOOPS`]).
    pub loop_count: u32,
    /// Maximum rotation step per link iteration in radians.
    pub max_angle_rad: f32,
    /// PMX deform layer (evaluated in ascending order).
    pub layer: i32,
    /// When `true`, solved after physics write-back instead of before physics.
    pub after_physics: bool,
    /// Links ordered from child-most (nearest effector) to root-most.
    pub links: Vec<MmdIkLink>,
}

/// MMD append/inherit bone relationship.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MmdAppendBone {
    pub bone_index: u32,
    pub parent_bone_index: u32,
    pub factor: f32,
    pub inherit_rotation: bool,
    pub inherit_translation: bool,
    /// PMX deform layer (evaluated in ascending order).
    pub layer: i32,
    /// When `true`, evaluated after physics write-back instead of before physics.
    pub after_physics: bool,
    /// When `true`, inherits only the parent's local keyframe delta (before parent's own append/IK).
    pub inherit_local: bool,
}

#[derive(Debug, Clone, Copy)]
enum DeformOp {
    Append(usize),
    Ik(usize),
}

#[derive(Debug, Clone)]
struct LayerSlice {
    ops_range: Range<usize>,
    append_range: Range<usize>,
}

/// Pre-allocated solver for MMD append bones and CCD IK chains.
///
/// Allocates all scratch storage once in [`Self::new`] so [`Self::solve`],
/// [`Self::solve_before_physics`], and [`Self::solve_after_physics`] perform zero
/// per-frame heap allocations.
#[derive(Debug, Clone)]
pub struct MmdRigSolver {
    bone_count: usize,
    ik_chains: Vec<MmdIkChain>,
    enabled: Vec<bool>,
    append_bones: Vec<MmdAppendBone>,
    deform_ops: Vec<DeformOp>,
    before_layers: Vec<LayerSlice>,
    after_layers: Vec<LayerSlice>,
    link_effector_paths: Vec<u32>,
    link_effector_ranges: Vec<Range<usize>>,
    chain_link_offsets: Vec<usize>,
    chain_descendants: Vec<u32>,
    chain_descendant_ranges: Vec<Range<usize>>,
    scratch_local: Vec<Transform>,
    scratch_world: Vec<Mat4>,
    best_link_rotations: Vec<Quat>,
    prev_link_euler: Vec<Vec3>,
    modified_bones: Vec<bool>,
    ik_modified_bones: Vec<bool>,
}

impl MmdRigSolver {
    /// Builds a solver and pre-allocates scratch buffers for `skeleton`.
    #[must_use]
    pub fn new(
        skeleton: &Skeleton,
        ik_chains: Vec<MmdIkChain>,
        append_bones: Vec<MmdAppendBone>,
    ) -> Self {
        let bone_count = skeleton.bone_count();
        let enabled = vec![true; ik_chains.len()];
        let (sorted_append, deform_ops, before_layers, after_layers) =
            build_deform_schedule(skeleton, &ik_chains, append_bones);
        let (
            link_effector_paths,
            link_effector_ranges,
            chain_link_offsets,
            chain_descendants,
            chain_descendant_ranges,
            max_links,
        ) = build_link_tables(skeleton, &ik_chains);

        Self {
            bone_count,
            ik_chains,
            enabled,
            append_bones: sorted_append,
            deform_ops,
            before_layers,
            after_layers,
            link_effector_paths,
            link_effector_ranges,
            chain_link_offsets,
            chain_descendants,
            chain_descendant_ranges,
            scratch_local: vec![Transform::IDENTITY; bone_count],
            scratch_world: vec![Mat4::IDENTITY; bone_count],
            best_link_rotations: vec![Quat::IDENTITY; max_links],
            prev_link_euler: vec![Vec3::ZERO; max_links],
            modified_bones: vec![false; bone_count],
            ik_modified_bones: vec![false; bone_count],
        }
    }

    #[inline]
    #[must_use]
    pub fn ik_chains(&self) -> &[MmdIkChain] {
        &self.ik_chains
    }

    #[inline]
    #[must_use]
    pub fn append_bones(&self) -> &[MmdAppendBone] {
        &self.append_bones
    }

    /// Returns whether the IK chain at `chain_index` is currently enabled.
    #[inline]
    #[must_use]
    pub fn is_ik_enabled(&self, chain_index: usize) -> bool {
        self.enabled.get(chain_index).copied().unwrap_or(false)
    }

    /// Enables or disables the IK chain at `chain_index`, returning `false` if out of bounds.
    pub fn set_ik_enabled(&mut self, chain_index: usize, enabled: bool) -> bool {
        let Some(slot) = self.enabled.get_mut(chain_index) else {
            return false;
        };
        *slot = enabled;
        true
    }

    /// Enables or disables all IK chains whose `ik_bone_index` equals `bone_index`.
    ///
    /// Returns `true` if at least one chain matched `bone_index`.
    pub fn set_ik_enabled_by_bone(&mut self, bone_index: usize, enabled: bool) -> bool {
        let Ok(bone_u32) = u32::try_from(bone_index) else {
            return false;
        };
        let mut matched = false;
        for (idx, chain) in self.ik_chains.iter().enumerate() {
            if chain.ik_bone_index == bone_u32 {
                self.enabled[idx] = enabled;
                matched = true;
            }
        }
        matched
    }

    /// Evaluates pre-physics append bones and CCD IK chains in ascending PMX deform layer order.
    pub fn solve_before_physics(&mut self, skeleton: &Skeleton, pose: &mut Pose) {
        self.solve_phase(skeleton, pose, false, true);
    }

    /// Evaluates post-physics append bones and CCD IK chains in ascending PMX deform layer order.
    pub fn solve_after_physics(&mut self, skeleton: &Skeleton, pose: &mut Pose) {
        self.solve_phase(skeleton, pose, true, false);
    }

    /// Evaluates both pre-physics and post-physics deform layers, then updates world matrices.
    ///
    /// Performs zero heap allocations when `skeleton` and `pose` match the bone count used
    /// to construct the solver.
    pub fn solve(&mut self, skeleton: &Skeleton, pose: &mut Pose) {
        self.solve_before_physics(skeleton, pose);
        self.solve_after_physics(skeleton, pose);
    }

    fn solve_phase(
        &mut self,
        skeleton: &Skeleton,
        pose: &mut Pose,
        after_physics: bool,
        compute_if_empty: bool,
    ) {
        if self.bone_count == 0
            || skeleton.bone_count() != self.bone_count
            || pose.bone_count() != self.bone_count
        {
            return;
        }
        let layer_count = if after_physics {
            self.after_layers.len()
        } else {
            self.before_layers.len()
        };
        if layer_count == 0 {
            if compute_if_empty {
                pose.compute_matrices(skeleton);
            }
            return;
        }

        let bones = skeleton.bones();
        let topo_order = skeleton.topo_order();

        self.scratch_local.copy_from_slice(pose.local_transforms());
        self.modified_bones.fill(false);
        self.ik_modified_bones.fill(false);

        let mut world_valid = false;
        for layer_idx in 0..layer_count {
            let (ops_range, append_range) = if after_physics {
                let slice = &self.after_layers[layer_idx];
                (slice.ops_range.clone(), slice.append_range.clone())
            } else {
                let slice = &self.before_layers[layer_idx];
                (slice.ops_range.clone(), slice.append_range.clone())
            };

            let mut any_ik_ran = false;
            for op_idx in ops_range {
                match self.deform_ops[op_idx] {
                    DeformOp::Append(append_idx) => {
                        apply_single_append(
                            &self.append_bones[append_idx],
                            bones,
                            &self.scratch_local,
                            pose.local_transforms_mut(),
                            None,
                            &self.ik_modified_bones,
                        );
                        world_valid = false;
                    }
                    DeformOp::Ik(chain_idx) => {
                        if !self.enabled[chain_idx] {
                            continue;
                        }
                        if !world_valid {
                            compute_world_matrices(
                                bones,
                                topo_order,
                                pose.local_transforms(),
                                &mut self.scratch_world,
                            );
                            world_valid = true;
                        }
                        let link_base = self.chain_link_offsets[chain_idx];
                        let chain_desc_range = self.chain_descendant_ranges[chain_idx].clone();
                        solve_chain(
                            &self.ik_chains[chain_idx],
                            bones,
                            &self.link_effector_paths,
                            &self.link_effector_ranges[link_base..],
                            &self.chain_descendants[chain_desc_range],
                            pose.local_transforms_mut(),
                            &mut self.scratch_world,
                            &mut self.best_link_rotations,
                            &mut self.prev_link_euler,
                            &mut self.modified_bones,
                            &mut self.ik_modified_bones,
                        );
                        any_ik_ran = true;
                    }
                }
            }

            // Re-evaluate append bones in this layer whose parent was updated by a later IK bone.
            if any_ik_ran && !append_range.is_empty() {
                for append in &self.append_bones[append_range] {
                    apply_single_append(
                        append,
                        bones,
                        &self.scratch_local,
                        pose.local_transforms_mut(),
                        Some(&mut self.modified_bones),
                        &self.ik_modified_bones,
                    );
                }
                world_valid = false;
            }
        }

        pose.compute_matrices(skeleton);
    }
}

fn apply_single_append(
    append: &MmdAppendBone,
    bones: &[Bone],
    base_local: &[Transform],
    local: &mut [Transform],
    dirty_filter: Option<&mut [bool]>,
    ik_modified: &[bool],
) {
    let bone_count = bones.len();
    let bone_idx = append.bone_index as usize;
    let parent_idx = append.parent_bone_index as usize;
    if bone_idx >= bone_count || parent_idx >= bone_count || bone_idx == parent_idx {
        return;
    }
    if !append.factor.is_finite() || append.factor.abs() <= ANGLE_EPSILON {
        return;
    }

    if let Some(dirty) = dirty_filter {
        if append.inherit_local || !dirty[parent_idx] || ik_modified[bone_idx] {
            return;
        }
        // Reset from pre-append snapshot so IK-driven parents are not applied twice.
        local[bone_idx] = base_local[bone_idx];
        dirty[bone_idx] = true;
    }

    let parent_rest = bones[parent_idx].rest_local;
    let parent_curr = if append.inherit_local {
        base_local[parent_idx]
    } else {
        local[parent_idx]
    };

    if append.inherit_translation {
        let delta_pos = parent_curr.position - parent_rest.position;
        local[bone_idx].position += delta_pos * append.factor;
    }
    if append.inherit_rotation {
        let rest_rot = safe_normalize_quat(parent_rest.rotation);
        let curr_rot = safe_normalize_quat(parent_curr.rotation);
        let delta_rot = safe_normalize_quat(curr_rot * rest_rot.conjugate());
        let scaled_rot = scale_rotation(delta_rot, append.factor);
        // Post-multiply append rotation matching MMD and saba (r = r * append_rot).
        local[bone_idx].rotation = safe_normalize_quat(local[bone_idx].rotation * scaled_rot);
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_chain(
    chain: &MmdIkChain,
    bones: &[Bone],
    link_effector_paths: &[u32],
    link_effector_ranges: &[Range<usize>],
    chain_descendants: &[u32],
    local: &mut [Transform],
    world: &mut [Mat4],
    best_rotations: &mut [Quat],
    prev_euler: &mut [Vec3],
    modified_bones: &mut [bool],
    ik_modified_bones: &mut [bool],
) {
    let bone_count = bones.len();
    let ik_idx = chain.ik_bone_index as usize;
    let eff_idx = chain.effector_bone_index as usize;
    let link_count = chain.links.len();
    if ik_idx >= bone_count || eff_idx >= bone_count || link_count == 0 {
        return;
    }

    let loops = chain.loop_count.min(MAX_IK_LOOPS);
    let max_angle = if chain.max_angle_rad.is_finite() && chain.max_angle_rad > ANGLE_EPSILON {
        chain.max_angle_rad
    } else {
        return;
    };

    let target_pos = world[ik_idx].w_axis.truncate();
    let initial_eff_pos = world[eff_idx].w_axis.truncate();
    let mut best_dist_sq = (target_pos - initial_eff_pos).length_squared();
    if best_dist_sq <= IK_DISTANCE_EPSILON_SQ {
        return;
    }

    for (i, link) in chain.links.iter().enumerate() {
        let idx = link.bone_index as usize;
        if idx < bone_count {
            let rot = safe_normalize_quat(local[idx].rotation);
            best_rotations[i] = rot;
            let (rx, ry, rz) = rot.to_euler(EulerRot::XYZ);
            prev_euler[i] = Vec3::new(rx, ry, rz);
        }
    }

    let mut any_updated = false;
    for iter in 0..loops {
        for (link_i, link) in chain.links.iter().enumerate() {
            let link_idx = link.bone_index as usize;
            if link_idx >= bone_count || link_idx == eff_idx {
                continue;
            }
            let updated = step_ik_link(
                link,
                bones,
                eff_idx,
                target_pos,
                max_angle,
                iter == 0,
                local,
                world,
                &mut prev_euler[link_i],
            );
            if updated {
                any_updated = true;
                modified_bones[link_idx] = true;
                ik_modified_bones[link_idx] = true;
                let range = &link_effector_ranges[link_i];
                update_descendant_worlds(bones, &link_effector_paths[range.clone()], local, world);
            }
        }

        let eff_pos = world[eff_idx].w_axis.truncate();
        let dist_sq = (target_pos - eff_pos).length_squared();
        if dist_sq < best_dist_sq {
            best_dist_sq = dist_sq;
            for (i, link) in chain.links.iter().enumerate() {
                let idx = link.bone_index as usize;
                if idx < bone_count {
                    best_rotations[i] = local[idx].rotation;
                }
            }
            if best_dist_sq <= IK_DISTANCE_EPSILON_SQ {
                break;
            }
        } else if iter > 0 {
            // Roll back immediately when an iteration diverges, matching MMD and saba.
            for (i, link) in chain.links.iter().enumerate() {
                let idx = link.bone_index as usize;
                if idx < bone_count {
                    local[idx].rotation = best_rotations[i];
                }
            }
            break;
        }
    }

    if any_updated {
        update_descendant_worlds(bones, chain_descendants, local, world);
    }
}

#[allow(clippy::too_many_arguments)]
fn step_ik_link(
    link: &MmdIkLink,
    bones: &[Bone],
    eff_idx: usize,
    target_pos: Vec3,
    max_angle: f32,
    first_iter: bool,
    local: &mut [Transform],
    world: &[Mat4],
    prev_euler: &mut Vec3,
) -> bool {
    let link_idx = link.bone_index as usize;
    let link_pos = world[link_idx].w_axis.truncate();
    let eff_pos = world[eff_idx].w_axis.truncate();

    let to_eff_world = eff_pos - link_pos;
    let to_tgt_world = target_pos - link_pos;
    let eff_len_sq = to_eff_world.length_squared();
    let tgt_len_sq = to_tgt_world.length_squared();
    if eff_len_sq <= 1e-12 || tgt_len_sq <= 1e-12 {
        return false;
    }

    // Single-axis hinges use saba's SolvePlane to bend cleanly without gimbal lock or deadlock.
    if let Some(limits) = link.angle_limits
        && let Some(axis_idx) = single_free_axis(limits)
    {
        return step_ik_hinge_plane(
            link_idx,
            axis_idx,
            limits,
            to_eff_world,
            to_tgt_world,
            eff_len_sq,
            tgt_len_sq,
            max_angle,
            first_iter,
            local,
            world,
            prev_euler,
        );
    }

    let parent_rot = match bones[link_idx].parent {
        Some(parent_id) => extract_world_rotation(world[parent_id as usize]),
        None => Quat::IDENTITY,
    };
    let inv_parent_rot = parent_rot.conjugate();

    let dir_eff = (inv_parent_rot * to_eff_world) / eff_len_sq.sqrt();
    let dir_tgt = (inv_parent_rot * to_tgt_world) / tgt_len_sq.sqrt();
    let dot = dir_eff.dot(dir_tgt).clamp(-1.0, 1.0);

    let Some(delta_q) = compute_step_delta(dir_eff, dir_tgt, dot, max_angle) else {
        return false;
    };

    let current_rot = safe_normalize_quat(local[link_idx].rotation);
    let mut candidate = safe_normalize_quat(delta_q * current_rot);
    if let Some(limits) = link.angle_limits {
        candidate = clamp_link_rotation(candidate, limits, prev_euler);
    }

    local[link_idx].rotation = candidate;
    true
}

#[allow(clippy::too_many_arguments)]
fn step_ik_hinge_plane(
    link_idx: usize,
    axis_idx: usize,
    limits: ([f32; 3], [f32; 3]),
    to_eff_world: Vec3,
    to_tgt_world: Vec3,
    eff_len_sq: f32,
    tgt_len_sq: f32,
    max_angle: f32,
    first_iter: bool,
    local: &mut [Transform],
    world: &[Mat4],
    prev_euler: &mut Vec3,
) -> bool {
    let (min, max) = limits;
    let axis = match axis_idx {
        0 => Vec3::X,
        1 => Vec3::Y,
        _ => Vec3::Z,
    };

    let inv_link_rot = extract_world_rotation(world[link_idx]).conjugate();
    let dir_eff = (inv_link_rot * to_eff_world) / eff_len_sq.sqrt();
    let dir_tgt = (inv_link_rot * to_tgt_world) / tgt_len_sq.sqrt();
    let dot = dir_eff.dot(dir_tgt).clamp(-1.0, 1.0);
    let mut angle = dot.acos().min(max_angle);

    // On a collinear straight limb with a closer target, seed the bend using max_angle.
    if first_iter && angle <= ANGLE_EPSILON && tgt_len_sq < eff_len_sq {
        angle = max_angle.min(0.25);
    }
    if angle <= ANGLE_EPSILON {
        return false;
    }

    let dot_pos = (Quat::from_axis_angle(axis, angle) * dir_eff).dot(dir_tgt);
    let dot_neg = (Quat::from_axis_angle(axis, -angle) * dir_eff).dot(dir_tgt);

    let cur_angle = match axis_idx {
        0 => prev_euler.x,
        1 => prev_euler.y,
        _ => prev_euler.z,
    };
    let mut new_angle = if dot_pos >= dot_neg {
        cur_angle + angle
    } else {
        cur_angle - angle
    };

    // On iteration 0, flip sign when the bend falls outside [min, max] (saba SolvePlane).
    let lo = min[axis_idx];
    let hi = max[axis_idx];
    if first_iter && (new_angle < lo || new_angle > hi) {
        if -new_angle > lo && -new_angle < hi {
            new_angle = -new_angle;
        } else {
            let mid = 0.5 * (lo + hi);
            if (mid - new_angle).abs() > (mid + new_angle).abs() {
                new_angle = -new_angle;
            }
        }
    }

    let clamped = new_angle.clamp(lo, hi);
    let mut euler = min;
    euler[axis_idx] = clamped;
    *prev_euler = Vec3::from_array(euler);

    let rot = if axis_idx == 0 && min[1].abs() <= ANGLE_EPSILON && min[2].abs() <= ANGLE_EPSILON {
        Quat::from_rotation_x(clamped)
    } else if axis_idx == 1 && min[0].abs() <= ANGLE_EPSILON && min[2].abs() <= ANGLE_EPSILON {
        Quat::from_rotation_y(clamped)
    } else if axis_idx == 2 && min[0].abs() <= ANGLE_EPSILON && min[1].abs() <= ANGLE_EPSILON {
        Quat::from_rotation_z(clamped)
    } else {
        safe_normalize_quat(Quat::from_euler(
            EulerRot::XYZ,
            euler[0],
            euler[1],
            euler[2],
        ))
    };

    local[link_idx].rotation = rot;
    true
}

#[inline]
fn single_free_axis(limits: ([f32; 3], [f32; 3])) -> Option<usize> {
    let (min, max) = limits;
    let free = [
        (max[0] - min[0]).abs() > HINGE_EPSILON,
        (max[1] - min[1]).abs() > HINGE_EPSILON,
        (max[2] - min[2]).abs() > HINGE_EPSILON,
    ];
    let free_count = usize::from(free[0]) + usize::from(free[1]) + usize::from(free[2]);
    if free_count != 1 {
        return None;
    }
    if free[0] {
        Some(0)
    } else if free[1] {
        Some(1)
    } else {
        Some(2)
    }
}

fn compute_step_delta(dir_eff: Vec3, dir_tgt: Vec3, dot: f32, max_angle: f32) -> Option<Quat> {
    let angle = dot.acos();
    if angle <= ANGLE_EPSILON {
        return None;
    }

    let cross = dir_eff.cross(dir_tgt);
    let axis = if cross.length_squared() > 1e-12 {
        cross.normalize()
    } else if dot < -0.9999 {
        dir_eff.any_orthonormal_vector()
    } else {
        return None;
    };

    let clamped_angle = angle.min(max_angle);
    Some(Quat::from_axis_angle(axis, clamped_angle))
}

fn clamp_link_rotation(rot: Quat, limits: ([f32; 3], [f32; 3]), prev_euler: &mut Vec3) -> Quat {
    let (min, max) = limits;
    let free = [
        (max[0] - min[0]).abs() > HINGE_EPSILON,
        (max[1] - min[1]).abs() > HINGE_EPSILON,
        (max[2] - min[2]).abs() > HINGE_EPSILON,
    ];
    let free_count = usize::from(free[0]) + usize::from(free[1]) + usize::from(free[2]);

    if free_count == 0 {
        *prev_euler = Vec3::from_array(min);
        return safe_normalize_quat(Quat::from_euler(EulerRot::XYZ, min[0], min[1], min[2]));
    }

    // Single-axis hinges use swing-twist extraction to avoid Euler gimbal lock at +-90 deg.
    if free_count == 1 {
        let axis_idx = if free[0] {
            0
        } else if free[1] {
            1
        } else {
            2
        };
        let raw_angle = extract_axis_twist(rot, axis_idx);
        let prev_val = match axis_idx {
            0 => prev_euler.x,
            1 => prev_euler.y,
            _ => prev_euler.z,
        };
        let continuous = unwrap_angle_near(raw_angle, prev_val);
        let clamped = continuous.clamp(min[axis_idx], max[axis_idx]);
        let mut euler = min;
        euler[axis_idx] = clamped;
        *prev_euler = Vec3::from_array(euler);

        if axis_idx == 0 && min[1].abs() <= ANGLE_EPSILON && min[2].abs() <= ANGLE_EPSILON {
            return Quat::from_rotation_x(clamped);
        }
        if axis_idx == 1 && min[0].abs() <= ANGLE_EPSILON && min[2].abs() <= ANGLE_EPSILON {
            return Quat::from_rotation_y(clamped);
        }
        if axis_idx == 2 && min[0].abs() <= ANGLE_EPSILON && min[1].abs() <= ANGLE_EPSILON {
            return Quat::from_rotation_z(clamped);
        }
        return safe_normalize_quat(Quat::from_euler(
            EulerRot::XYZ,
            euler[0],
            euler[1],
            euler[2],
        ));
    }

    // Multi-axis limits: disambiguate equivalent XYZ Euler triplets against previous frame.
    let (rx, ry, rz) = safe_normalize_quat(rot).to_euler(EulerRot::XYZ);
    let cand_a = Vec3::new(
        unwrap_angle_near(rx, prev_euler.x),
        unwrap_angle_near(ry, prev_euler.y),
        unwrap_angle_near(rz, prev_euler.z),
    );
    let cand_b = Vec3::new(
        unwrap_angle_near(wrap_pi(rx + PI), prev_euler.x),
        unwrap_angle_near(wrap_pi(PI - ry), prev_euler.y),
        unwrap_angle_near(wrap_pi(rz + PI), prev_euler.z),
    );
    let chosen =
        if (cand_a - *prev_euler).length_squared() <= (cand_b - *prev_euler).length_squared() {
            cand_a
        } else {
            cand_b
        };

    let clamped = Vec3::new(
        chosen.x.clamp(min[0], max[0]),
        chosen.y.clamp(min[1], max[1]),
        chosen.z.clamp(min[2], max[2]),
    );
    *prev_euler = clamped;
    safe_normalize_quat(Quat::from_euler(
        EulerRot::XYZ,
        clamped.x,
        clamped.y,
        clamped.z,
    ))
}

#[inline]
fn extract_axis_twist(q: Quat, axis: usize) -> f32 {
    let q = safe_normalize_quat(q);
    let component = match axis {
        0 => q.x,
        1 => q.y,
        _ => q.z,
    };
    let len_sq = component * component + q.w * q.w;
    if len_sq <= 1e-12 {
        0.0
    } else {
        2.0 * component.atan2(q.w)
    }
}

#[inline]
fn unwrap_angle_near(angle: f32, reference: f32) -> f32 {
    let mut delta = (angle - reference) % TAU;
    if delta > PI {
        delta -= TAU;
    } else if delta < -PI {
        delta += TAU;
    }
    reference + delta
}

#[inline]
fn wrap_pi(angle: f32) -> f32 {
    let mut wrapped = (angle + PI) % TAU;
    if wrapped < 0.0 {
        wrapped += TAU;
    }
    wrapped - PI
}

/// Scales a quaternion rotation by an arbitrary finite factor (including negative values).
#[inline]
pub(crate) fn scale_rotation(rot: Quat, factor: f32) -> Quat {
    if !factor.is_finite() || factor.abs() <= ANGLE_EPSILON {
        return Quat::IDENTITY;
    }
    let mut q = safe_normalize_quat(rot);
    if q.w < 0.0 {
        q = -q;
    }
    let (axis, angle) = q.to_axis_angle();
    if angle.abs() <= ANGLE_EPSILON || !axis.is_finite() {
        return Quat::IDENTITY;
    }
    safe_normalize_quat(Quat::from_axis_angle(axis, angle * factor))
}

#[inline]
fn extract_world_rotation(mat: Mat4) -> Quat {
    let x = mat.x_axis.truncate().try_normalize().unwrap_or(Vec3::X);
    let y = mat.y_axis.truncate().try_normalize().unwrap_or(Vec3::Y);
    let z = mat.z_axis.truncate().try_normalize().unwrap_or(Vec3::Z);
    safe_normalize_quat(Quat::from_mat3(&Mat3::from_cols(x, y, z)))
}

#[inline]
fn transform_to_mat4(t: Transform) -> Mat4 {
    Mat4::from_scale_rotation_translation(t.scale, safe_normalize_quat(t.rotation), t.position)
}

fn compute_world_matrices(
    bones: &[Bone],
    topo_order: &[u32],
    local: &[Transform],
    world: &mut [Mat4],
) {
    assert_eq!(bones.len(), topo_order.len());
    assert_eq!(bones.len(), local.len());
    assert_eq!(bones.len(), world.len());

    for &bone_id in topo_order {
        let idx = bone_id as usize;
        let local_mat = transform_to_mat4(local[idx]);
        world[idx] = match bones[idx].parent {
            Some(parent_id) => world[parent_id as usize] * local_mat,
            None => local_mat,
        };
    }
}

fn update_descendant_worlds(
    bones: &[Bone],
    descendants: &[u32],
    local: &[Transform],
    world: &mut [Mat4],
) {
    for &bone_id in descendants {
        let idx = bone_id as usize;
        let local_mat = transform_to_mat4(local[idx]);
        world[idx] = match bones[idx].parent {
            Some(parent_id) => world[parent_id as usize] * local_mat,
            None => local_mat,
        };
    }
}

fn build_deform_schedule(
    skeleton: &Skeleton,
    ik_chains: &[MmdIkChain],
    append_bones: Vec<MmdAppendBone>,
) -> (
    Vec<MmdAppendBone>,
    Vec<DeformOp>,
    Vec<LayerSlice>,
    Vec<LayerSlice>,
) {
    use std::collections::BTreeMap;

    let mut before_map: BTreeMap<i32, (Vec<MmdAppendBone>, Vec<usize>)> = BTreeMap::new();
    let mut after_map: BTreeMap<i32, (Vec<MmdAppendBone>, Vec<usize>)> = BTreeMap::new();

    for append in append_bones {
        let map = if append.after_physics {
            &mut after_map
        } else {
            &mut before_map
        };
        map.entry(append.layer).or_default().0.push(append);
    }

    for (chain_idx, chain) in ik_chains.iter().enumerate() {
        let map = if chain.after_physics {
            &mut after_map
        } else {
            &mut before_map
        };
        map.entry(chain.layer).or_default().1.push(chain_idx);
    }

    let mut sorted_append = Vec::new();
    let mut deform_ops = Vec::new();
    let mut before_layers = Vec::with_capacity(before_map.len());
    let mut after_layers = Vec::with_capacity(after_map.len());

    for (_, (layer_appends, layer_iks)) in before_map {
        let slice = push_layer_ops(
            skeleton,
            ik_chains,
            layer_appends,
            layer_iks,
            &mut sorted_append,
            &mut deform_ops,
        );
        before_layers.push(slice);
    }

    for (_, (layer_appends, layer_iks)) in after_map {
        let slice = push_layer_ops(
            skeleton,
            ik_chains,
            layer_appends,
            layer_iks,
            &mut sorted_append,
            &mut deform_ops,
        );
        after_layers.push(slice);
    }

    (sorted_append, deform_ops, before_layers, after_layers)
}

fn push_layer_ops(
    skeleton: &Skeleton,
    ik_chains: &[MmdIkChain],
    layer_appends: Vec<MmdAppendBone>,
    layer_iks: Vec<usize>,
    sorted_append: &mut Vec<MmdAppendBone>,
    deform_ops: &mut Vec<DeformOp>,
) -> LayerSlice {
    let append_start = sorted_append.len();
    let ordered_appends = sort_append_bones(skeleton, layer_appends);
    sorted_append.extend(ordered_appends);
    let append_end = sorted_append.len();

    // Interleave append and IK ops by PMX bone index within the same layer (saba stable_sort order).
    let mut keyed: Vec<(u32, u8, usize, DeformOp)> =
        Vec::with_capacity((append_end - append_start) + layer_iks.len());
    for (seq, append_idx) in (append_start..append_end).enumerate() {
        let bone_idx = sorted_append[append_idx].bone_index;
        keyed.push((bone_idx, 0, seq, DeformOp::Append(append_idx)));
    }
    for (seq, chain_idx) in layer_iks.into_iter().enumerate() {
        let bone_idx = ik_chains[chain_idx].ik_bone_index;
        keyed.push((bone_idx, 1, seq, DeformOp::Ik(chain_idx)));
    }
    keyed.sort_by_key(|&(bone_idx, kind, seq, _)| (bone_idx, kind, seq));

    let ops_start = deform_ops.len();
    for (_, _, _, op) in keyed {
        deform_ops.push(op);
    }
    let ops_end = deform_ops.len();

    LayerSlice {
        ops_range: ops_start..ops_end,
        append_range: append_start..append_end,
    }
}

/// Topologically orders append bones so `parent_bone_index` is evaluated before `bone_index`.
fn sort_append_bones(skeleton: &Skeleton, append_bones: Vec<MmdAppendBone>) -> Vec<MmdAppendBone> {
    let count = append_bones.len();
    if count <= 1 {
        return append_bones;
    }

    let bone_count = skeleton.bone_count();
    let mut bone_to_append = vec![None::<usize>; bone_count];
    for (idx, item) in append_bones.iter().enumerate() {
        let bone_idx = item.bone_index as usize;
        if bone_idx < bone_count {
            bone_to_append[bone_idx] = Some(idx);
        }
    }

    let mut in_degree = vec![0usize; count];
    let mut dependents = vec![Vec::<usize>::new(); count];
    for (idx, item) in append_bones.iter().enumerate() {
        let parent_idx = item.parent_bone_index as usize;
        if parent_idx < bone_count
            && let Some(parent_entry) = bone_to_append[parent_idx]
            && parent_entry != idx
        {
            dependents[parent_entry].push(idx);
            in_degree[idx] += 1;
        }
    }

    let mut queue = VecDeque::with_capacity(count);
    for (idx, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            queue.push_back(idx);
        }
    }

    let mut visited = vec![false; count];
    let mut sorted = Vec::with_capacity(count);

    for _ in 0..count {
        for _ in 0..count {
            let Some(curr) = queue.pop_front() else {
                break;
            };
            if visited[curr] {
                continue;
            }
            visited[curr] = true;
            sorted.push(append_bones[curr]);
            for &dep in &dependents[curr] {
                in_degree[dep] = in_degree[dep].saturating_sub(1);
                if in_degree[dep] == 0 && !visited[dep] {
                    queue.push_back(dep);
                }
            }
        }
        if sorted.len() == count {
            break;
        }
        // Break any append-bone cycle deterministically.
        let Some(next) = visited.iter().position(|&v| !v) else {
            break;
        };
        queue.push_back(next);
    }

    sorted
}

type LinkTables = (
    Vec<u32>,
    Vec<Range<usize>>,
    Vec<usize>,
    Vec<u32>,
    Vec<Range<usize>>,
    usize,
);

fn build_link_tables(skeleton: &Skeleton, ik_chains: &[MmdIkChain]) -> LinkTables {
    let bone_count = skeleton.bone_count();
    let bones = skeleton.bones();
    let topo_order = skeleton.topo_order();

    let total_links: usize = ik_chains.iter().map(|c| c.links.len()).sum();
    let max_links = ik_chains.iter().map(|c| c.links.len()).max().unwrap_or(0);

    let mut link_effector_paths = Vec::new();
    let mut link_effector_ranges = Vec::with_capacity(total_links);
    let mut chain_offsets = Vec::with_capacity(ik_chains.len());
    let mut chain_descendants = Vec::new();
    let mut chain_descendant_ranges = Vec::with_capacity(ik_chains.len());

    let mut in_subtree = vec![false; bone_count];
    let mut on_path = vec![false; bone_count];
    let mut in_chain_subtree = vec![false; bone_count];

    for chain in ik_chains {
        chain_offsets.push(link_effector_ranges.len());
        in_chain_subtree.fill(false);

        for link in &chain.links {
            let start = link_effector_paths.len();
            let root_idx = link.bone_index as usize;
            if root_idx < bone_count {
                in_chain_subtree[root_idx] = true;
                in_subtree.fill(false);
                on_path.fill(false);
                in_subtree[root_idx] = true;

                for &bone_id in topo_order {
                    let idx = bone_id as usize;
                    if idx == root_idx || bones[idx].parent.is_some_and(|p| in_subtree[p as usize])
                    {
                        in_subtree[idx] = true;
                    }
                }

                // Mark only the compact ancestor paths from effector and sibling links up to root_idx.
                mark_path_to_root(
                    chain.effector_bone_index as usize,
                    root_idx,
                    bones,
                    &in_subtree,
                    &mut on_path,
                );
                for other_link in &chain.links {
                    mark_path_to_root(
                        other_link.bone_index as usize,
                        root_idx,
                        bones,
                        &in_subtree,
                        &mut on_path,
                    );
                }
                on_path[root_idx] = true;

                for &bone_id in topo_order {
                    let idx = bone_id as usize;
                    if in_subtree[idx] && on_path[idx] {
                        link_effector_paths.push(bone_id);
                    }
                }
            }
            link_effector_ranges.push(start..link_effector_paths.len());
        }

        let desc_start = chain_descendants.len();
        for &bone_id in topo_order {
            let idx = bone_id as usize;
            if in_chain_subtree[idx]
                || bones[idx]
                    .parent
                    .is_some_and(|p| in_chain_subtree[p as usize])
            {
                in_chain_subtree[idx] = true;
                chain_descendants.push(bone_id);
            }
        }
        chain_descendant_ranges.push(desc_start..chain_descendants.len());
    }

    (
        link_effector_paths,
        link_effector_ranges,
        chain_offsets,
        chain_descendants,
        chain_descendant_ranges,
        max_links,
    )
}

fn mark_path_to_root(
    start_idx: usize,
    root_idx: usize,
    bones: &[Bone],
    in_subtree: &[bool],
    on_path: &mut [bool],
) {
    let mut cursor = start_idx;
    for _ in 0..bones.len() {
        if cursor >= bones.len() || !in_subtree[cursor] {
            break;
        }
        on_path[cursor] = true;
        if cursor == root_idx {
            break;
        }
        let Some(parent_id) = bones[cursor].parent else {
            break;
        };
        cursor = parent_id as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bone(name: &str, parent: Option<u32>, pos: Vec3, world_pos: Vec3) -> Bone {
        Bone {
            name: name.to_owned(),
            parent,
            rest_local: Transform::from_position(pos),
            inverse_bind: Mat4::from_translation(-world_pos),
        }
    }

    #[test]
    fn two_bone_ccd_ik_reaches_target_and_respects_hinge_limits() {
        // Vertical 2-bone leg: hip (0,2,0) -> knee (0,1,0) -> foot (0,0,0), plus IK target bone.
        let bones = vec![
            make_bone(
                "hip",
                None,
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
            ),
            make_bone(
                "knee",
                Some(0),
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ),
            make_bone(
                "foot",
                Some(1),
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
            ),
            make_bone(
                "ik_target",
                None,
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
            ),
        ];
        let skeleton = Skeleton::new(bones);

        let knee_min = 0.05f32;
        let knee_max = 2.6f32;
        let chain = MmdIkChain {
            ik_bone_index: 3,
            effector_bone_index: 2,
            loop_count: 40,
            max_angle_rad: 0.5,
            layer: 0,
            after_physics: false,
            links: vec![
                MmdIkLink {
                    bone_index: 1,
                    angle_limits: Some(([knee_min, 0.0, 0.0], [knee_max, 0.0, 0.0])),
                },
                MmdIkLink {
                    bone_index: 0,
                    angle_limits: None,
                },
            ],
        };

        let mut solver = MmdRigSolver::new(&skeleton, vec![chain], Vec::new());
        let mut pose = Pose::from_skeleton(&skeleton);

        // Move IK target upward and slightly forward so the knee must bend past 90 deg or within range.
        let target = Vec3::new(0.0, 0.7, 0.4);
        pose.local_transforms_mut()[3].position = target;

        solver.solve(&skeleton, &mut pose);

        let foot_pos = pose.world_matrices()[2].w_axis.truncate();
        let error = (foot_pos - target).length();
        assert!(
            error < 1e-2,
            "foot did not reach target: foot={foot_pos:?}, target={target:?}, err={error}"
        );

        let knee_rot = pose.local_transforms()[1].rotation;
        let knee_x = extract_axis_twist(knee_rot, 0);
        assert!(
            knee_x >= knee_min - 1e-4 && knee_x <= knee_max + 1e-4,
            "knee X angle {knee_x} outside [{knee_min}, {knee_max}]"
        );
        // Y and Z components of the knee hinge must stay locked to zero.
        assert!(knee_rot.y.abs() < 1e-4);
        assert!(knee_rot.z.abs() < 1e-4);
    }

    #[test]
    fn append_bone_inherits_partial_rotation_and_translation_in_topo_order() {
        // Chain: driver (0) -> mid_append (1, 0.5) -> leaf_append (2, 0.5), given out of order.
        let bones = vec![
            make_bone("driver", None, Vec3::ZERO, Vec3::ZERO),
            make_bone(
                "mid",
                None,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
            ),
            make_bone(
                "leaf",
                None,
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
            ),
        ];
        let skeleton = Skeleton::new(bones);

        let append_bones = vec![
            MmdAppendBone {
                bone_index: 2,
                parent_bone_index: 1,
                factor: 0.5,
                inherit_rotation: true,
                inherit_translation: true,
                layer: 0,
                after_physics: false,
                inherit_local: false,
            },
            MmdAppendBone {
                bone_index: 1,
                parent_bone_index: 0,
                factor: 0.5,
                inherit_rotation: true,
                inherit_translation: true,
                layer: 0,
                after_physics: false,
                inherit_local: false,
            },
        ];

        let mut solver = MmdRigSolver::new(&skeleton, Vec::new(), append_bones);
        let mut pose = Pose::from_skeleton(&skeleton);

        pose.local_transforms_mut()[0].position = Vec3::new(0.0, 4.0, 0.0);
        pose.local_transforms_mut()[0].rotation = Quat::from_rotation_y(1.0);

        solver.solve(&skeleton, &mut pose);

        // mid inherits 0.5 of driver -> +2.0 Y, 0.5 rad Y.
        let mid_pos = pose.local_transforms()[1].position;
        assert!((mid_pos - Vec3::new(1.0, 2.0, 0.0)).length() < 1e-5);
        let mid_y = extract_axis_twist(pose.local_transforms()[1].rotation, 1);
        assert!((mid_y - 0.5).abs() < 1e-5);

        // leaf inherits 0.5 of mid -> +1.0 Y, 0.25 rad Y.
        let leaf_pos = pose.local_transforms()[2].position;
        assert!((leaf_pos - Vec3::new(2.0, 1.0, 0.0)).length() < 1e-5);
        let leaf_y = extract_axis_twist(pose.local_transforms()[2].rotation, 1);
        assert!((leaf_y - 0.25).abs() < 1e-5);
    }

    #[test]
    fn deform_layers_and_phases_interleave_append_and_ik_and_respect_toggles() {
        // Bone 0: root driver
        // Bone 1: append target (layer 0, before physics) -> moves IK target bone 4
        // Bone 2: arm base -> Bone 3: arm tip (effector)
        // Bone 4: IK target (inherits translation from bone 0 at layer 0)
        // Bone 5: post-physics append bone following bone 0
        let bones = vec![
            make_bone("driver", None, Vec3::ZERO, Vec3::ZERO),
            make_bone("arm_base", None, Vec3::ZERO, Vec3::ZERO),
            make_bone(
                "arm_tip",
                Some(1),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ),
            make_bone(
                "ik_target",
                None,
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ),
            make_bone("after_phys_child", None, Vec3::ZERO, Vec3::ZERO),
        ];
        let skeleton = Skeleton::new(bones);

        let appends = vec![
            MmdAppendBone {
                bone_index: 3,
                parent_bone_index: 0,
                factor: 1.0,
                inherit_rotation: false,
                inherit_translation: true,
                layer: 0,
                after_physics: false,
                inherit_local: false,
            },
            MmdAppendBone {
                bone_index: 4,
                parent_bone_index: 0,
                factor: 1.0,
                inherit_rotation: false,
                inherit_translation: true,
                layer: 0,
                after_physics: true,
                inherit_local: false,
            },
        ];

        // Layer 1 IK must see layer 0 append bone's updated target position.
        let chains = vec![MmdIkChain {
            ik_bone_index: 3,
            effector_bone_index: 2,
            loop_count: 20,
            max_angle_rad: 1.0,
            layer: 1,
            after_physics: false,
            links: vec![MmdIkLink {
                bone_index: 1,
                angle_limits: None,
            }],
        }];

        let mut solver = MmdRigSolver::new(&skeleton, chains, appends);
        let mut pose = Pose::from_skeleton(&skeleton);
        // Shift driver by (+1, -1, 0) so ik_target moves to (1, 0, 0).
        pose.local_transforms_mut()[0].position = Vec3::new(1.0, -1.0, 0.0);

        // Disable IK first: arm_tip stays at (0, 1, 0), after_phys_child stays at 0.
        assert!(solver.set_ik_enabled_by_bone(3, false));
        assert!(!solver.is_ik_enabled(0));
        solver.solve_before_physics(&skeleton, &mut pose);
        assert!(
            (pose.world_matrices()[2].w_axis.truncate() - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-5
        );
        assert!((pose.local_transforms()[4].position - Vec3::ZERO).length() < 1e-5);

        // Enable IK and re-solve before physics: arm_tip reaches (1, 0, 0).
        pose.reset_to_rest(&skeleton);
        pose.local_transforms_mut()[0].position = Vec3::new(1.0, -1.0, 0.0);
        assert!(solver.set_ik_enabled(0, true));
        solver.solve_before_physics(&skeleton, &mut pose);
        assert!(
            (pose.world_matrices()[2].w_axis.truncate() - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-2
        );
        assert!((pose.local_transforms()[4].position - Vec3::ZERO).length() < 1e-5);

        // After physics phase now updates bone 4.
        solver.solve_after_physics(&skeleton, &mut pose);
        assert!((pose.local_transforms()[4].position - Vec3::new(1.0, -1.0, 0.0)).length() < 1e-5);
    }

    #[test]
    fn inherit_local_reads_pre_append_parent_and_postmultiplies_rotation() {
        let bones = vec![
            make_bone("grand", None, Vec3::ZERO, Vec3::ZERO),
            make_bone("parent", None, Vec3::ZERO, Vec3::ZERO),
            make_bone("child_local", None, Vec3::ZERO, Vec3::ZERO),
        ];
        let skeleton = Skeleton::new(bones);

        let appends = vec![
            MmdAppendBone {
                bone_index: 1,
                parent_bone_index: 0,
                factor: 1.0,
                inherit_rotation: false,
                inherit_translation: true,
                layer: 0,
                after_physics: false,
                inherit_local: false,
            },
            MmdAppendBone {
                bone_index: 2,
                parent_bone_index: 1,
                factor: 1.0,
                inherit_rotation: true,
                inherit_translation: true,
                layer: 0,
                after_physics: false,
                inherit_local: true,
            },
        ];

        let mut solver = MmdRigSolver::new(&skeleton, Vec::new(), appends);
        let mut pose = Pose::from_skeleton(&skeleton);
        pose.local_transforms_mut()[0].position = Vec3::new(5.0, 0.0, 0.0);
        pose.local_transforms_mut()[1].position = Vec3::new(0.0, 2.0, 0.0);
        let parent_rot = Quat::from_rotation_x(0.5);
        let child_own_rot = Quat::from_rotation_y(0.7);
        pose.local_transforms_mut()[1].rotation = parent_rot;
        pose.local_transforms_mut()[2].rotation = child_own_rot;

        solver.solve(&skeleton, &mut pose);

        // child_local ignores grand's +5 X (only inherits parent's own +2 Y).
        assert!((pose.local_transforms()[2].position - Vec3::new(0.0, 2.0, 0.0)).length() < 1e-5);
        // Post-multiplied rotation matching MMD and saba: child_own_rot * scaled_rot.
        let expected_rot = safe_normalize_quat(child_own_rot * parent_rot);
        assert!(pose.local_transforms()[2].rotation.dot(expected_rot).abs() > 0.9999);
    }

    #[test]
    fn hinge_singularity_nudge_breaks_clamped_straight_knee() {
        let bones = vec![
            make_bone(
                "hip",
                None,
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
            ),
            make_bone(
                "knee",
                Some(0),
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ),
            make_bone(
                "foot",
                Some(1),
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
            ),
            make_bone("ik_target", None, Vec3::ZERO, Vec3::ZERO),
        ];
        let skeleton = Skeleton::new(bones);

        let chain = MmdIkChain {
            ik_bone_index: 3,
            effector_bone_index: 2,
            loop_count: 40,
            max_angle_rad: 0.5,
            layer: 0,
            after_physics: false,
            links: vec![
                MmdIkLink {
                    bone_index: 1,
                    angle_limits: Some(([0.0, 0.0, 0.0], [2.6, 0.0, 0.0])),
                },
                MmdIkLink {
                    bone_index: 0,
                    angle_limits: None,
                },
            ],
        };

        let mut solver = MmdRigSolver::new(&skeleton, vec![chain], Vec::new());
        let mut pose = Pose::from_skeleton(&skeleton);
        // Place target closer and slightly behind (-Z) so naive rotation tries to bend
        // knee negative (clamped back to 0.0); singularity nudge must still bend it.
        let target = Vec3::new(0.0, 0.6, -0.02);
        pose.local_transforms_mut()[3].position = target;

        solver.solve(&skeleton, &mut pose);

        let foot_pos = pose.world_matrices()[2].w_axis.truncate();
        assert!(
            (foot_pos - target).length() < 5e-2,
            "foot stayed stuck on straight hinge: foot={foot_pos:?}, target={target:?}"
        );
    }
}
