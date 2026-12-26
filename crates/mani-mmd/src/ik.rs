use std::collections::VecDeque;
use std::f32::consts::{PI, TAU};
use std::ops::Range;

use glam::{EulerRot, Mat3, Mat4, Quat, Vec3};
use mani_anim::{Bone, Pose, Skeleton, safe_normalize_quat};
use mani_core::Transform;

/// Hard upper bound on CCD iterations per IK chain.
pub const MAX_IK_LOOPS: u32 = 64;

const IK_DISTANCE_EPSILON_SQ: f32 = 1e-10;
const ANGLE_EPSILON: f32 = 1e-6;
const HINGE_EPSILON: f32 = 1e-5;
const SINGULAR_NUDGE_RAD: f32 = 0.05;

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
}

/// Pre-allocated solver for MMD append bones and CCD IK chains.
///
/// Allocates all scratch storage once in [`Self::new`] so [`Self::solve`] performs zero
/// per-frame heap allocations.
#[derive(Debug, Clone)]
pub struct MmdRigSolver {
    bone_count: usize,
    ik_chains: Vec<MmdIkChain>,
    append_bones: Vec<MmdAppendBone>,
    link_descendants: Vec<u32>,
    link_descendant_ranges: Vec<Range<usize>>,
    chain_link_offsets: Vec<usize>,
    scratch_local: Vec<Transform>,
    scratch_world: Vec<Mat4>,
    best_link_rotations: Vec<Quat>,
    prev_link_euler: Vec<Vec3>,
    modified_bones: Vec<bool>,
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
        let sorted_append = sort_append_bones(skeleton, append_bones);
        let (link_descendants, link_descendant_ranges, chain_link_offsets, max_links) =
            build_link_descendant_tables(skeleton, &ik_chains);

        Self {
            bone_count,
            ik_chains,
            append_bones: sorted_append,
            link_descendants,
            link_descendant_ranges,
            chain_link_offsets,
            scratch_local: vec![Transform::IDENTITY; bone_count],
            scratch_world: vec![Mat4::IDENTITY; bone_count],
            best_link_rotations: vec![Quat::IDENTITY; max_links],
            prev_link_euler: vec![Vec3::ZERO; max_links],
            modified_bones: vec![false; bone_count],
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

    /// Evaluates append bones and CCD IK chains in place, then updates world and skin matrices.
    ///
    /// Performs zero heap allocations when `skeleton` and `pose` match the bone count used
    /// to construct the solver.
    pub fn solve(&mut self, skeleton: &Skeleton, pose: &mut Pose) {
        if self.bone_count == 0
            || skeleton.bone_count() != self.bone_count
            || pose.bone_count() != self.bone_count
        {
            return;
        }
        if self.ik_chains.is_empty() && self.append_bones.is_empty() {
            pose.compute_matrices(skeleton);
            return;
        }

        let bones = skeleton.bones();
        let topo_order = skeleton.topo_order();

        self.scratch_local.copy_from_slice(pose.local_transforms());
        self.modified_bones.fill(false);

        apply_append_pass(
            &self.append_bones,
            bones,
            &self.scratch_local,
            pose.local_transforms_mut(),
            None,
        );

        compute_world_matrices(
            bones,
            topo_order,
            pose.local_transforms(),
            &mut self.scratch_world,
        );

        for chain_idx in 0..self.ik_chains.len() {
            let link_base = self.chain_link_offsets[chain_idx];
            solve_chain(
                &self.ik_chains[chain_idx],
                bones,
                &self.link_descendants,
                &self.link_descendant_ranges[link_base..],
                pose.local_transforms_mut(),
                &mut self.scratch_world,
                &mut self.best_link_rotations,
                &mut self.prev_link_euler,
                &mut self.modified_bones,
            );
        }

        // Re-evaluate append bones whose parent (directly or transitively) was updated by IK.
        apply_append_pass(
            &self.append_bones,
            bones,
            &self.scratch_local,
            pose.local_transforms_mut(),
            Some(&mut self.modified_bones),
        );

        pose.compute_matrices(skeleton);
    }
}

fn apply_append_pass(
    append_bones: &[MmdAppendBone],
    bones: &[Bone],
    base_local: &[Transform],
    local: &mut [Transform],
    mut dirty_filter: Option<&mut [bool]>,
) {
    let bone_count = bones.len();
    for append in append_bones {
        let bone_idx = append.bone_index as usize;
        let parent_idx = append.parent_bone_index as usize;
        if bone_idx >= bone_count || parent_idx >= bone_count || bone_idx == parent_idx {
            continue;
        }
        if !append.factor.is_finite() || append.factor.abs() <= ANGLE_EPSILON {
            continue;
        }

        if let Some(dirty) = dirty_filter.as_deref_mut() {
            if !dirty[parent_idx] {
                continue;
            }
            // Reset from pre-append snapshot so IK-driven parents are not applied twice.
            local[bone_idx] = base_local[bone_idx];
            dirty[bone_idx] = true;
        }

        let parent_rest = bones[parent_idx].rest_local;
        let parent_curr = local[parent_idx];

        if append.inherit_translation {
            let delta_pos = parent_curr.position - parent_rest.position;
            local[bone_idx].position += delta_pos * append.factor;
        }
        if append.inherit_rotation {
            let rest_rot = safe_normalize_quat(parent_rest.rotation);
            let curr_rot = safe_normalize_quat(parent_curr.rotation);
            let delta_rot = safe_normalize_quat(curr_rot * rest_rot.conjugate());
            let scaled_rot = scale_rotation(delta_rot, append.factor);
            local[bone_idx].rotation = safe_normalize_quat(local[bone_idx].rotation * scaled_rot);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_chain(
    chain: &MmdIkChain,
    bones: &[Bone],
    link_descendants: &[u32],
    link_ranges: &[Range<usize>],
    local: &mut [Transform],
    world: &mut [Mat4],
    best_rotations: &mut [Quat],
    prev_euler: &mut [Vec3],
    modified_bones: &mut [bool],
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

    let mut final_dist_sq = best_dist_sq;
    for iter in 0..loops {
        for (link_i, link) in chain.links.iter().enumerate() {
            let link_idx = link.bone_index as usize;
            if link_idx >= bone_count {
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
                modified_bones[link_idx] = true;
                let range = &link_ranges[link_i];
                update_descendant_worlds(bones, &link_descendants[range.clone()], local, world);
            }
        }

        let eff_pos = world[eff_idx].w_axis.truncate();
        final_dist_sq = (target_pos - eff_pos).length_squared();
        if final_dist_sq < best_dist_sq {
            best_dist_sq = final_dist_sq;
            for (i, link) in chain.links.iter().enumerate() {
                let idx = link.bone_index as usize;
                if idx < bone_count {
                    best_rotations[i] = local[idx].rotation;
                }
            }
        }
        if final_dist_sq <= IK_DISTANCE_EPSILON_SQ {
            break;
        }
    }

    // Roll back to the best iteration if the final state drifted further from the target.
    if final_dist_sq > best_dist_sq {
        for (i, link) in chain.links.iter().enumerate() {
            let idx = link.bone_index as usize;
            if idx < bone_count {
                local[idx].rotation = best_rotations[i];
            }
        }
        for link_i in (0..link_count).rev() {
            let range = &link_ranges[link_i];
            update_descendant_worlds(bones, &link_descendants[range.clone()], local, world);
        }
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

    let parent_rot = match bones[link_idx].parent {
        Some(parent_id) => extract_world_rotation(world[parent_id as usize]),
        None => Quat::IDENTITY,
    };
    let inv_parent_rot = parent_rot.conjugate();

    let dir_eff = (inv_parent_rot * to_eff_world) / eff_len_sq.sqrt();
    let dir_tgt = (inv_parent_rot * to_tgt_world) / tgt_len_sq.sqrt();
    let dot = dir_eff.dot(dir_tgt).clamp(-1.0, 1.0);

    let delta_parent = compute_step_delta(
        dir_eff,
        dir_tgt,
        dot,
        max_angle,
        first_iter && tgt_len_sq < eff_len_sq,
        link.angle_limits,
    );
    let Some(delta_q) = delta_parent else {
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

fn compute_step_delta(
    dir_eff: Vec3,
    dir_tgt: Vec3,
    dot: f32,
    max_angle: f32,
    needs_hinge_nudge: bool,
    angle_limits: Option<([f32; 3], [f32; 3])>,
) -> Option<Quat> {
    let angle = dot.acos();
    if angle <= ANGLE_EPSILON {
        if needs_hinge_nudge && let Some(nudge) = hinge_singularity_nudge(angle_limits, max_angle) {
            return Some(nudge);
        }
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

/// Breaks straight-limb collinearity when a closer target sits directly along a hinge limb.
fn hinge_singularity_nudge(
    angle_limits: Option<([f32; 3], [f32; 3])>,
    max_angle: f32,
) -> Option<Quat> {
    let (min, max) = angle_limits?;
    let free = [
        (max[0] - min[0]).abs() > HINGE_EPSILON,
        (max[1] - min[1]).abs() > HINGE_EPSILON,
        (max[2] - min[2]).abs() > HINGE_EPSILON,
    ];
    let free_count = usize::from(free[0]) + usize::from(free[1]) + usize::from(free[2]);
    if free_count != 1 {
        return None;
    }
    let axis_idx = if free[0] {
        0
    } else if free[1] {
        1
    } else {
        2
    };
    let mid = 0.5 * (min[axis_idx] + max[axis_idx]);
    let sign = if mid >= 0.0 { 1.0 } else { -1.0 };
    let nudge_angle = sign * SINGULAR_NUDGE_RAD.min(max_angle);
    let axis = match axis_idx {
        0 => Vec3::X,
        1 => Vec3::Y,
        _ => Vec3::Z,
    };
    Some(Quat::from_axis_angle(axis, nudge_angle))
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

fn build_link_descendant_tables(
    skeleton: &Skeleton,
    ik_chains: &[MmdIkChain],
) -> (Vec<u32>, Vec<Range<usize>>, Vec<usize>, usize) {
    let bone_count = skeleton.bone_count();
    let bones = skeleton.bones();
    let topo_order = skeleton.topo_order();

    let total_links: usize = ik_chains.iter().map(|c| c.links.len()).sum();
    let max_links = ik_chains.iter().map(|c| c.links.len()).max().unwrap_or(0);

    let mut link_descendants = Vec::new();
    let mut link_ranges = Vec::with_capacity(total_links);
    let mut chain_offsets = Vec::with_capacity(ik_chains.len());
    let mut in_subtree = vec![false; bone_count];

    for chain in ik_chains {
        chain_offsets.push(link_ranges.len());
        for link in &chain.links {
            let start = link_descendants.len();
            let root_idx = link.bone_index as usize;
            if root_idx < bone_count {
                in_subtree.fill(false);
                in_subtree[root_idx] = true;
                for &bone_id in topo_order {
                    let idx = bone_id as usize;
                    let belongs = idx == root_idx
                        || bones[idx].parent.is_some_and(|p| in_subtree[p as usize]);
                    if belongs {
                        in_subtree[idx] = true;
                        link_descendants.push(bone_id);
                    }
                }
            }
            link_ranges.push(start..link_descendants.len());
        }
    }

    (link_descendants, link_ranges, chain_offsets, max_links)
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
            },
            MmdAppendBone {
                bone_index: 1,
                parent_bone_index: 0,
                factor: 0.5,
                inherit_rotation: true,
                inherit_translation: true,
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
}
