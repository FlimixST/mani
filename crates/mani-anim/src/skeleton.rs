use std::collections::{HashMap, VecDeque};

use glam::{Mat4, Quat, Vec3};
use mani_core::Transform;

/// Normalizes a quaternion, returning identity when it is zero-length or non-finite.
#[inline]
#[must_use]
pub fn safe_normalize_quat(quat: Quat) -> Quat {
    if !quat.is_finite() {
        return Quat::IDENTITY;
    }
    let len_sq = quat.length_squared();
    if len_sq <= 1e-12 {
        Quat::IDENTITY
    } else {
        quat / len_sq.sqrt()
    }
}

/// Shortest-path spherical linear interpolation with NLERP fallback for small angles.
#[inline]
#[must_use]
pub fn safe_slerp(from: Quat, to: Quat, weight: f32) -> Quat {
    let t = weight.clamp(0.0, 1.0);
    let a = ensure_unit_quat(from);
    let mut b = ensure_unit_quat(to);
    let mut dot = a.dot(b);
    if dot < 0.0 {
        b = -b;
        dot = -dot;
    }
    if dot > 0.9995 {
        let blended = Quat::from_xyzw(
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.z + (b.z - a.z) * t,
            a.w + (b.w - a.w) * t,
        );
        return safe_normalize_quat(blended);
    }
    safe_normalize_quat(a.slerp(b, t))
}

#[inline]
fn ensure_unit_quat(quat: Quat) -> Quat {
    let len_sq = quat.length_squared();
    if (len_sq - 1.0).abs() <= 1e-4 {
        quat
    } else if !len_sq.is_finite() || len_sq <= 1e-12 {
        Quat::IDENTITY
    } else {
        quat / len_sq.sqrt()
    }
}

/// Single bone in a format-agnostic skeleton hierarchy.
#[derive(Debug, Clone, PartialEq)]
pub struct Bone {
    pub name: String,
    pub parent: Option<u32>,
    pub rest_local: Transform,
    pub inverse_bind: Mat4,
}

/// Hierarchical bone rig with an iterative, cycle-safe topological traversal order.
#[derive(Debug, Clone)]
pub struct Skeleton {
    bones: Vec<Bone>,
    topo_order: Vec<u32>,
    name_to_index: HashMap<String, u32>,
}

impl Skeleton {
    /// Builds a skeleton, sanitizing invalid parent links and breaking any cycles.
    #[must_use]
    pub fn new(mut bones: Vec<Bone>) -> Self {
        let bone_count = bones.len();
        assert!(
            u32::try_from(bone_count).is_ok(),
            "skeleton bone count exceeds u32::MAX"
        );

        let mut name_to_index = HashMap::with_capacity(bone_count);
        for (index, bone) in bones.iter_mut().enumerate() {
            let Ok(bone_id) = u32::try_from(index) else {
                unreachable!("bone_count fits in u32");
            };
            name_to_index.entry(bone.name.clone()).or_insert(bone_id);

            // Drop self-parents and out-of-range parents before topological sort.
            if let Some(parent_id) = bone.parent
                && (parent_id as usize >= bone_count || parent_id == bone_id)
            {
                bone.parent = None;
            }
            bone.rest_local.rotation = safe_normalize_quat(bone.rest_local.rotation);
        }

        let topo_order = build_topological_order(&mut bones);
        assert_eq!(topo_order.len(), bone_count);

        Self {
            bones,
            topo_order,
            name_to_index,
        }
    }

    #[inline]
    #[must_use]
    pub fn bones(&self) -> &[Bone] {
        &self.bones
    }

    #[inline]
    #[must_use]
    pub fn topo_order(&self) -> &[u32] {
        &self.topo_order
    }

    #[inline]
    #[must_use]
    pub fn bone_count(&self) -> usize {
        self.bones.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bones.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn find_bone(&self, name: &str) -> Option<u32> {
        self.name_to_index.get(name).copied()
    }

    #[inline]
    #[must_use]
    pub fn bone(&self, index: u32) -> Option<&Bone> {
        self.bones.get(index as usize)
    }
}

/// Iterative Kahn's topological sort with deterministic cycle breaking.
fn build_topological_order(bones: &mut [Bone]) -> Vec<u32> {
    let count = bones.len();
    if count == 0 {
        return Vec::new();
    }

    // Build CSR child adjacency list using a 2-pass prefix sum.
    let mut child_counts = vec![0u32; count];
    let mut in_degree = vec![0u8; count];
    for (index, bone) in bones.iter().enumerate() {
        if let Some(parent) = bone.parent {
            child_counts[parent as usize] += 1;
            in_degree[index] = 1;
        }
    }

    let mut offsets = Vec::with_capacity(count + 1);
    let mut running = 0usize;
    offsets.push(0usize);
    for &c in &child_counts {
        running += c as usize;
        offsets.push(running);
    }

    let mut children = vec![0u32; running];
    let mut cursors = offsets[..count].to_vec();
    for (index, bone) in bones.iter().enumerate() {
        if let Some(parent) = bone.parent {
            let slot = cursors[parent as usize];
            if let Ok(bone_id) = u32::try_from(index) {
                children[slot] = bone_id;
            }
            cursors[parent as usize] = slot + 1;
        }
    }

    let mut queue = VecDeque::with_capacity(count);
    for (index, &deg) in in_degree.iter().enumerate() {
        if deg == 0
            && let Ok(bone_id) = u32::try_from(index)
        {
            queue.push_back(bone_id);
        }
    }

    let mut order = Vec::with_capacity(count);
    let mut visited = vec![false; count];

    // Outer loop is bounded by `count` because each iteration visits at least one node.
    for _ in 0..count {
        drain_ready_queue(&mut queue, &offsets, &children, &mut visited, &mut order);
        if order.len() == count {
            break;
        }

        // Break the first remaining cycle deterministically by detaching its root-most node.
        let Some(cycle_node) = visited.iter().position(|&v| !v) else {
            break;
        };
        bones[cycle_node].parent = None;
        if let Ok(bone_id) = u32::try_from(cycle_node) {
            queue.push_back(bone_id);
        }
    }

    order
}

fn drain_ready_queue(
    queue: &mut VecDeque<u32>,
    offsets: &[usize],
    children: &[u32],
    visited: &mut [bool],
    order: &mut Vec<u32>,
) {
    let limit = visited.len();
    for _ in 0..limit {
        let Some(node) = queue.pop_front() else {
            break;
        };
        let node_idx = node as usize;
        if visited[node_idx] {
            continue;
        }
        visited[node_idx] = true;
        order.push(node);

        let start = offsets[node_idx];
        let end = offsets[node_idx + 1];
        for &child in &children[start..end] {
            if !visited[child as usize] {
                queue.push_back(child);
            }
        }
    }
}

/// Reusable skeletal pose buffers evaluated without per-frame heap allocations.
#[derive(Debug, Clone)]
pub struct Pose {
    local: Vec<Transform>,
    world: Vec<Mat4>,
    skin: Vec<Mat4>,
}

impl Pose {
    /// Allocates pose buffers sized for `skeleton` and initializes them to rest pose.
    #[must_use]
    pub fn from_skeleton(skeleton: &Skeleton) -> Self {
        let count = skeleton.bone_count();
        let mut local = Vec::with_capacity(count);
        for bone in skeleton.bones() {
            local.push(bone.rest_local);
        }
        let mut pose = Self {
            local,
            world: vec![Mat4::IDENTITY; count],
            skin: vec![Mat4::IDENTITY; count],
        };
        pose.compute_matrices(skeleton);
        pose
    }

    #[inline]
    #[must_use]
    pub fn bone_count(&self) -> usize {
        self.local.len()
    }

    /// Resets local transforms to the skeleton's rest pose without reallocating when sized.
    pub fn reset_to_rest(&mut self, skeleton: &Skeleton) {
        let count = skeleton.bone_count();
        if self.local.len() != count {
            self.local.resize(count, Transform::IDENTITY);
            self.world.resize(count, Mat4::IDENTITY);
            self.skin.resize(count, Mat4::IDENTITY);
        }
        for (dst, bone) in self.local.iter_mut().zip(skeleton.bones()) {
            *dst = bone.rest_local;
        }
    }

    /// Resets only bones with positive mask weight to rest pose.
    pub(crate) fn reset_masked_to_rest(&mut self, skeleton: &Skeleton, mask: &[f32]) {
        let count = skeleton.bone_count();
        if self.local.len() != count {
            self.local.resize(count, Transform::IDENTITY);
            self.world.resize(count, Mat4::IDENTITY);
            self.skin.resize(count, Mat4::IDENTITY);
        }
        let bones = skeleton.bones();
        let masked_len = mask.len().min(count);
        for i in 0..masked_len {
            if mask[i] > 0.0 {
                self.local[i] = bones[i].rest_local;
            }
        }
        for i in masked_len..count {
            self.local[i] = bones[i].rest_local;
        }
    }

    /// Computes world and skinning matrices in topological order without heap allocations.
    pub fn compute_matrices(&mut self, skeleton: &Skeleton) {
        let count = skeleton.bone_count();
        if self.local.len() != count || self.world.len() != count || self.skin.len() != count {
            self.local.resize(count, Transform::IDENTITY);
            self.world.resize(count, Mat4::IDENTITY);
            self.skin.resize(count, Mat4::IDENTITY);
        }
        compute_matrices_slice(
            skeleton.bones(),
            skeleton.topo_order(),
            &self.local,
            &mut self.world,
            &mut self.skin,
        );
    }

    #[inline]
    #[must_use]
    pub fn local_transforms(&self) -> &[Transform] {
        &self.local
    }

    #[inline]
    #[must_use]
    pub fn local_transforms_mut(&mut self) -> &mut [Transform] {
        &mut self.local
    }

    #[inline]
    #[must_use]
    pub fn world_matrices(&self) -> &[Mat4] {
        &self.world
    }

    /// Exposes GPU-ready skinning matrices directly as a slice of `Mat4`.
    #[inline]
    #[must_use]
    pub fn skin_matrices(&self) -> &[Mat4] {
        &self.skin
    }

    /// Exposes GPU-ready skinning matrices as raw bytes for buffer uploads.
    #[inline]
    #[must_use]
    pub fn skin_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.skin)
    }

    /// Blends local transforms from `from` toward `to` into `out` without allocations.
    pub fn blend_into(from: &Self, to: &Self, weight: f32, out: &mut Self) {
        let count = from.local.len().min(to.local.len()).min(out.local.len());
        let t = weight.clamp(0.0, 1.0);
        for i in 0..count {
            let a = from.local[i];
            let b = to.local[i];
            out.local[i] = Transform {
                position: a.position.lerp(b.position, t),
                rotation: safe_slerp(a.rotation, b.rotation, t),
                scale: a.scale.lerp(b.scale, t),
            };
        }
    }

    /// Blends `overlay` onto `base` with an optional per-bone weight mask.
    pub fn apply_override(base: &mut Self, overlay: &Self, weight: f32, mask: Option<&[f32]>) {
        let count = base.local.len().min(overlay.local.len());
        let clamped_weight = weight.clamp(0.0, 1.0);
        if clamped_weight <= 0.0 {
            return;
        }
        for i in 0..count {
            let bone_weight = mask.and_then(|m| m.get(i).copied()).unwrap_or(1.0);
            let t = (clamped_weight * bone_weight).clamp(0.0, 1.0);
            if t <= 0.0 {
                continue;
            }
            let a = base.local[i];
            let b = overlay.local[i];
            base.local[i] = Transform {
                position: a.position.lerp(b.position, t),
                rotation: safe_slerp(a.rotation, b.rotation, t),
                scale: a.scale.lerp(b.scale, t),
            };
        }
    }

    /// Applies `additive` as a delta from `skeleton`'s rest pose onto `base`.
    pub fn apply_additive(
        base: &mut Self,
        additive: &Self,
        skeleton: &Skeleton,
        weight: f32,
        mask: Option<&[f32]>,
    ) {
        let count = base
            .local
            .len()
            .min(additive.local.len())
            .min(skeleton.bone_count());
        let clamped_weight = weight.clamp(0.0, 1.0);
        if clamped_weight <= 0.0 {
            return;
        }
        let bones = skeleton.bones();
        for i in 0..count {
            let bone_weight = mask.and_then(|m| m.get(i).copied()).unwrap_or(1.0);
            let t = (clamped_weight * bone_weight).clamp(0.0, 1.0);
            if t <= 0.0 {
                continue;
            }
            let rest = bones[i].rest_local;
            let add = additive.local[i];
            let dst = &mut base.local[i];

            let delta_pos = (add.position - rest.position) * t;
            // Skeleton::new keeps rest.rotation unit-length.
            let mut delta_rot = add.rotation * rest.rotation.conjugate();
            if delta_rot.w < 0.0 {
                delta_rot = -delta_rot;
            }
            let weighted_rot = safe_normalize_quat(Quat::from_xyzw(
                delta_rot.x * t,
                delta_rot.y * t,
                delta_rot.z * t,
                1.0 + (delta_rot.w - 1.0) * t,
            ));
            let delta_scale = Vec3::ONE.lerp(safe_scale_ratio(add.scale, rest.scale), t);

            dst.position += delta_pos;
            dst.rotation = safe_normalize_quat(weighted_rot * dst.rotation);
            dst.scale *= delta_scale;
        }
    }
}

#[inline]
fn safe_scale_ratio(value: Vec3, reference: Vec3) -> Vec3 {
    let ratio = |v: f32, r: f32| {
        if r.abs() > 1e-6 { v / r } else { 1.0 }
    };
    Vec3::new(
        ratio(value.x, reference.x),
        ratio(value.y, reference.y),
        ratio(value.z, reference.z),
    )
}

fn compute_matrices_slice(
    bones: &[Bone],
    topo_order: &[u32],
    local: &[Transform],
    world: &mut [Mat4],
    skin: &mut [Mat4],
) {
    assert_eq!(bones.len(), topo_order.len());
    assert_eq!(bones.len(), local.len());
    assert_eq!(bones.len(), world.len());
    assert_eq!(bones.len(), skin.len());

    for &bone_id in topo_order {
        let index = bone_id as usize;
        let t = local[index];
        let safe_rot = ensure_unit_quat(t.rotation);
        let local_mat = Mat4::from_scale_rotation_translation(t.scale, safe_rot, t.position);

        let world_mat = match bones[index].parent {
            Some(parent_id) => world[parent_id as usize] * local_mat,
            None => local_mat,
        };
        world[index] = world_mat;
        skin[index] = world_mat * bones[index].inverse_bind;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bone(name: &str, parent: Option<u32>, pos: Vec3) -> Bone {
        Bone {
            name: name.to_owned(),
            parent,
            rest_local: Transform::from_position(pos),
            inverse_bind: Mat4::IDENTITY,
        }
    }

    #[test]
    fn topological_sort_orders_parents_before_children_and_breaks_cycles() {
        // Deliberately reversed hierarchy plus a 2-node cycle (3 <-> 4) and bad parent (99).
        let bones = vec![
            make_bone("child", Some(1), Vec3::Y),
            make_bone("root", Some(99), Vec3::X),
            make_bone("grandchild", Some(0), Vec3::Z),
            make_bone("cycle_a", Some(4), Vec3::ZERO),
            make_bone("cycle_b", Some(3), Vec3::ZERO),
        ];

        let skeleton = Skeleton::new(bones);
        assert_eq!(skeleton.topo_order().len(), 5);

        let mut pos_in_order = [0usize; 5];
        for (order_idx, &bone_id) in skeleton.topo_order().iter().enumerate() {
            pos_in_order[bone_id as usize] = order_idx;
        }
        assert!(pos_in_order[1] < pos_in_order[0]);
        assert!(pos_in_order[0] < pos_in_order[2]);

        for (i, bone) in skeleton.bones().iter().enumerate() {
            if let Some(p) = bone.parent {
                assert!(
                    pos_in_order[p as usize] < pos_in_order[i],
                    "parent {p} must precede child {i}"
                );
            }
        }
    }

    #[test]
    fn pose_evaluates_hierarchy_and_guards_zero_quaternion() {
        let bones = vec![
            make_bone("root", None, Vec3::new(1.0, 2.0, 3.0)),
            make_bone("child", Some(0), Vec3::new(0.0, 5.0, 0.0)),
        ];
        let skeleton = Skeleton::new(bones);
        let mut pose = Pose::from_skeleton(&skeleton);

        // Inject a zero quaternion to verify NaN never propagates into matrices.
        pose.local_transforms_mut()[0].rotation = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
        pose.compute_matrices(&skeleton);

        let child_pos = pose.world_matrices()[1].w_axis.truncate();
        assert!(child_pos.is_finite());
        assert!((child_pos - Vec3::new(1.0, 7.0, 3.0)).length() < 1e-5);
        assert_eq!(pose.skin_bytes().len(), 2 * size_of::<Mat4>());
    }

    #[test]
    fn safe_slerp_preserves_uniform_angular_velocity_for_large_angles() {
        let from = Quat::IDENTITY;
        let to = Quat::from_rotation_y(120.0_f32.to_radians());
        let quarter = safe_slerp(from, to, 0.25);
        let expected = Quat::from_rotation_y(30.0_f32.to_radians());
        assert!(quarter.angle_between(expected) < 1e-4);

        // Opposite-hemisphere input still takes shortest path.
        let neg_quarter = safe_slerp(from, -to, 0.25);
        assert!(neg_quarter.angle_between(expected) < 1e-4);

        // Small-angle NLERP path remains accurate and unit-length.
        let tiny = Quat::from_rotation_y(0.5_f32.to_radians());
        let half_tiny = safe_slerp(from, tiny, 0.5);
        let expected_tiny = Quat::from_rotation_y(0.25_f32.to_radians());
        assert!(half_tiny.angle_between(expected_tiny) < 1e-5);
    }
}
