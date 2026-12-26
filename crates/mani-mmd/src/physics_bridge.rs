use glam::{Mat4, Vec3};
use mani_anim::{Pose, Skeleton, safe_normalize_quat};
use mani_core::Transform;
use mani_physics::{
    BodyDesc, BodyHandle, BodyType, ColliderShape, CollisionGroups, GenericJointDesc,
    JointAxisMask, JointHandle, JointLimits, JointMotor, PhysicsWorld,
};
use rmmd::pmx::{Joint as PmxJoint, RigidBody as PmxRigidBody, RigidBodyMode, RigidBodyShape};

use crate::coords::{
    mmd_angular_limits_to_rh, mmd_euler_to_rh, mmd_linear_limits_to_rh, mmd_pos_to_rh,
    mmd_size_to_rh,
};
use crate::error::MmdError;

const MIN_COLLIDER_EXTENT: f32 = 1e-4;
const DEFAULT_SPRING_DAMPING_RATIO: f32 = 0.25;

/// Collision group mapping between PMX 16-group masks and a shared [`PhysicsWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmdCollisionConfig {
    /// Extra membership bits added to every spawned MMD body (default: none).
    pub extra_memberships: u32,
    /// Extra filter bits allowing MMD bodies to interact with world colliders (default: upper 16 bits).
    pub world_filter_mask: u32,
}

impl Default for MmdCollisionConfig {
    fn default() -> Self {
        Self {
            extra_memberships: 0,
            world_filter_mask: 0xFFFF_0000,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RigBody {
    handle: BodyHandle,
    bone_index: Option<u32>,
    mode: RigidBodyMode,
    body_from_bone: Mat4,
    bone_from_body: Mat4,
    rest_world: Mat4,
}

/// Spawns and synchronizes PMX rigid bodies and joints inside a shared [`PhysicsWorld`].
///
/// Pre-allocates scratch buffers on creation so per-frame kinematic sync and pose write-back
/// perform zero heap allocations.
#[derive(Debug)]
pub struct MmdPhysicsRig {
    bodies: Vec<RigBody>,
    joints: Vec<JointHandle>,
    scratch_world: Vec<Mat4>,
    scratch_driven: Vec<bool>,
}

impl MmdPhysicsRig {
    /// Spawns PMX rigid bodies and 6-DOF joints directly into `world` at `model_world`.
    ///
    /// # Errors
    /// Returns [`MmdError::Physics`] if body or joint insertion fails in `world`.
    pub fn spawn(
        world: &mut PhysicsWorld,
        skeleton: &Skeleton,
        rest_pose: &Pose,
        pmx_bodies: &[PmxRigidBody],
        pmx_joints: &[PmxJoint],
        model_world: Mat4,
        collision_config: MmdCollisionConfig,
    ) -> Result<Self, MmdError> {
        let bone_count = skeleton.bone_count();
        let mut bodies = Vec::with_capacity(pmx_bodies.len());

        for pmx_rb in pmx_bodies {
            let rig_body = spawn_rigid_body(
                world,
                rest_pose,
                bone_count,
                pmx_rb,
                model_world,
                collision_config,
            )?;
            bodies.push(rig_body);
        }

        let mut joints = Vec::with_capacity(pmx_joints.len());
        for pmx_joint in pmx_joints {
            if let Some(handle) = spawn_joint(world, &bodies, pmx_joint, model_world)? {
                joints.push(handle);
            }
        }

        Ok(Self {
            bodies,
            joints,
            scratch_world: vec![Mat4::IDENTITY; bone_count],
            scratch_driven: vec![false; bone_count],
        })
    }

    #[inline]
    #[must_use]
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    #[inline]
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.joints.len()
    }

    /// Updates kinematic rigid bodies in `world` from the current animated `pose`.
    ///
    /// Performs zero heap allocations.
    pub fn sync_kinematic_from_pose(
        &self,
        world: &mut PhysicsWorld,
        pose: &Pose,
        model_world: Mat4,
    ) {
        let bone_worlds = pose.world_matrices();
        for body in &self.bodies {
            if body.mode != RigidBodyMode::Kinematic {
                continue;
            }
            let Some(bone_idx) = body.bone_index else {
                continue;
            };
            let Some(&bone_world) = bone_worlds.get(bone_idx as usize) else {
                continue;
            };
            let target_mat = model_world * bone_world * body.body_from_bone;
            if let Some(transform) = Transform::from_mat4_checked(target_mat) {
                let _ = world.set_next_kinematic_transform(body.handle, transform);
            }
        }
    }

    /// Writes dynamic rigid body transforms from `world` back into `pose`.
    ///
    /// Uses pre-allocated scratch buffers so no per-frame heap allocations occur.
    pub fn write_back_to_pose(
        &mut self,
        world: &PhysicsWorld,
        skeleton: &Skeleton,
        pose: &mut Pose,
        model_world: Mat4,
    ) {
        let bone_count = skeleton.bone_count();
        if bone_count == 0
            || self.scratch_world.len() != bone_count
            || self.scratch_driven.len() != bone_count
        {
            return;
        }

        let inv_model = model_world.inverse();
        let current_worlds = pose.world_matrices();
        if current_worlds.len() != bone_count {
            return;
        }

        self.scratch_world.copy_from_slice(current_worlds);
        self.scratch_driven.fill(false);

        for body in &self.bodies {
            if body.mode == RigidBodyMode::Kinematic {
                continue;
            }
            let Some(bone_idx) = body.bone_index else {
                continue;
            };
            let idx = bone_idx as usize;
            if idx >= bone_count {
                continue;
            }
            let Ok(body_transform) = world.transform(body.handle) else {
                continue;
            };
            let mut target_bone_model = inv_model * body_transform.to_mat4() * body.bone_from_body;
            if body.mode == RigidBodyMode::DynamicAligned {
                // Mode 2 keeps the animated bone translation and adopts physics rotation only.
                target_bone_model.w_axis = current_worlds[idx].w_axis;
            }
            self.scratch_world[idx] = target_bone_model;
            self.scratch_driven[idx] = true;
        }

        let bones = skeleton.bones();
        let local = pose.local_transforms_mut();
        for &bone_id in skeleton.topo_order() {
            let idx = bone_id as usize;
            if !self.scratch_driven[idx] {
                // Propagate updated parent transforms to non-driven child bones.
                if let Some(parent_id) = bones[idx].parent
                    && self.scratch_driven[parent_id as usize]
                {
                    self.scratch_world[idx] =
                        self.scratch_world[parent_id as usize] * local[idx].to_mat4();
                }
                continue;
            }

            let local_mat = match bones[idx].parent {
                Some(parent_id) => {
                    self.scratch_world[parent_id as usize].inverse() * self.scratch_world[idx]
                }
                None => self.scratch_world[idx],
            };
            if let Some(mut local_tr) = Transform::from_mat4_checked(local_mat) {
                local_tr.scale = local[idx].scale;
                local_tr.rotation = safe_normalize_quat(local_tr.rotation);
                local[idx] = local_tr;
            }
        }

        pose.compute_matrices(skeleton);
    }

    /// Removes all rigid bodies and joints belonging to this rig from `world`.
    pub fn despawn(&mut self, world: &mut PhysicsWorld) {
        for joint in self.joints.drain(..) {
            let _ = world.remove_joint(joint);
        }
        for body in self.bodies.drain(..) {
            let _ = world.remove_body(body.handle);
        }
    }
}

fn spawn_rigid_body(
    world: &mut PhysicsWorld,
    rest_pose: &Pose,
    bone_count: usize,
    pmx_rb: &PmxRigidBody,
    model_world: Mat4,
    collision_config: MmdCollisionConfig,
) -> Result<RigBody, MmdError> {
    let bone_index = usize::try_from(pmx_rb.bone_index)
        .ok()
        .filter(|&idx| idx < bone_count)
        .and_then(|idx| u32::try_from(idx).ok());

    let pos_rh = mmd_pos_to_rh(pmx_rb.position);
    let rot_rh = mmd_euler_to_rh(pmx_rb.rotation_rad);
    let body_rest_model = Mat4::from_rotation_translation(rot_rh, pos_rh);
    let body_rest_world = model_world * body_rest_model;

    let bone_rest_model = bone_index
        .and_then(|idx| rest_pose.world_matrices().get(idx as usize).copied())
        .unwrap_or(Mat4::IDENTITY);
    let body_from_bone = bone_rest_model.inverse() * body_rest_model;
    let bone_from_body = body_from_bone.inverse();

    let body_type = match pmx_rb.mode {
        RigidBodyMode::Kinematic => BodyType::KinematicPosition,
        RigidBodyMode::Dynamic | RigidBodyMode::DynamicAligned => BodyType::Dynamic,
    };

    let shape = convert_collider_shape(pmx_rb.shape, pmx_rb.size);
    let pmx_group_bit = 1u32 << u32::from(pmx_rb.group_index.min(15));
    let groups = CollisionGroups::new(
        pmx_group_bit | collision_config.extra_memberships,
        u32::from(pmx_rb.collision_mask) | collision_config.world_filter_mask,
    );

    let transform = Transform::from_mat4_checked(body_rest_world).unwrap_or(Transform {
        position: pos_rh,
        rotation: rot_rh,
        scale: Vec3::ONE,
    });
    let mass = if body_type == BodyType::Dynamic && pmx_rb.mass.is_finite() && pmx_rb.mass > 0.0 {
        Some(pmx_rb.mass)
    } else {
        None
    };

    let desc = BodyDesc {
        body_type,
        shape,
        transform: Transform {
            position: transform.position,
            rotation: safe_normalize_quat(transform.rotation),
            scale: Vec3::ONE,
        },
        mass,
        restitution: sanitize_non_negative(pmx_rb.restitution),
        friction: sanitize_non_negative(pmx_rb.friction),
        linear_damping: sanitize_non_negative(pmx_rb.linear_damping),
        angular_damping: sanitize_non_negative(pmx_rb.angular_damping),
        collision_groups: groups,
        ..BodyDesc::default()
    };

    let handle = world.add_body(desc)?;
    Ok(RigBody {
        handle,
        bone_index,
        mode: pmx_rb.mode,
        body_from_bone,
        bone_from_body,
        rest_world: body_rest_world,
    })
}

fn spawn_joint(
    world: &mut PhysicsWorld,
    bodies: &[RigBody],
    pmx_joint: &PmxJoint,
    model_world: Mat4,
) -> Result<Option<JointHandle>, MmdError> {
    let Some(idx_a) = usize::try_from(pmx_joint.body_a)
        .ok()
        .filter(|&i| i < bodies.len())
    else {
        return Ok(None);
    };
    let Some(idx_b) = usize::try_from(pmx_joint.body_b)
        .ok()
        .filter(|&i| i < bodies.len())
    else {
        return Ok(None);
    };
    if idx_a == idx_b {
        return Ok(None);
    }

    let body_a = bodies[idx_a];
    let body_b = bodies[idx_b];

    let joint_pos_world = model_world.transform_point3(mmd_pos_to_rh(pmx_joint.position));
    let local_anchor_a = body_a
        .rest_world
        .inverse()
        .transform_point3(joint_pos_world);
    let local_anchor_b = body_b
        .rest_world
        .inverse()
        .transform_point3(joint_pos_world);

    let (lin_min, lin_max) =
        mmd_linear_limits_to_rh(pmx_joint.position_min, pmx_joint.position_max);
    let (ang_min, ang_max) =
        mmd_angular_limits_to_rh(pmx_joint.rotation_min_rad, pmx_joint.rotation_max_rad);

    let mut locked_axes = JointAxisMask::NONE;
    let mut limits = [None; 6];
    let mut motors = [None; 6];

    const AXIS_MASKS: [JointAxisMask; 6] = [
        JointAxisMask::LIN_X,
        JointAxisMask::LIN_Y,
        JointAxisMask::LIN_Z,
        JointAxisMask::ANG_X,
        JointAxisMask::ANG_Y,
        JointAxisMask::ANG_Z,
    ];

    for axis in 0..3 {
        let (min_v, max_v) = ordered_pair(lin_min[axis], lin_max[axis]);
        if (max_v - min_v).abs() <= 1e-6 && min_v.abs() <= 1e-6 {
            locked_axes = locked_axes.union(AXIS_MASKS[axis]);
        } else {
            limits[axis] = Some(JointLimits {
                min: min_v,
                max: max_v,
            });
        }
        motors[axis] = spring_motor(pmx_joint.spring_position[axis]);
    }

    for axis in 0..3 {
        let slot = axis + 3;
        let (min_v, max_v) = ordered_pair(ang_min[axis], ang_max[axis]);
        if (max_v - min_v).abs() <= 1e-6 && min_v.abs() <= 1e-6 {
            locked_axes = locked_axes.union(AXIS_MASKS[slot]);
        } else {
            limits[slot] = Some(JointLimits {
                min: min_v,
                max: max_v,
            });
        }
        motors[slot] = spring_motor(pmx_joint.spring_rotation[axis]);
    }

    let desc = GenericJointDesc {
        locked_axes,
        local_anchor_a,
        local_anchor_b,
        limits,
        motors,
        contacts_enabled: false,
    };

    let handle = world.add_generic_joint(body_a.handle, body_b.handle, desc)?;
    Ok(Some(handle))
}

fn convert_collider_shape(shape: RigidBodyShape, raw_size: [f32; 3]) -> ColliderShape {
    let size = mmd_size_to_rh(raw_size);
    match shape {
        RigidBodyShape::Sphere => ColliderShape::Sphere {
            radius: sanitize_extent(size.x),
        },
        RigidBodyShape::Box => ColliderShape::Cuboid {
            half_extents: Vec3::new(
                sanitize_extent(size.x),
                sanitize_extent(size.y),
                sanitize_extent(size.z),
            ),
        },
        RigidBodyShape::Capsule => ColliderShape::CapsuleY {
            half_height: sanitize_extent(size.y * 0.5),
            radius: sanitize_extent(size.x),
        },
    }
}

#[inline]
fn sanitize_extent(value: f32) -> f32 {
    if value.is_finite() {
        value.abs().max(MIN_COLLIDER_EXTENT)
    } else {
        MIN_COLLIDER_EXTENT
    }
}

#[inline]
fn sanitize_non_negative(value: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

#[inline]
fn ordered_pair(a: f32, b: f32) -> (f32, f32) {
    let sa = if a.is_finite() { a } else { 0.0 };
    let sb = if b.is_finite() { b } else { 0.0 };
    if sa <= sb { (sa, sb) } else { (sb, sa) }
}

fn spring_motor(stiffness: f32) -> Option<JointMotor> {
    if !stiffness.is_finite() || stiffness <= 0.0 {
        return None;
    }
    Some(JointMotor {
        target_position: 0.0,
        target_velocity: 0.0,
        stiffness,
        damping: stiffness * DEFAULT_SPRING_DAMPING_RATIO,
        max_force: None,
    })
}

#[cfg(test)]
mod tests {
    use mani_anim::Bone;

    use super::*;

    fn make_rb(bone_index: i32, mode: RigidBodyMode, pos: [f32; 3]) -> PmxRigidBody {
        PmxRigidBody {
            name_jp: String::new(),
            name_en: String::new(),
            bone_index,
            group_index: 1,
            collision_mask: 0xFFFF,
            shape: RigidBodyShape::Sphere,
            size: [1.0, 1.0, 1.0],
            position: pos,
            rotation_rad: [0.0, 0.0, 0.0],
            mass: 1.0,
            linear_damping: 0.1,
            angular_damping: 0.1,
            restitution: 0.0,
            friction: 0.5,
            mode,
        }
    }

    #[test]
    fn rig_spawns_into_shared_world_and_writes_back_dynamic_bones() {
        let skeleton = Skeleton::new(vec![
            Bone {
                name: "head".to_owned(),
                parent: None,
                rest_local: Transform::from_position(Vec3::new(0.0, 1.0, 0.0)),
                inverse_bind: Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)),
            },
            Bone {
                name: "hair".to_owned(),
                parent: Some(0),
                rest_local: Transform::from_position(Vec3::new(0.0, -0.2, 0.0)),
                inverse_bind: Mat4::from_translation(Vec3::new(0.0, -0.8, 0.0)),
            },
        ]);
        let mut pose = Pose::from_skeleton(&skeleton);
        let pmx_bodies = vec![
            make_rb(0, RigidBodyMode::Kinematic, [0.0, 12.5, 0.0]),
            make_rb(1, RigidBodyMode::Dynamic, [0.0, 10.0, 0.0]),
        ];
        let pmx_joints = vec![PmxJoint {
            name_jp: "hair_joint".to_owned(),
            name_en: String::new(),
            kind: 0,
            body_a: 0,
            body_b: 1,
            position: [0.0, 11.25, 0.0],
            rotation_rad: [0.0, 0.0, 0.0],
            position_min: [0.0, 0.0, 0.0],
            position_max: [0.0, 0.0, 0.0],
            rotation_min_rad: [-0.5, -0.5, -0.5],
            rotation_max_rad: [0.5, 0.5, 0.5],
            spring_position: [0.0, 0.0, 0.0],
            spring_rotation: [10.0, 10.0, 10.0],
        }];

        let mut world = PhysicsWorld::new();
        let mut rig = MmdPhysicsRig::spawn(
            &mut world,
            &skeleton,
            &pose,
            &pmx_bodies,
            &pmx_joints,
            Mat4::IDENTITY,
            MmdCollisionConfig::default(),
        )
        .unwrap();

        assert_eq!(rig.body_count(), 2);
        assert_eq!(rig.joint_count(), 1);
        assert_eq!(world.body_count(), 2);
        assert_eq!(world.joint_count(), 1);

        rig.sync_kinematic_from_pose(&mut world, &pose, Mat4::IDENTITY);
        world.step_fixed();
        rig.write_back_to_pose(&world, &skeleton, &mut pose, Mat4::IDENTITY);

        assert!(pose.world_matrices()[1].is_finite());

        rig.despawn(&mut world);
        assert_eq!(world.body_count(), 0);
        assert_eq!(world.joint_count(), 0);
    }
}
