use std::fmt;

use glam::{EulerRot, Mat3, Mat4, Quat, Vec3};
use mani_anim::{Pose, Skeleton, safe_normalize_quat};
use mani_core::Transform;
#[cfg(feature = "world-sync")]
use mani_physics::{BodyHandle, ColliderShape, PhysicsWorld};
use mmd_anim_physics_bullet::{
    PhysicsJointDescriptor, PhysicsJointKind, PhysicsRigidBodyDescriptor, PmxBulletWorld,
    PmxRigidBodyBinding, PmxRigidBodyMode, RigidBodyDesc, RigidBodyHandle as BulletBodyHandle,
    RigidBodyShape as BulletShape, Transform as BulletTransform,
    build_bullet_world_from_descriptors,
};
use rmmd::pmx::{Joint as PmxJoint, RigidBody as PmxRigidBody, RigidBodyMode, RigidBodyShape};

use crate::coords::{METERS_TO_MMD, mmd_pos_to_rh, mmd_quat_to_rh, rh_pos_to_mmd, rh_quat_to_mmd};
use crate::error::MmdError;

/// Default Bullet fixed substep frequency matching MMD and saba (120 Hz).
pub const BULLET_MMD_FIXED_SUBSTEP: f32 = 1.0 / 120.0;
/// Default maximum Bullet substeps per frame matching saba.
pub const BULLET_MMD_MAX_SUBSTEPS: i32 = 10;

const JOINT_KIND_SPRING_6DOF: u8 = 0;
const DRIVEN_NONE: u8 = 0;
const DRIVEN_DYNAMIC: u8 = 1;
const DRIVEN_DYNAMIC_ALIGNED: u8 = 2;
const MAX_STEP_DT_SECONDS: f32 = 1.0 / 30.0;
// Bullet3 computes `pow(1.0 - damping, dt)`, which zeroes velocity at 1.0 (freezing skirts/ties
// on models like Sour Miku) and produces NaN above 1.0.
const MAX_PMX_DAMPING: f32 = 0.9999;
const GROUND_HALF_EXTENT_MMD: f32 = 1000.0;
const GROUND_HALF_THICKNESS_MMD: f32 = 0.5;
// Group 15 is rarely excluded by PMX rigid-body collision masks (unlike group 0, often used for torso/head).
const EXTERNAL_COLLIDER_GROUP: u16 = 15;

/// Handle to an external proxy collider mirrored into an [`MmdPhysicsRig`]'s Bullet world.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExternalColliderHandle(usize);

/// Primitive shape for external scene colliders mirrored into Bullet (right-handed meters).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MmdExternalShape {
    Sphere { radius: f32 },
    Cuboid { half_extents: Vec3 },
    CapsuleY { half_height: f32, radius: f32 },
}

#[derive(Debug, Clone, Copy)]
struct ExternalProxy {
    bullet_handle: BulletBodyHandle,
    #[cfg(feature = "world-sync")]
    world_body: Option<BodyHandle>,
    y_offset_mmd: f32,
}

/// Native Bullet3 MMD physics rig backed by `mmd-anim-physics-bullet`.
///
/// Simulates PMX rigid bodies and 6-DOF spring joints in native MMD coordinates (left-handed
/// MMD units, `-98.0` gravity, 120 Hz fixed substep), converting bone transforms at the
/// boundary with `mani` right-handed meters. External scene colliders (including bodies from
/// `mani_physics::PhysicsWorld`) can be mirrored as kinematic proxies so hair, skirts, and
/// ribbons collide with the shared game world.
pub struct MmdPhysicsRig {
    world: PmxBulletWorld,
    bone_count: usize,
    pmx_body_count: usize,
    external_proxies: Vec<ExternalProxy>,
    prev_bone_mmd: Vec<BulletTransform>,
    target_bone_mmd: Vec<BulletTransform>,
    scratch_bone_mmd: Vec<BulletTransform>,
    scratch_world: Vec<Mat4>,
    scratch_driven: Vec<u8>,
    has_prev_pose: bool,
    accumulator_seconds: f32,
}

impl fmt::Debug for MmdPhysicsRig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MmdPhysicsRig")
            .field("bone_count", &self.bone_count)
            .field("body_count", &self.pmx_body_count)
            .field("joint_count", &self.world.report.joints_added)
            .field("external_collider_count", &self.external_proxies.len())
            .finish()
    }
}

impl MmdPhysicsRig {
    /// Builds a Bullet3 MMD physics world from PMX rigid bodies and joints.
    ///
    /// # Errors
    /// Returns [`MmdError::Physics`] if Bullet world or constraint creation fails.
    pub fn new(
        skeleton: &Skeleton,
        rest_pose: &Pose,
        pmx_bodies: &[PmxRigidBody],
        pmx_joints: &[PmxJoint],
    ) -> Result<Self, MmdError> {
        let bone_count = skeleton.bone_count();
        let pmx_body_count = pmx_bodies.len();
        let rest_worlds = rest_pose.world_matrices();

        let mut rb_descs = Vec::with_capacity(pmx_body_count);
        for rb in pmx_bodies {
            rb_descs.push(build_rigidbody_descriptor(rb, bone_count, rest_worlds));
        }

        let mut joint_descs = Vec::with_capacity(pmx_joints.len());
        let mut jointed_bodies = vec![false; pmx_body_count];
        for joint in pmx_joints {
            let desc = build_joint_descriptor(joint, pmx_body_count);
            if desc.kind == PhysicsJointKind::Generic6DofSpring
                && desc.rigidbody_a < pmx_body_count
                && desc.rigidbody_b < pmx_body_count
            {
                jointed_bodies[desc.rigidbody_a] = true;
                jointed_bodies[desc.rigidbody_b] = true;
            }
            joint_descs.push(desc);
        }

        // mmd-anim-physics-bullet calls addConstraint(..., true), disabling collisions between
        // linked bodies. In MMD/saba linked bodies still collide when their masks allow it (e.g.
        // pelvis vs top-row skirt, head vs root hair). Split jointed kinematic bodies into a
        // non-colliding joint anchor plus an unjointed kinematic collider twin.
        for idx in 0..pmx_body_count {
            if jointed_bodies[idx]
                && rb_descs[idx].binding.mode == PmxRigidBodyMode::Static
                && rb_descs[idx].rigidbody.collision_mask != 0
            {
                let collider_twin = rb_descs[idx];
                rb_descs[idx].rigidbody.collision_mask = 0;
                rb_descs.push(collider_twin);
            }
        }

        let world = build_bullet_world_from_descriptors(&rb_descs, &joint_descs)
            .map_err(|err| MmdError::Physics(err.to_string()))?;

        Ok(Self {
            world,
            bone_count,
            pmx_body_count,
            external_proxies: Vec::new(),
            prev_bone_mmd: vec![BulletTransform::IDENTITY; bone_count],
            target_bone_mmd: vec![BulletTransform::IDENTITY; bone_count],
            scratch_bone_mmd: vec![BulletTransform::IDENTITY; bone_count],
            scratch_world: vec![Mat4::IDENTITY; bone_count],
            scratch_driven: vec![DRIVEN_NONE; bone_count],
            has_prev_pose: false,
            accumulator_seconds: 0.0,
        })
    }

    #[inline]
    #[must_use]
    pub fn body_count(&self) -> usize {
        self.pmx_body_count
    }

    #[inline]
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.world.report.joints_added
    }

    #[inline]
    #[must_use]
    pub fn external_collider_count(&self) -> usize {
        self.external_proxies.len()
    }

    /// Adds a static/kinematic external collider (in right-handed world meters) so MMD hair,
    /// skirts, and accessories collide with scene geometry.
    ///
    /// # Errors
    /// Returns [`MmdError::Physics`] if Bullet fails to insert the rigid body.
    pub fn add_external_collider(
        &mut self,
        shape: MmdExternalShape,
        world_transform: Transform,
        collision_mask: u16,
    ) -> Result<ExternalColliderHandle, MmdError> {
        let bullet_shape = external_shape_to_bullet(shape, world_transform.scale);
        let (pos_mmd, rot_euler_zyx) = rh_transform_to_mmd_pos_euler_zyx(world_transform);
        let desc = RigidBodyDesc {
            shape: bullet_shape,
            position: pos_mmd,
            rotation_euler: rot_euler_zyx,
            mass: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            friction: 0.5,
            restitution: 0.0,
            collision_group: EXTERNAL_COLLIDER_GROUP,
            collision_mask,
        };
        let bullet_handle = self
            .world
            .world
            .add_rigidbody(desc)
            .map_err(|err| MmdError::Physics(err.to_string()))?;
        let idx = self.external_proxies.len();
        self.external_proxies.push(ExternalProxy {
            bullet_handle,
            #[cfg(feature = "world-sync")]
            world_body: None,
            y_offset_mmd: 0.0,
        });
        Ok(ExternalColliderHandle(idx))
    }

    /// Updates the world transform (right-handed meters) of an external proxy collider.
    ///
    /// # Errors
    /// Returns [`MmdError::Physics`] if `handle` is invalid or Bullet rejects the transform.
    pub fn update_external_collider(
        &mut self,
        handle: ExternalColliderHandle,
        world_transform: Transform,
    ) -> Result<(), MmdError> {
        let proxy = self
            .external_proxies
            .get(handle.0)
            .ok_or_else(|| MmdError::Physics("invalid external collider handle".to_owned()))?;
        let mut bullet_tr = rh_transform_to_bullet(world_transform);
        bullet_tr.position[1] += proxy.y_offset_mmd;
        self.world
            .world
            .set_rigidbody_transform(proxy.bullet_handle, bullet_tr)
            .map_err(|err| MmdError::Physics(err.to_string()))
    }

    /// Adds a large static ground surface at `y_meters` that collides with all 16 PMX groups.
    ///
    /// # Errors
    /// Returns [`MmdError::Physics`] if Bullet fails to insert the ground collider.
    pub fn add_ground_plane(&mut self, y_meters: f32) -> Result<ExternalColliderHandle, MmdError> {
        let y_mmd = sanitize_finite(y_meters) * METERS_TO_MMD - GROUND_HALF_THICKNESS_MMD;
        let desc = RigidBodyDesc {
            shape: BulletShape::Box {
                half_extents: [
                    GROUND_HALF_EXTENT_MMD,
                    GROUND_HALF_THICKNESS_MMD,
                    GROUND_HALF_EXTENT_MMD,
                ],
            },
            position: [0.0, y_mmd, 0.0],
            rotation_euler: [0.0, 0.0, 0.0],
            mass: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            friction: 0.5,
            restitution: 0.0,
            collision_group: EXTERNAL_COLLIDER_GROUP,
            collision_mask: 0xFFFF,
        };
        let bullet_handle = self
            .world
            .world
            .add_rigidbody(desc)
            .map_err(|err| MmdError::Physics(err.to_string()))?;
        let idx = self.external_proxies.len();
        self.external_proxies.push(ExternalProxy {
            bullet_handle,
            #[cfg(feature = "world-sync")]
            world_body: None,
            y_offset_mmd: -GROUND_HALF_THICKNESS_MMD,
        });
        Ok(ExternalColliderHandle(idx))
    }

    /// Mirrors a body from a shared [`PhysicsWorld`] (Rapier) into this rig's Bullet world as a
    /// kinematic proxy collider so MMD hair, skirts, and accessories collide with it.
    ///
    /// Call [`Self::sync_world_bodies`] each frame before [`Self::step_in_world`] to keep
    /// moving world bodies synchronized.
    ///
    /// # Errors
    /// Returns [`MmdError::Physics`] if `body` is invalid or Bullet insertion fails.
    #[cfg(feature = "world-sync")]
    pub fn attach_world_body(
        &mut self,
        world: &PhysicsWorld,
        body: BodyHandle,
        collision_mask: u16,
    ) -> Result<ExternalColliderHandle, MmdError> {
        let rapier_shape = world
            .shape(body)
            .map_err(|err| MmdError::Physics(err.to_string()))?;
        let transform = world
            .transform(body)
            .map_err(|err| MmdError::Physics(err.to_string()))?;

        let (bullet_shape, y_offset_mmd) = match rapier_shape {
            ColliderShape::Sphere { radius } => (
                external_shape_to_bullet(MmdExternalShape::Sphere { radius }, transform.scale),
                0.0,
            ),
            ColliderShape::Cuboid { half_extents } => (
                external_shape_to_bullet(
                    MmdExternalShape::Cuboid { half_extents },
                    transform.scale,
                ),
                0.0,
            ),
            ColliderShape::CapsuleY {
                half_height,
                radius,
            }
            | ColliderShape::Cylinder {
                half_height,
                radius,
            }
            | ColliderShape::Cone {
                half_height,
                radius,
            } => (
                external_shape_to_bullet(
                    MmdExternalShape::CapsuleY {
                        half_height,
                        radius,
                    },
                    transform.scale,
                ),
                0.0,
            ),
            ColliderShape::HalfSpaceY => (
                BulletShape::Box {
                    half_extents: [
                        GROUND_HALF_EXTENT_MMD,
                        GROUND_HALF_THICKNESS_MMD,
                        GROUND_HALF_EXTENT_MMD,
                    ],
                },
                -GROUND_HALF_THICKNESS_MMD,
            ),
        };

        let (mut pos_mmd, rot_euler_zyx) = rh_transform_to_mmd_pos_euler_zyx(transform);
        pos_mmd[1] += y_offset_mmd;
        let desc = RigidBodyDesc {
            shape: bullet_shape,
            position: pos_mmd,
            rotation_euler: rot_euler_zyx,
            mass: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            friction: 0.5,
            restitution: 0.0,
            collision_group: EXTERNAL_COLLIDER_GROUP,
            collision_mask,
        };
        let bullet_handle = self
            .world
            .world
            .add_rigidbody(desc)
            .map_err(|err| MmdError::Physics(err.to_string()))?;
        let idx = self.external_proxies.len();
        self.external_proxies.push(ExternalProxy {
            bullet_handle,
            world_body: Some(body),
            y_offset_mmd,
        });
        Ok(ExternalColliderHandle(idx))
    }

    /// Synchronizes all proxy colliders attached via [`Self::attach_world_body`] from `world`.
    ///
    /// Performs zero heap allocations. Removed or stale bodies in `world` are skipped cleanly.
    ///
    /// # Errors
    /// Returns [`MmdError::Physics`] if Bullet rejects a transform update.
    #[cfg(feature = "world-sync")]
    pub fn sync_world_bodies(&mut self, world: &PhysicsWorld) -> Result<(), MmdError> {
        for proxy in &self.external_proxies {
            let Some(body_handle) = proxy.world_body else {
                continue;
            };
            let Ok(transform) = world.transform(body_handle) else {
                continue;
            };
            let mut bullet_tr = rh_transform_to_bullet(transform);
            bullet_tr.position[1] += proxy.y_offset_mmd;
            self.world
                .world
                .set_rigidbody_transform(proxy.bullet_handle, bullet_tr)
                .map_err(|err| MmdError::Physics(err.to_string()))?;
        }
        Ok(())
    }

    /// Teleports every Bullet rigid body to match `pose` at identity model transform and clears
    /// all velocities and forces.
    ///
    /// # Errors
    /// Returns [`MmdError::Physics`] if Bullet rejects a transform or settle call.
    pub fn reset_to_pose(&mut self, pose: &Pose) -> Result<(), MmdError> {
        self.reset_to_pose_in_world(pose, Mat4::IDENTITY)
    }

    /// Teleports every Bullet rigid body to match `pose` placed at `model_world` and clears all
    /// velocities and forces.
    ///
    /// # Errors
    /// Returns [`MmdError::Physics`] if Bullet rejects a transform or settle call.
    pub fn reset_to_pose_in_world(
        &mut self,
        pose: &Pose,
        model_world: Mat4,
    ) -> Result<(), MmdError> {
        if self.bone_count == 0 || pose.world_matrices().len() != self.bone_count {
            return Ok(());
        }
        fill_mmd_bone_transforms(
            pose.world_matrices(),
            model_world,
            &mut self.target_bone_mmd,
        );
        self.prev_bone_mmd.copy_from_slice(&self.target_bone_mmd);
        self.has_prev_pose = true;
        self.accumulator_seconds = 0.0;
        // Match saba and mmd-anim reset: seed bodies, settle to sync interpolation transforms
        // (avoiding phantom kinematic velocity from T-pose), run two 1/120s relaxation steps,
        // re-pin kinematic bodies, then zero velocities and clean broadphase pairs.
        self.world
            .world
            .reset()
            .map_err(|err| MmdError::Physics(err.to_string()))?;
        self.world
            .seed_rigidbodies_from_bones(&self.target_bone_mmd)
            .map_err(|err| MmdError::Physics(err.to_string()))?;
        self.world
            .settle_to_current()
            .map_err(|err| MmdError::Physics(err.to_string()))?;
        for _ in 0..2 {
            self.world
                .world
                .step_with_fixed_substep(BULLET_MMD_FIXED_SUBSTEP, 0, BULLET_MMD_FIXED_SUBSTEP)
                .map_err(|err| MmdError::Physics(err.to_string()))?;
        }
        self.world
            .feed_kinematic_rigidbodies_with_options(&self.target_bone_mmd, false)
            .map_err(|err| MmdError::Physics(err.to_string()))?;
        self.world
            .settle_to_current()
            .map_err(|err| MmdError::Physics(err.to_string()))?;
        Ok(())
    }

    /// Advances Bullet physics by `dt_seconds` at identity model transform and writes simulated
    /// bone transforms back into `pose`.
    ///
    /// # Errors
    /// Returns [`MmdError::Physics`] if Bullet stepping or transform readback fails.
    pub fn step(
        &mut self,
        skeleton: &Skeleton,
        pose: &mut Pose,
        dt_seconds: f32,
    ) -> Result<(), MmdError> {
        self.step_in_world(skeleton, pose, Mat4::IDENTITY, dt_seconds)
    }

    /// Advances Bullet physics by `dt_seconds` (120 Hz internal substeps) with the character
    /// placed at rigid transform `model_world` (unit scale), writing simulated bone transforms
    /// back into model-local `pose`.
    ///
    /// # Errors
    /// Returns [`MmdError::Physics`] if Bullet stepping or transform readback fails.
    pub fn step_in_world(
        &mut self,
        skeleton: &Skeleton,
        pose: &mut Pose,
        model_world: Mat4,
        dt_seconds: f32,
    ) -> Result<(), MmdError> {
        if self.bone_count == 0
            || skeleton.bone_count() != self.bone_count
            || pose.bone_count() != self.bone_count
            || !dt_seconds.is_finite()
            || dt_seconds <= 0.0
        {
            return Ok(());
        }

        fill_mmd_bone_transforms(
            pose.world_matrices(),
            model_world,
            &mut self.target_bone_mmd,
        );
        if !self.has_prev_pose {
            self.prev_bone_mmd.copy_from_slice(&self.target_bone_mmd);
            self.has_prev_pose = true;
            // Sync Bullet transforms and interpolation state on first step so jumping from
            // bind pose to the first animated frame does not inject phantom kinematic velocity.
            self.world
                .seed_rigidbodies_from_bones(&self.target_bone_mmd)
                .map_err(|err| MmdError::Physics(err.to_string()))?;
            self.world
                .settle_to_current()
                .map_err(|err| MmdError::Physics(err.to_string()))?;
        }

        // Clamp large frame hitches and interpolate kinematic limbs across fixed 120 Hz substeps
        // so fast or variable-dt frames do not tunnel limbs into skirt or hair colliders.
        let clamped_dt = dt_seconds.min(MAX_STEP_DT_SECONDS);
        self.accumulator_seconds += clamped_dt;
        let max_substeps = u32::try_from(BULLET_MMD_MAX_SUBSTEPS).unwrap_or(1);
        let mut substeps: u32 = 0;
        while self.accumulator_seconds >= BULLET_MMD_FIXED_SUBSTEP && substeps < max_substeps {
            self.accumulator_seconds -= BULLET_MMD_FIXED_SUBSTEP;
            substeps += 1;
        }
        if self.accumulator_seconds >= BULLET_MMD_FIXED_SUBSTEP {
            self.accumulator_seconds = 0.0;
        }

        for step_idx in 1..=substeps {
            let alpha = step_idx as f32 / substeps as f32;
            interpolate_mmd_bone_transforms(
                &self.prev_bone_mmd,
                &self.target_bone_mmd,
                alpha,
                &mut self.scratch_bone_mmd,
            );
            self.world
                .feed_kinematic_rigidbodies_with_options(&self.scratch_bone_mmd, false)
                .map_err(|err| MmdError::Physics(err.to_string()))?;
            self.world
                .world
                .step_with_fixed_substep(BULLET_MMD_FIXED_SUBSTEP, 0, BULLET_MMD_FIXED_SUBSTEP)
                .map_err(|err| MmdError::Physics(err.to_string()))?;
        }
        if substeps > 0 {
            self.prev_bone_mmd.copy_from_slice(&self.target_bone_mmd);
        }

        self.write_back_to_pose(skeleton, pose, model_world)
    }

    /// Runs `step_count` fixed 60 Hz frames at identity transform to settle hair and skirts.
    ///
    /// # Errors
    /// Returns [`MmdError::Physics`] if any warmup step fails.
    pub fn warmup(
        &mut self,
        skeleton: &Skeleton,
        pose: &mut Pose,
        step_count: u32,
    ) -> Result<(), MmdError> {
        self.warmup_in_world(skeleton, pose, Mat4::IDENTITY, step_count)
    }

    /// Runs `step_count` fixed 60 Hz frames with the character at `model_world`.
    ///
    /// # Errors
    /// Returns [`MmdError::Physics`] if any warmup step fails.
    pub fn warmup_in_world(
        &mut self,
        skeleton: &Skeleton,
        pose: &mut Pose,
        model_world: Mat4,
        step_count: u32,
    ) -> Result<(), MmdError> {
        for _ in 0..step_count {
            self.step_in_world(skeleton, pose, model_world, 1.0 / 60.0)?;
        }
        Ok(())
    }

    fn write_back_to_pose(
        &mut self,
        skeleton: &Skeleton,
        pose: &mut Pose,
        model_world: Mat4,
    ) -> Result<(), MmdError> {
        let current_worlds = pose.world_matrices();
        if current_worlds.len() != self.bone_count {
            return Ok(());
        }

        let inv_model = model_world.inverse();
        let inv_model_rot = extract_rotation_quat(model_world).conjugate();

        self.scratch_world.copy_from_slice(current_worlds);
        self.scratch_driven.fill(DRIVEN_NONE);

        for (&handle, binding) in self
            .world
            .rigidbody_handles
            .iter()
            .zip(self.world.rigidbody_bindings.iter())
        {
            if !binding.mode.writes_back_to_bone() {
                continue;
            }
            let Some(bone_idx) = binding.bone_index else {
                continue;
            };
            if bone_idx >= self.bone_count {
                continue;
            }

            let body_mmd = self
                .world
                .world
                .rigidbody_transform(handle)
                .map_err(|err| MmdError::Physics(err.to_string()))?;
            let bone_mmd_mat = bullet_transform_to_mat4(body_mmd)
                * bullet_transform_to_mat4(binding.bone_from_body);
            let bone_mmd = mat4_to_bullet_transform(bone_mmd_mat);

            let pos_world_rh = mmd_pos_to_rh(bone_mmd.position);
            let rot_world_rh = mmd_quat_to_rh(bone_mmd.rotation_xyzw);
            let pos_model = inv_model.transform_point3(pos_world_rh);
            let rot_model = safe_normalize_quat(inv_model_rot * rot_world_rh);
            self.scratch_world[bone_idx] = Mat4::from_rotation_translation(rot_model, pos_model);
            self.scratch_driven[bone_idx] = match binding.mode {
                PmxRigidBodyMode::DynamicBone => DRIVEN_DYNAMIC_ALIGNED,
                PmxRigidBodyMode::Dynamic
                | PmxRigidBodyMode::Static
                | PmxRigidBodyMode::Unknown => DRIVEN_DYNAMIC,
            };
        }

        let bones = skeleton.bones();
        let local = pose.local_transforms_mut();
        for &bone_id in skeleton.topo_order() {
            let idx = bone_id as usize;
            let driven = self.scratch_driven[idx];
            if driven == DRIVEN_NONE {
                if let Some(parent_id) = bones[idx].parent {
                    self.scratch_world[idx] =
                        self.scratch_world[parent_id as usize] * local[idx].to_mat4();
                }
                continue;
            }

            if driven == DRIVEN_DYNAMIC_ALIGNED {
                let aligned_pos = match bones[idx].parent {
                    Some(parent_id) => {
                        self.scratch_world[parent_id as usize].transform_point3(local[idx].position)
                    }
                    None => local[idx].position,
                };
                self.scratch_world[idx].w_axis = aligned_pos.extend(1.0);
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
                if driven == DRIVEN_DYNAMIC_ALIGNED {
                    local_tr.position = local[idx].position;
                }
                local[idx] = local_tr;
            }
        }

        pose.compute_matrices(skeleton);
        Ok(())
    }
}

fn fill_mmd_bone_transforms(
    rh_model_worlds: &[Mat4],
    model_world: Mat4,
    out_mmd: &mut [BulletTransform],
) {
    let count = rh_model_worlds.len().min(out_mmd.len());
    for i in 0..count {
        let m = model_world * rh_model_worlds[i];
        let pos_mmd = rh_pos_to_mmd(m.w_axis.truncate());
        let rot_rh = extract_rotation_quat(m);
        let rot_mmd = rh_quat_to_mmd(rot_rh);
        out_mmd[i] = BulletTransform {
            position: pos_mmd,
            rotation_xyzw: rot_mmd,
        };
    }
}

fn interpolate_mmd_bone_transforms(
    prev: &[BulletTransform],
    target: &[BulletTransform],
    alpha: f32,
    out: &mut [BulletTransform],
) {
    let count = prev.len().min(target.len()).min(out.len());
    if alpha >= 1.0 {
        out[..count].copy_from_slice(&target[..count]);
        return;
    }
    for i in 0..count {
        let p0 = Vec3::from_array(prev[i].position);
        let p1 = Vec3::from_array(target[i].position);
        let q0 = safe_normalize_quat(Quat::from_array(prev[i].rotation_xyzw));
        let mut q1 = safe_normalize_quat(Quat::from_array(target[i].rotation_xyzw));
        if q0.dot(q1) < 0.0 {
            q1 = -q1;
        }
        out[i] = BulletTransform {
            position: p0.lerp(p1, alpha).to_array(),
            rotation_xyzw: safe_normalize_quat(q0.slerp(q1, alpha)).to_array(),
        };
    }
}

fn external_shape_to_bullet(shape: MmdExternalShape, scale: Vec3) -> BulletShape {
    let sx = sanitize_positive(scale.x.abs());
    let sy = sanitize_positive(scale.y.abs());
    let sz = sanitize_positive(scale.z.abs());
    match shape {
        MmdExternalShape::Sphere { radius } => BulletShape::Sphere {
            radius: sanitize_positive(radius * sx.max(sy).max(sz) * METERS_TO_MMD),
        },
        MmdExternalShape::Cuboid { half_extents } => BulletShape::Box {
            half_extents: [
                sanitize_positive(half_extents.x * sx * METERS_TO_MMD),
                sanitize_positive(half_extents.y * sy * METERS_TO_MMD),
                sanitize_positive(half_extents.z * sz * METERS_TO_MMD),
            ],
        },
        MmdExternalShape::CapsuleY {
            half_height,
            radius,
        } => BulletShape::Capsule {
            radius: sanitize_positive(radius * sx.max(sz) * METERS_TO_MMD),
            height: sanitize_non_negative(half_height * 2.0 * sy * METERS_TO_MMD),
        },
    }
}

#[inline]
fn rh_transform_to_bullet(tr: Transform) -> BulletTransform {
    BulletTransform {
        position: rh_pos_to_mmd(tr.position),
        rotation_xyzw: rh_quat_to_mmd(tr.rotation),
    }
}

#[inline]
fn rh_transform_to_mmd_pos_euler_zyx(tr: Transform) -> ([f32; 3], [f32; 3]) {
    let pos_mmd = rh_pos_to_mmd(tr.position);
    let q_mmd = Quat::from_array(rh_quat_to_mmd(tr.rotation));
    let (rz, ry, rx) = q_mmd.to_euler(EulerRot::ZYX);
    (pos_mmd, [rx, ry, rz])
}

#[inline]
fn bullet_transform_to_mat4(t: BulletTransform) -> Mat4 {
    let q = safe_normalize_quat(Quat::from_array(t.rotation_xyzw));
    Mat4::from_rotation_translation(q, Vec3::from_array(t.position))
}

#[inline]
fn mat4_to_bullet_transform(mat: Mat4) -> BulletTransform {
    let rot = extract_rotation_quat(mat);
    BulletTransform {
        position: mat.w_axis.truncate().to_array(),
        rotation_xyzw: rot.to_array(),
    }
}

#[inline]
fn extract_rotation_quat(mat: Mat4) -> Quat {
    let x = mat.x_axis.truncate().try_normalize().unwrap_or(Vec3::X);
    let y = mat.y_axis.truncate().try_normalize().unwrap_or(Vec3::Y);
    let z = mat.z_axis.truncate().try_normalize().unwrap_or(Vec3::Z);
    safe_normalize_quat(Quat::from_mat3(&Mat3::from_cols(x, y, z)))
}

fn build_rigidbody_descriptor(
    rb: &PmxRigidBody,
    bone_count: usize,
    rest_worlds_rh: &[Mat4],
) -> PhysicsRigidBodyDescriptor {
    let shape = match rb.shape {
        RigidBodyShape::Sphere => BulletShape::Sphere {
            radius: sanitize_positive(rb.size[0]),
        },
        RigidBodyShape::Box => BulletShape::Box {
            half_extents: [
                sanitize_positive(rb.size[0]),
                sanitize_positive(rb.size[1]),
                sanitize_positive(rb.size[2]),
            ],
        },
        RigidBodyShape::Capsule => BulletShape::Capsule {
            radius: sanitize_positive(rb.size[0]),
            height: sanitize_non_negative(rb.size[1]),
        },
    };

    let mode = match rb.mode {
        RigidBodyMode::Kinematic => PmxRigidBodyMode::Static,
        RigidBodyMode::Dynamic => PmxRigidBodyMode::Dynamic,
        RigidBodyMode::DynamicAligned => PmxRigidBodyMode::DynamicBone,
    };

    let raw_bone_index = usize::try_from(rb.bone_index)
        .ok()
        .filter(|&idx| idx < bone_count);
    // Unbound kinematic bodies follow root bone 0 (matching saba); dynamic ones stay unbound.
    let bone_index = match mode {
        PmxRigidBodyMode::Static => raw_bone_index.or_else(|| (bone_count > 0).then_some(0)),
        PmxRigidBodyMode::Dynamic | PmxRigidBodyMode::DynamicBone | PmxRigidBodyMode::Unknown => {
            raw_bone_index
        }
    };

    // PMX rigid bodies store YXZ Euler angles; mmd-anim-physics-bullet expects ZYX Euler angles.
    let rb_rot_mmd = safe_normalize_quat(Quat::from_euler(
        EulerRot::YXZ,
        sanitize_finite(rb.rotation_rad[1]),
        sanitize_finite(rb.rotation_rad[0]),
        sanitize_finite(rb.rotation_rad[2]),
    ));
    let (rz, ry, rx) = rb_rot_mmd.to_euler(EulerRot::ZYX);
    let rb_pos_mmd = [
        sanitize_finite(rb.position[0]),
        sanitize_finite(rb.position[1]),
        sanitize_finite(rb.position[2]),
    ];

    let body_bind = Mat4::from_rotation_translation(rb_rot_mmd, Vec3::from_array(rb_pos_mmd));
    let (body_from_bone, bone_from_body) = match bone_index {
        Some(idx) => {
            let bone_pos_mmd = rh_pos_to_mmd(rest_worlds_rh[idx].w_axis.truncate());
            let bone_rot_mmd =
                Quat::from_array(rh_quat_to_mmd(extract_rotation_quat(rest_worlds_rh[idx])));
            let bone_bind =
                Mat4::from_rotation_translation(bone_rot_mmd, Vec3::from_array(bone_pos_mmd));
            (
                mat4_to_bullet_transform(bone_bind.inverse() * body_bind),
                mat4_to_bullet_transform(body_bind.inverse() * bone_bind),
            )
        }
        None => (
            mat4_to_bullet_transform(body_bind),
            mat4_to_bullet_transform(body_bind.inverse()),
        ),
    };

    PhysicsRigidBodyDescriptor {
        rigidbody: RigidBodyDesc {
            shape,
            position: rb_pos_mmd,
            rotation_euler: [rx, ry, rz],
            mass: if mode == PmxRigidBodyMode::Static {
                0.0
            } else {
                sanitize_non_negative(rb.mass)
            },
            linear_damping: sanitize_damping(rb.linear_damping),
            angular_damping: sanitize_damping(rb.angular_damping),
            friction: sanitize_non_negative(rb.friction),
            restitution: sanitize_non_negative(rb.restitution),
            collision_group: u16::from(rb.group_index.min(15)),
            collision_mask: rb.collision_mask,
        },
        binding: PmxRigidBodyBinding {
            bone_index,
            mode,
            body_from_bone,
            bone_from_body,
        },
    }
}

fn build_joint_descriptor(joint: &PmxJoint, body_count: usize) -> PhysicsJointDescriptor {
    let invalid = usize::MAX;
    let body_a = usize::try_from(joint.body_a)
        .ok()
        .filter(|&idx| idx < body_count)
        .unwrap_or(invalid);
    let body_b = usize::try_from(joint.body_b)
        .ok()
        .filter(|&idx| idx < body_count)
        .unwrap_or(invalid);
    let kind = if joint.kind == JOINT_KIND_SPRING_6DOF {
        PhysicsJointKind::Generic6DofSpring
    } else {
        PhysicsJointKind::Unsupported
    };

    PhysicsJointDescriptor {
        kind,
        rigidbody_a: body_a,
        rigidbody_b: body_b,
        position: sanitize_vec3(joint.position),
        rotation_euler: sanitize_vec3(joint.rotation_rad),
        translation_lower_limit: sanitize_vec3(joint.position_min),
        translation_upper_limit: sanitize_vec3(joint.position_max),
        rotation_lower_limit: sanitize_vec3(joint.rotation_min_rad),
        rotation_upper_limit: sanitize_vec3(joint.rotation_max_rad),
        spring_translation_factor: sanitize_vec3(joint.spring_position),
        spring_rotation_factor: sanitize_vec3(joint.spring_rotation),
    }
}

#[inline]
fn sanitize_finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn sanitize_non_negative(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn sanitize_damping(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, MAX_PMX_DAMPING)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_positive(v: f32) -> f32 {
    if v.is_finite() && v > 1e-4 { v } else { 1e-4 }
}

#[inline]
fn sanitize_vec3(v: [f32; 3]) -> [f32; 3] {
    [
        sanitize_finite(v[0]),
        sanitize_finite(v[1]),
        sanitize_finite(v[2]),
    ]
}

#[cfg(test)]
mod tests {
    use mani_anim::Bone;

    use crate::coords::MMD_TO_METERS;

    use super::*;

    fn make_rb(bone_index: i32, mode: RigidBodyMode, pos: [f32; 3]) -> PmxRigidBody {
        PmxRigidBody {
            name_jp: String::new(),
            name_en: String::new(),
            bone_index,
            group_index: 1,
            collision_mask: 0xFFFF,
            shape: RigidBodyShape::Sphere,
            size: [0.5, 0.5, 0.5],
            position: pos,
            rotation_rad: [0.0, 0.0, 0.0],
            mass: 1.0,
            linear_damping: 0.5,
            angular_damping: 0.5,
            restitution: 0.0,
            friction: 0.5,
            mode,
        }
    }

    #[test]
    fn bullet_rig_simulates_hanging_chain_and_resets_cleanly() {
        let skeleton = Skeleton::new(vec![
            Bone {
                name: "wrist".to_owned(),
                parent: None,
                rest_local: Transform::IDENTITY,
                inverse_bind: Mat4::IDENTITY,
            },
            Bone {
                name: "cuff".to_owned(),
                parent: Some(0),
                rest_local: Transform::from_position(Vec3::new(2.0 * MMD_TO_METERS, 0.0, 0.0)),
                inverse_bind: Mat4::from_translation(Vec3::new(-2.0 * MMD_TO_METERS, 0.0, 0.0)),
            },
        ]);
        let mut pose = Pose::from_skeleton(&skeleton);
        let pmx_bodies = vec![
            make_rb(0, RigidBodyMode::Kinematic, [0.0, 0.0, 0.0]),
            make_rb(1, RigidBodyMode::Dynamic, [2.0, 0.0, 0.0]),
        ];
        let pmx_joints = vec![PmxJoint {
            name_jp: "cuff_joint".to_owned(),
            name_en: String::new(),
            kind: 0,
            body_a: 0,
            body_b: 1,
            position: [0.0, 0.0, 0.0],
            rotation_rad: [0.0, 0.0, 0.0],
            position_min: [0.0, 0.0, 0.0],
            position_max: [0.0, 0.0, 0.0],
            rotation_min_rad: [-1.5, -1.5, -1.5],
            rotation_max_rad: [1.5, 1.5, 1.5],
            spring_position: [0.0, 0.0, 0.0],
            spring_rotation: [10.0, 10.0, 10.0],
        }];

        let mut rig = MmdPhysicsRig::new(&skeleton, &pose, &pmx_bodies, &pmx_joints).unwrap();
        assert_eq!(rig.body_count(), 2);
        assert_eq!(rig.joint_count(), 1);

        rig.warmup(&skeleton, &mut pose, 30).unwrap();
        let cuff_pos = pose.world_matrices()[1].w_axis.truncate();
        assert!(cuff_pos.is_finite());
        assert!(
            cuff_pos.y < -0.05,
            "cuff should hang downward under Bullet gravity: {cuff_pos:?}"
        );

        pose.reset_to_rest(&skeleton);
        rig.reset_to_pose(&pose).unwrap();
        rig.step(&skeleton, &mut pose, 1.0 / 120.0).unwrap();
        assert!(pose.world_matrices()[1].is_finite());
    }

    #[test]
    fn ground_plane_stops_falling_dynamic_bone_at_floor_height() {
        let skeleton = Skeleton::new(vec![Bone {
            name: "strand".to_owned(),
            parent: None,
            rest_local: Transform::from_position(Vec3::new(0.0, 0.4, 0.0)),
            inverse_bind: Mat4::from_translation(Vec3::new(0.0, -0.4, 0.0)),
        }]);
        let mut pose = Pose::from_skeleton(&skeleton);
        let pmx_bodies = vec![make_rb(0, RigidBodyMode::Dynamic, [0.0, 5.0, 0.0])];

        let mut rig = MmdPhysicsRig::new(&skeleton, &pose, &pmx_bodies, &[]).unwrap();
        rig.add_ground_plane(0.0).unwrap();
        rig.warmup(&skeleton, &mut pose, 90).unwrap();

        let y = pose.world_matrices()[0].w_axis.y;
        // Sphere radius is 0.5 MMD = 0.04 m; body must rest on top of y = 0.0 floor.
        assert!(
            y > 0.02 && y < 0.08,
            "expected strand resting on floor, got y={y}"
        );
    }

    #[cfg(feature = "world-sync")]
    #[test]
    fn attached_rapier_world_body_pushes_bullet_mmd_body() {
        use mani_physics::{BodyDesc, BodyType};

        let skeleton = Skeleton::new(vec![Bone {
            name: "hair_ball".to_owned(),
            parent: None,
            rest_local: Transform::from_position(Vec3::new(0.0, 0.2, 0.0)),
            inverse_bind: Mat4::from_translation(Vec3::new(0.0, -0.2, 0.0)),
        }]);
        let mut pose = Pose::from_skeleton(&skeleton);
        let pmx_bodies = vec![make_rb(0, RigidBodyMode::Dynamic, [0.0, 2.5, 0.0])];

        let mut rapier_world = PhysicsWorld::new();
        let prop = rapier_world
            .add_body(BodyDesc {
                body_type: BodyType::KinematicPosition,
                shape: ColliderShape::Sphere { radius: 0.15 },
                transform: Transform::from_position(Vec3::new(-0.3, 0.2, 0.0)),
                ..BodyDesc::default()
            })
            .unwrap();

        let mut rig = MmdPhysicsRig::new(&skeleton, &pose, &pmx_bodies, &[]).unwrap();
        rig.add_ground_plane(0.0).unwrap();
        rig.attach_world_body(&rapier_world, prop, 0xFFFF).unwrap();

        // Sweep the Rapier sphere across +X through the Bullet MMD body.
        for i in 0..30 {
            let x = -0.3 + (i as f32) * 0.02;
            rapier_world
                .set_transform(prop, Transform::from_position(Vec3::new(x, 0.1, 0.0)))
                .unwrap();
            rig.sync_world_bodies(&rapier_world).unwrap();
            rig.step(&skeleton, &mut pose, 1.0 / 60.0).unwrap();
        }

        let hair_x = pose.world_matrices()[0].w_axis.x;
        assert!(
            hair_x > 0.1,
            "Rapier prop should push Bullet MMD body along +X, got x={hair_x}"
        );
    }

    #[test]
    fn dynamic_bone_chain_preserves_parent_rotation_when_pose_resets_each_frame() {
        let seg_mmd = 2.0;
        let seg_m = seg_mmd * MMD_TO_METERS;
        let skeleton = Skeleton::new(vec![
            Bone {
                name: "waist".to_owned(),
                parent: None,
                rest_local: Transform::from_position(Vec3::new(0.0, 10.0 * MMD_TO_METERS, 0.0)),
                inverse_bind: Mat4::from_translation(Vec3::new(0.0, -10.0 * MMD_TO_METERS, 0.0)),
            },
            Bone {
                name: "skirt_0".to_owned(),
                parent: Some(0),
                rest_local: Transform::from_position(Vec3::new(seg_m, 0.0, 0.0)),
                inverse_bind: Mat4::from_translation(Vec3::new(-seg_m, -10.0 * MMD_TO_METERS, 0.0)),
            },
            Bone {
                name: "skirt_1".to_owned(),
                parent: Some(1),
                rest_local: Transform::from_position(Vec3::new(seg_m, 0.0, 0.0)),
                inverse_bind: Mat4::from_translation(Vec3::new(
                    -2.0 * seg_m,
                    -10.0 * MMD_TO_METERS,
                    0.0,
                )),
            },
        ]);
        let mut pose = Pose::from_skeleton(&skeleton);
        let pmx_bodies = vec![
            make_rb(0, RigidBodyMode::Kinematic, [0.0, 10.0, 0.0]),
            make_rb(1, RigidBodyMode::DynamicAligned, [seg_mmd, 10.0, 0.0]),
            make_rb(2, RigidBodyMode::DynamicAligned, [2.0 * seg_mmd, 10.0, 0.0]),
        ];
        let make_joint = |body_a, body_b, pos| PmxJoint {
            name_jp: String::new(),
            name_en: String::new(),
            kind: 0,
            body_a,
            body_b,
            position: pos,
            rotation_rad: [0.0, 0.0, 0.0],
            position_min: [0.0, 0.0, 0.0],
            position_max: [0.0, 0.0, 0.0],
            rotation_min_rad: [-1.5, -1.5, -1.5],
            rotation_max_rad: [1.5, 1.5, 1.5],
            spring_position: [0.0, 0.0, 0.0],
            spring_rotation: [2.0, 2.0, 2.0],
        };
        let pmx_joints = vec![
            make_joint(0, 1, [0.0, 10.0, 0.0]),
            make_joint(1, 2, [seg_mmd, 10.0, 0.0]),
        ];

        let mut rig = MmdPhysicsRig::new(&skeleton, &pose, &pmx_bodies, &pmx_joints).unwrap();
        rig.reset_to_pose(&pose).unwrap();

        // Simulate a VMD loop that resets pose to rest before each physics step.
        for _ in 0..45 {
            pose.reset_to_rest(&skeleton);
            rig.step(&skeleton, &mut pose, 1.0 / 60.0).unwrap();
        }

        let skirt0_pos = pose.world_matrices()[1].w_axis.truncate();
        let skirt1_pos = pose.world_matrices()[2].w_axis.truncate();
        let dist = skirt0_pos.distance(skirt1_pos);
        assert!(
            (dist - seg_m).abs() < 1e-4,
            "child Mode 2 bone length must stay exact: got {dist}, expected {seg_m}"
        );
        // Both links start horizontal along +X at y=0.8m; under gravity skirt_1 must hang below skirt_0.
        assert!(
            skirt1_pos.y < skirt0_pos.y - 0.05,
            "child Mode 2 bone should hang below parent, got skirt0={skirt0_pos:?} skirt1={skirt1_pos:?}"
        );
    }

    #[test]
    fn high_refresh_sub_substep_dt_keeps_simulated_pose_without_snapping_to_rest() {
        let skeleton = Skeleton::new(vec![
            Bone {
                name: "waist".to_owned(),
                parent: None,
                rest_local: Transform::IDENTITY,
                inverse_bind: Mat4::IDENTITY,
            },
            Bone {
                name: "skirt".to_owned(),
                parent: Some(0),
                rest_local: Transform::from_position(Vec3::new(2.0 * MMD_TO_METERS, 0.0, 0.0)),
                inverse_bind: Mat4::from_translation(Vec3::new(-2.0 * MMD_TO_METERS, 0.0, 0.0)),
            },
        ]);
        let mut pose = Pose::from_skeleton(&skeleton);
        let pmx_bodies = vec![
            make_rb(0, RigidBodyMode::Kinematic, [0.0, 0.0, 0.0]),
            make_rb(1, RigidBodyMode::Dynamic, [2.0, 0.0, 0.0]),
        ];
        let pmx_joints = vec![PmxJoint {
            name_jp: String::new(),
            name_en: String::new(),
            kind: 0,
            body_a: 0,
            body_b: 1,
            position: [0.0, 0.0, 0.0],
            rotation_rad: [0.0, 0.0, 0.0],
            position_min: [0.0, 0.0, 0.0],
            position_max: [0.0, 0.0, 0.0],
            rotation_min_rad: [-1.5, -1.5, -1.5],
            rotation_max_rad: [1.5, 1.5, 1.5],
            spring_position: [0.0, 0.0, 0.0],
            spring_rotation: [2.0, 2.0, 2.0],
        }];

        let mut rig = MmdPhysicsRig::new(&skeleton, &pose, &pmx_bodies, &pmx_joints).unwrap();
        rig.reset_to_pose(&pose).unwrap();
        // Simulate a 250ms startup hitch followed by 240 Hz frames.
        rig.step(&skeleton, &mut pose, 0.25).unwrap();
        for _ in 0..80 {
            pose.reset_to_rest(&skeleton);
            rig.step(&skeleton, &mut pose, 1.0 / 240.0).unwrap();
            let y = pose.world_matrices()[1].w_axis.y;
            assert!(
                y.is_finite() && y < 0.0,
                "zero-substep 240Hz frame must retain simulated pose, got y={y}"
            );
        }
    }

    #[test]
    fn kinematic_anchor_collides_with_jointed_dynamic_body_when_mask_allows() {
        let skeleton = Skeleton::new(vec![
            Bone {
                name: "pelvis".to_owned(),
                parent: None,
                rest_local: Transform::from_position(Vec3::new(0.0, 10.0 * MMD_TO_METERS, 0.0)),
                inverse_bind: Mat4::from_translation(Vec3::new(0.0, -10.0 * MMD_TO_METERS, 0.0)),
            },
            Bone {
                name: "skirt_root".to_owned(),
                parent: Some(0),
                rest_local: Transform::from_position(Vec3::new(0.8 * MMD_TO_METERS, 0.0, 0.0)),
                inverse_bind: Mat4::from_translation(Vec3::new(
                    -0.8 * MMD_TO_METERS,
                    -10.0 * MMD_TO_METERS,
                    0.0,
                )),
            },
        ]);
        let mut pose = Pose::from_skeleton(&skeleton);
        let mut pelvis = make_rb(0, RigidBodyMode::Kinematic, [0.0, 10.0, 0.0]);
        pelvis.group_index = 0;
        pelvis.size = [1.0, 1.0, 1.0];
        let mut skirt = make_rb(1, RigidBodyMode::Dynamic, [0.8, 10.0, 0.0]);
        skirt.group_index = 1;
        skirt.size = [0.5, 0.5, 0.5];
        let pmx_bodies = vec![pelvis, skirt];
        let pmx_joints = vec![PmxJoint {
            name_jp: String::new(),
            name_en: String::new(),
            kind: 0,
            body_a: 0,
            body_b: 1,
            position: [0.8, 10.0, 0.0],
            rotation_rad: [0.0, 0.0, 0.0],
            position_min: [-2.0, -2.0, -2.0],
            position_max: [2.0, 2.0, 2.0],
            rotation_min_rad: [-1.5, -1.5, -1.5],
            rotation_max_rad: [1.5, 1.5, 1.5],
            spring_position: [0.0, 0.0, 0.0],
            spring_rotation: [0.0, 0.0, 0.0],
        }];

        let mut rig = MmdPhysicsRig::new(&skeleton, &pose, &pmx_bodies, &pmx_joints).unwrap();
        assert_eq!(rig.body_count(), 2);
        rig.reset_to_pose(&pose).unwrap();
        rig.warmup(&skeleton, &mut pose, 15).unwrap();

        let pelvis_pos = pose.world_matrices()[0].w_axis.truncate();
        let skirt_pos = pose.world_matrices()[1].w_axis.truncate();
        let dist_mmd = pelvis_pos.distance(skirt_pos) * METERS_TO_MMD;
        // Combined sphere radii = 1.0 + 0.5 = 1.5 MMD; skirt must be pushed out of pelvis.
        assert!(
            dist_mmd > 1.35,
            "jointed skirt body must collide with pelvis when mask allows, got dist={dist_mmd}"
        );
    }

    #[test]
    fn reset_at_offset_world_pose_injects_no_phantom_kinematic_velocity() {
        let skeleton = Skeleton::new(vec![
            Bone {
                name: "pelvis".to_owned(),
                parent: None,
                rest_local: Transform::from_position(Vec3::new(0.0, 10.0 * MMD_TO_METERS, 0.0)),
                inverse_bind: Mat4::from_translation(Vec3::new(0.0, -10.0 * MMD_TO_METERS, 0.0)),
            },
            Bone {
                name: "skirt".to_owned(),
                parent: Some(0),
                rest_local: Transform::from_position(Vec3::new(1.55 * MMD_TO_METERS, 0.0, 0.0)),
                inverse_bind: Mat4::from_translation(Vec3::new(
                    -1.55 * MMD_TO_METERS,
                    -10.0 * MMD_TO_METERS,
                    0.0,
                )),
            },
        ]);
        let mut pose = Pose::from_skeleton(&skeleton);
        let mut pelvis = make_rb(0, RigidBodyMode::Kinematic, [0.0, 10.0, 0.0]);
        pelvis.group_index = 0;
        pelvis.size = [1.0, 1.0, 1.0];
        let mut skirt = make_rb(1, RigidBodyMode::Dynamic, [1.55, 10.0, 0.0]);
        skirt.group_index = 1;
        skirt.size = [0.5, 0.5, 0.5];
        let pmx_bodies = vec![pelvis, skirt];
        let pmx_joints = vec![PmxJoint {
            name_jp: String::new(),
            name_en: String::new(),
            kind: 0,
            body_a: 0,
            body_b: 1,
            position: [1.55, 10.0, 0.0],
            rotation_rad: [0.0, 0.0, 0.0],
            position_min: [-2.0, -2.0, -2.0],
            position_max: [2.0, 2.0, 2.0],
            rotation_min_rad: [-1.5, -1.5, -1.5],
            rotation_max_rad: [1.5, 1.5, 1.5],
            spring_position: [0.0, 0.0, 0.0],
            spring_rotation: [0.0, 0.0, 0.0],
        }];

        let mut rig = MmdPhysicsRig::new(&skeleton, &pose, &pmx_bodies, &pmx_joints).unwrap();
        let far_world = Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0));
        rig.reset_to_pose_in_world(&pose, far_world).unwrap();
        rig.step_in_world(&skeleton, &mut pose, far_world, 1.0 / 60.0)
            .unwrap();

        let skirt_x = pose.world_matrices()[1].w_axis.x;
        let expected_x = 1.55 * MMD_TO_METERS;
        assert!(
            (skirt_x - expected_x).abs() < 0.05,
            "reset at offset world must not blast skirt laterally, got x={skirt_x}, expected ~{expected_x}"
        );
    }

    #[test]
    fn unit_and_over_unit_pmx_damping_does_not_freeze_or_nan_dynamic_body() {
        let skeleton = Skeleton::new(vec![
            Bone {
                name: "chest".to_owned(),
                parent: None,
                rest_local: Transform::IDENTITY,
                inverse_bind: Mat4::IDENTITY,
            },
            Bone {
                name: "tie".to_owned(),
                parent: Some(0),
                rest_local: Transform::from_position(Vec3::new(2.0 * MMD_TO_METERS, 0.0, 0.0)),
                inverse_bind: Mat4::from_translation(Vec3::new(-2.0 * MMD_TO_METERS, 0.0, 0.0)),
            },
        ]);
        let mut pose = Pose::from_skeleton(&skeleton);
        let mut tie = make_rb(1, RigidBodyMode::Dynamic, [2.0, 0.0, 0.0]);
        tie.linear_damping = 1.0;
        tie.angular_damping = 1.5;
        let pmx_bodies = vec![make_rb(0, RigidBodyMode::Kinematic, [0.0, 0.0, 0.0]), tie];
        let pmx_joints = vec![PmxJoint {
            name_jp: String::new(),
            name_en: String::new(),
            kind: 0,
            body_a: 0,
            body_b: 1,
            position: [0.0, 0.0, 0.0],
            rotation_rad: [0.0, 0.0, 0.0],
            position_min: [0.0, 0.0, 0.0],
            position_max: [0.0, 0.0, 0.0],
            rotation_min_rad: [-1.5, -1.5, -1.5],
            rotation_max_rad: [1.5, 1.5, 1.5],
            spring_position: [0.0, 0.0, 0.0],
            spring_rotation: [0.0, 0.0, 0.0],
        }];

        let mut rig = MmdPhysicsRig::new(&skeleton, &pose, &pmx_bodies, &pmx_joints).unwrap();
        rig.reset_to_pose(&pose).unwrap();
        rig.warmup(&skeleton, &mut pose, 30).unwrap();

        let tie_pos = pose.world_matrices()[1].w_axis.truncate();
        assert!(tie_pos.is_finite(), "damping > 1.0 must never produce NaN");
        assert!(
            tie_pos.y < -0.05,
            "damping == 1.0 must not freeze tie in mid-air, got {tie_pos:?}"
        );
    }
}
