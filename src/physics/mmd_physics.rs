use glam::{EulerRot, Mat4, Quat, Vec3};
use rapier3d::prelude::*;

use crate::anim::skeleton::Skeleton;
use rmmd::MMD_TO_METERS;
use rmmd::pmx::{PmxModel, RigidBodyMode, RigidBodyShape};

const FIXED_STEP_SECONDS: f32 = 1.0 / 60.0;
const MAX_STEP_DT_SECONDS: f32 = 1.0 / 30.0;
const AXIS_LOCK_EPS: f32 = 1e-4;
const MAX_MOTOR_STIFFNESS: f32 = 60.0;
const MAX_DYNAMIC_LINVEL: f32 = 15.0;
const MAX_DYNAMIC_ANGVEL: f32 = 30.0;

#[derive(Copy, Clone, Debug)]
pub struct MmdPhysicsOptions {
    pub enable_ground: bool,
}

impl Default for MmdPhysicsOptions {
    fn default() -> Self {
        Self {
            enable_ground: true,
        }
    }
}

struct MmdBodyEntry {
    bone_index: i32,
    mode: RigidBodyMode,
    bone_to_body: Mat4,
    body_to_bone: Mat4,
    rb_handle: RigidBodyHandle,
}

/// MMD cloth/hair rigid body and spring-joint simulation backed by Rapier3D.
pub struct MmdPhysicsWorld {
    gravity: Vector<Real>,
    integration_parameters: IntegrationParameters,
    physics_pipeline: PhysicsPipeline,
    island_manager: IslandManager,
    broad_phase: DefaultBroadPhase,
    narrow_phase: NarrowPhase,
    rigid_body_set: RigidBodySet,
    collider_set: ColliderSet,
    impulse_joint_set: ImpulseJointSet,
    multibody_joint_set: MultibodyJointSet,
    ccd_solver: CCDSolver,
    bodies: Vec<MmdBodyEntry>,
    initialized_pose: bool,
    accumulator: f32,
}

impl MmdPhysicsWorld {
    pub fn from_pmx(model: &PmxModel, options: MmdPhysicsOptions) -> Self {
        let integration_parameters = IntegrationParameters {
            dt: FIXED_STEP_SECONDS,
            ..Default::default()
        };

        let mut rigid_body_set = RigidBodySet::new();
        let mut collider_set = ColliderSet::new();
        let mut impulse_joint_set = ImpulseJointSet::new();

        if options.enable_ground {
            let ground = ColliderBuilder::cuboid(100.0, 0.5, 100.0)
                .translation(vector![0.0, -0.5, 0.0])
                .friction(0.5)
                .build();
            collider_set.insert(ground);
        }

        let mut bodies = Vec::with_capacity(model.rigid_bodies.len());
        let mut rb_handles = Vec::with_capacity(model.rigid_bodies.len());

        for rb in &model.rigid_bodies {
            let pos_rh = Vec3::new(
                rb.position[0] * MMD_TO_METERS,
                rb.position[1] * MMD_TO_METERS,
                -rb.position[2] * MMD_TO_METERS,
            );
            let rot_rh = pmx_euler_to_rh_quat(rb.rotation_rad);
            let rb_mat = Mat4::from_rotation_translation(rot_rh, pos_rh);

            let has_valid_bone =
                rb.bone_index >= 0 && (rb.bone_index as usize) < model.bones.len();
            let bone_mat = if has_valid_bone {
                let bp = model.bones[rb.bone_index as usize].position;
                Mat4::from_translation(Vec3::new(
                    bp[0] * MMD_TO_METERS,
                    bp[1] * MMD_TO_METERS,
                    -bp[2] * MMD_TO_METERS,
                ))
            } else {
                Mat4::IDENTITY
            };

            let bone_to_body = bone_mat.inverse() * rb_mat;
            let body_to_bone = bone_to_body.inverse();

            let is_kinematic = rb.mode == RigidBodyMode::Kinematic;
            let iso = mat_to_iso(rb_mat);
            let builder = if is_kinematic {
                RigidBodyBuilder::kinematic_position_based()
            } else {
                RigidBodyBuilder::dynamic()
                    .linear_damping(rb.linear_damping.clamp(0.0, 10.0) * 4.0)
                    .angular_damping(rb.angular_damping.clamp(0.0, 10.0) * 4.0)
                    .can_sleep(false)
            }
            .position(iso);

            let rb_handle = rigid_body_set.insert(builder.build());
            let shape = match rb.shape {
                RigidBodyShape::Sphere => {
                    SharedShape::ball((rb.size[0] * MMD_TO_METERS).max(1e-3))
                }
                RigidBodyShape::Box => SharedShape::cuboid(
                    (rb.size[0] * MMD_TO_METERS).max(1e-3),
                    (rb.size[1] * MMD_TO_METERS).max(1e-3),
                    (rb.size[2] * MMD_TO_METERS).max(1e-3),
                ),
                RigidBodyShape::Capsule => SharedShape::capsule_y(
                    (rb.size[1] * 0.5 * MMD_TO_METERS).max(1e-3),
                    (rb.size[0] * MMD_TO_METERS).max(1e-3),
                ),
            };

            let group_bit = 1u32 << (rb.group_index.min(15));
            let mask_bits = u32::from(rb.collision_mask);
            let mut col = ColliderBuilder::new(shape)
                .friction(rb.friction)
                .restitution(rb.restitution)
                .collision_groups(InteractionGroups::new(
                    Group::from_bits_truncate(group_bit),
                    Group::from_bits_truncate(mask_bits),
                ));
            if !is_kinematic {
                col = col.mass(rb.mass.max(0.01));
            }
            collider_set.insert_with_parent(col.build(), rb_handle, &mut rigid_body_set);

            rb_handles.push(rb_handle);
            bodies.push(MmdBodyEntry {
                bone_index: if has_valid_bone { rb.bone_index } else { -1 },
                mode: rb.mode,
                bone_to_body,
                body_to_bone,
                rb_handle,
            });
        }

        for j in &model.joints {
            if j.body_a < 0
                || j.body_b < 0
                || (j.body_a as usize) >= rb_handles.len()
                || (j.body_b as usize) >= rb_handles.len()
            {
                continue;
            }
            let ha = rb_handles[j.body_a as usize];
            let hb = rb_handles[j.body_b as usize];
            let pos_rh = Vec3::new(
                j.position[0] * MMD_TO_METERS,
                j.position[1] * MMD_TO_METERS,
                -j.position[2] * MMD_TO_METERS,
            );
            let rot_rh = pmx_euler_to_rh_quat(j.rotation_rad);
            let joint_iso = mat_to_iso(Mat4::from_rotation_translation(rot_rh, pos_rh));
            let local_a = rigid_body_set[ha].position().inverse() * joint_iso;
            let local_b = rigid_body_set[hb].position().inverse() * joint_iso;

            let lin_x = ordered_pair(
                j.position_min[0] * MMD_TO_METERS,
                j.position_max[0] * MMD_TO_METERS,
            );
            let lin_y = ordered_pair(
                j.position_min[1] * MMD_TO_METERS,
                j.position_max[1] * MMD_TO_METERS,
            );
            let lin_z = ordered_pair(
                -j.position_max[2] * MMD_TO_METERS,
                -j.position_min[2] * MMD_TO_METERS,
            );
            let ang_x = ordered_pair(-j.rotation_max_rad[0], -j.rotation_min_rad[0]);
            let ang_y = ordered_pair(-j.rotation_max_rad[1], -j.rotation_min_rad[1]);
            let ang_z = ordered_pair(j.rotation_min_rad[2], j.rotation_max_rad[2]);

            let axis_specs = [
                (JointAxis::LinX, JointAxesMask::LIN_X, lin_x, j.spring_position[0]),
                (JointAxis::LinY, JointAxesMask::LIN_Y, lin_y, j.spring_position[1]),
                (JointAxis::LinZ, JointAxesMask::LIN_Z, lin_z, j.spring_position[2]),
                (JointAxis::AngX, JointAxesMask::ANG_X, ang_x, j.spring_rotation[0]),
                (JointAxis::AngY, JointAxesMask::ANG_Y, ang_y, j.spring_rotation[1]),
                (JointAxis::AngZ, JointAxesMask::ANG_Z, ang_z, j.spring_rotation[2]),
            ];

            let mut locked_axes = JointAxesMask::empty();
            for &(_, mask, (lo, hi), _) in &axis_specs {
                if (hi - lo).abs() <= AXIS_LOCK_EPS && lo.abs() <= AXIS_LOCK_EPS {
                    locked_axes |= mask;
                }
            }

            // Bullet disables contacts between bodies linked by an MMD joint.
            let mut builder = GenericJointBuilder::new(locked_axes)
                .contacts_enabled(false)
                .local_frame1(local_a)
                .local_frame2(local_b);
            for &(axis, mask, (lo, hi), _) in &axis_specs {
                if !locked_axes.contains(mask) {
                    builder = builder.limits(axis, [lo, hi]);
                }
            }
            let mut joint = builder.build();

            for &(axis, mask, _, raw_stiffness) in &axis_specs {
                if locked_axes.contains(mask) || raw_stiffness <= 0.0 {
                    continue;
                }
                let stiffness = raw_stiffness.min(MAX_MOTOR_STIFFNESS);
                let damping = (2.0 * stiffness.sqrt()).max(1.0);
                joint.set_motor_model(axis, MotorModel::AccelerationBased);
                joint.set_motor_position(axis, 0.0, stiffness, damping);
            }
            impulse_joint_set.insert(ha, hb, joint, true);
        }

        Self {
            gravity: vector![0.0, -9.81, 0.0],
            integration_parameters,
            physics_pipeline: PhysicsPipeline::new(),
            island_manager: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            rigid_body_set,
            collider_set,
            impulse_joint_set,
            multibody_joint_set: MultibodyJointSet::new(),
            ccd_solver: CCDSolver::new(),
            bodies,
            initialized_pose: false,
            accumulator: 0.0,
        }
    }

    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    pub fn reset_pose(&mut self, skel: &Skeleton) {
        self.reset_pose_with_root(skel, None);
    }

    pub fn reset_pose_with_root(&mut self, skel: &Skeleton, model_root: Option<Mat4>) {
        let root = model_root.unwrap_or(Mat4::IDENTITY);
        for entry in &self.bodies {
            let bone_mat = if entry.bone_index >= 0
                && (entry.bone_index as usize) < skel.world_matrices.len()
            {
                skel.world_matrices[entry.bone_index as usize]
            } else {
                Mat4::IDENTITY
            };
            let world_mat = root * bone_mat * entry.bone_to_body;
            if let Some(rb) = self.rigid_body_set.get_mut(entry.rb_handle) {
                rb.set_position(mat_to_iso(world_mat), true);
                rb.set_linvel(vector![0.0, 0.0, 0.0], true);
                rb.set_angvel(vector![0.0, 0.0, 0.0], true);
            }
        }
        self.initialized_pose = true;
    }

    pub fn step(&mut self, skel: &mut Skeleton, dt_seconds: f32) {
        self.step_with_model_root(skel, dt_seconds, None);
    }

    pub fn step_with_model_root(
        &mut self,
        skel: &mut Skeleton,
        dt_seconds: f32,
        model_root: Option<Mat4>,
    ) {
        if self.bodies.is_empty() {
            return;
        }
        if !self.initialized_pose {
            self.reset_pose_with_root(skel, model_root);
        }

        let root = model_root.unwrap_or(Mat4::IDENTITY);
        let inv_root = model_root.map(|m| m.inverse()).unwrap_or(Mat4::IDENTITY);

        let mut kinematic_targets: Vec<(RigidBodyHandle, Isometry<Real>, Isometry<Real>)> =
            Vec::new();
        for entry in &self.bodies {
            if entry.mode != RigidBodyMode::Kinematic {
                continue;
            }
            let bone_mat = if entry.bone_index >= 0
                && (entry.bone_index as usize) < skel.world_matrices.len()
            {
                skel.world_matrices[entry.bone_index as usize]
            } else {
                Mat4::IDENTITY
            };
            let target = mat_to_iso(root * bone_mat * entry.bone_to_body);
            if let Some(rb) = self.rigid_body_set.get(entry.rb_handle) {
                kinematic_targets.push((entry.rb_handle, *rb.position(), target));
            }
        }

        if dt_seconds > 0.0 {
            self.accumulator += dt_seconds.min(MAX_STEP_DT_SECONDS);
            let substeps = (self.accumulator / FIXED_STEP_SECONDS).floor() as u32;
            for step_idx in 0..substeps {
                let alpha = ((step_idx + 1) as f32) / (substeps as f32);
                for &(handle, start_iso, end_iso) in &kinematic_targets {
                    if let Some(rb) = self.rigid_body_set.get_mut(handle) {
                        rb.set_next_kinematic_position(start_iso.lerp_slerp(&end_iso, alpha));
                    }
                }
                self.physics_pipeline.step(
                    &self.gravity,
                    &self.integration_parameters,
                    &mut self.island_manager,
                    &mut self.broad_phase,
                    &mut self.narrow_phase,
                    &mut self.rigid_body_set,
                    &mut self.collider_set,
                    &mut self.impulse_joint_set,
                    &mut self.multibody_joint_set,
                    &mut self.ccd_solver,
                    None,
                    &(),
                    &(),
                );
                self.clamp_dynamic_bodies(skel, root);
                self.accumulator -= FIXED_STEP_SECONDS;
            }
        }

        let bone_count = skel.world_matrices.len();
        let mut physics_results: Vec<Option<(Mat4, RigidBodyMode)>> = vec![None; bone_count];
        for entry in &self.bodies {
            if entry.mode == RigidBodyMode::Kinematic || entry.bone_index < 0 {
                continue;
            }
            let bi = entry.bone_index as usize;
            if bi >= bone_count {
                continue;
            }
            if let Some(rb) = self.rigid_body_set.get(entry.rb_handle) {
                let body_mat = inv_root * iso_to_mat(*rb.position());
                let bone_mat = body_mat * entry.body_to_bone;
                physics_results[bi] = Some((bone_mat, entry.mode));
            }
        }

        // Write back in topological order so DynamicAligned chains and non-physics descendants stay coherent.
        let mut affected = vec![false; bone_count];
        for ti in 0..skel.topo_order.len() {
            let bi = skel.topo_order[ti];
            let parent = skel.bones[bi].parent_index;
            let parent_affected =
                parent >= 0 && (parent as usize) < bone_count && affected[parent as usize];

            if let Some((mut bone_mat, mode)) = physics_results[bi] {
                if mode == RigidBodyMode::DynamicAligned {
                    let anchored_pos = if parent >= 0 && (parent as usize) < bone_count {
                        let b = &skel.bones[bi];
                        let local_pos = b.local_offset + b.local_pos + b.append_pos;
                        skel.world_matrices[parent as usize]
                            .transform_point3(local_pos)
                            .extend(1.0)
                    } else {
                        skel.world_matrices[bi].w_axis
                    };
                    bone_mat.w_axis = anchored_pos;
                }
                skel.world_matrices[bi] = bone_mat;
                affected[bi] = true;
            } else if parent_affected {
                skel.update_bone_world(bi);
                affected[bi] = true;
            }
        }
    }

    fn clamp_dynamic_bodies(&mut self, skel: &Skeleton, root: Mat4) {
        for entry in &self.bodies {
            if entry.mode == RigidBodyMode::Kinematic {
                continue;
            }
            let Some(rb) = self.rigid_body_set.get_mut(entry.rb_handle) else {
                continue;
            };
            let pos = rb.position().translation.vector;
            let lv = *rb.linvel();
            let av = *rb.angvel();
            if !pos.iter().all(|v| v.is_finite())
                || !lv.iter().all(|v| v.is_finite())
                || !av.iter().all(|v| v.is_finite())
            {
                let bone_mat = if entry.bone_index >= 0
                    && (entry.bone_index as usize) < skel.world_matrices.len()
                {
                    skel.world_matrices[entry.bone_index as usize]
                } else {
                    Mat4::IDENTITY
                };
                rb.set_position(mat_to_iso(root * bone_mat * entry.bone_to_body), true);
                rb.set_linvel(vector![0.0, 0.0, 0.0], true);
                rb.set_angvel(vector![0.0, 0.0, 0.0], true);
                continue;
            }
            let lin_speed = lv.norm();
            if lin_speed > MAX_DYNAMIC_LINVEL {
                rb.set_linvel(lv * (MAX_DYNAMIC_LINVEL / lin_speed), false);
            }
            let ang_speed = av.norm();
            if ang_speed > MAX_DYNAMIC_ANGVEL {
                rb.set_angvel(av * (MAX_DYNAMIC_ANGVEL / ang_speed), false);
            }
        }
    }
}

fn ordered_pair(a: f32, b: f32) -> (f32, f32) {
    if a <= b { (a, b) } else { (b, a) }
}

fn pmx_euler_to_rh_quat(rot_rad: [f32; 3]) -> Quat {
    Quat::from_euler(EulerRot::YXZ, -rot_rad[1], -rot_rad[0], rot_rad[2]).normalize()
}

fn mat_to_iso(mat: Mat4) -> Isometry<Real> {
    let (_, q, t) = mat.to_scale_rotation_translation();
    let q = q.normalize();
    let rot = nalgebra::UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
        q.w, q.x, q.y, q.z,
    ));
    Isometry::from_parts(Translation::new(t.x, t.y, t.z), rot)
}

fn iso_to_mat(iso: Isometry<Real>) -> Mat4 {
    let t = iso.translation.vector;
    let q = iso.rotation.quaternion();
    Mat4::from_rotation_translation(
        Quat::from_xyzw(q.i, q.j, q.k, q.w).normalize(),
        Vec3::new(t.x, t.y, t.z),
    )
}
