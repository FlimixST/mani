use std::fmt;
use std::num::NonZeroUsize;
use std::vec::Drain;

use glam::{Quat, Vec3};
use mani_core::{Handle, Pool, Transform};
use rapier3d::crossbeam::channel::{self, Receiver};
use rapier3d::dynamics::{
    CCDSolver, FixedJointBuilder, GenericJoint, GenericJointBuilder, ImpulseJointSet,
    IntegrationParameters, IslandManager, JointAxesMask, JointAxis as RapierJointAxis,
    MotorModel as RapierMotorModel, MultibodyJointSet, RevoluteJointBuilder, RigidBodyBuilder,
    RigidBodySet, SphericalJointBuilder,
};
use rapier3d::geometry::{
    ColliderBuilder, ColliderSet, CollisionEvent as RapierCollisionEvent, CollisionEventFlags,
    DefaultBroadPhase, Group, InteractionGroups, NarrowPhase, Ray, SharedShape,
};
use rapier3d::na::{Isometry3, Point3, Quaternion, Translation3, Unit, UnitQuaternion, Vector3};
use rapier3d::parry::query::ShapeCastOptions;
use rapier3d::pipeline::{
    ActiveEvents, ChannelEventCollector, PhysicsPipeline, QueryFilter as RapierQueryFilter,
    QueryFilterFlags, QueryPipeline,
};

use crate::error::PhysicsError;
use crate::types::{
    BodyDesc, BodyEntry, BodyHandle, BodyType, ColliderShape, CollisionEvent, CollisionEventKind,
    CollisionGroups, FixedJointDesc, GenericJointDesc, JointAxis, JointAxisMask, JointEntry,
    JointHandle, JointLimits, JointMotor, JointMotorModel, QueryFilter, RaycastHit,
    RevoluteJointDesc, ShapecastHit, SphericalJointDesc,
};

const DEFAULT_GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);
const DEFAULT_FIXED_TIMESTEP: f32 = 1.0 / 60.0;
const DEFAULT_MAX_SUBSTEPS: u32 = 8;
const COLLISION_EVENTS_MAX: usize = 65_536;

/// 3D rigid-body physics world backed by Rapier3D with generational handles.
pub struct PhysicsWorld {
    gravity: Vec3,
    fixed_timestep: f32,
    max_substeps: u32,
    accumulator: f32,
    query_dirty: bool,

    pipeline: PhysicsPipeline,
    integration_parameters: IntegrationParameters,
    island_manager: IslandManager,
    broad_phase: DefaultBroadPhase,
    narrow_phase: NarrowPhase,
    rigid_body_set: RigidBodySet,
    collider_set: ColliderSet,
    impulse_joint_set: ImpulseJointSet,
    multibody_joint_set: MultibodyJointSet,
    ccd_solver: CCDSolver,
    query_pipeline: QueryPipeline,
    event_collector: ChannelEventCollector,
    collision_rx: Receiver<RapierCollisionEvent>,

    bodies: Pool<BodyEntry>,
    joints: Pool<JointEntry>,
    collision_events: Vec<CollisionEvent>,
}

impl fmt::Debug for PhysicsWorld {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhysicsWorld")
            .field("gravity", &self.gravity)
            .field("fixed_timestep", &self.fixed_timestep)
            .field("max_substeps", &self.max_substeps)
            .field("body_count", &self.bodies.len())
            .field("joint_count", &self.joints.len())
            .field("query_dirty", &self.query_dirty)
            .finish()
    }
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsWorld {
    /// Creates a world with Earth gravity (`-9.81` on Y) and a 60 Hz fixed timestep.
    #[must_use]
    pub fn new() -> Self {
        let (collision_tx, collision_rx) = channel::unbounded();
        // Drop the contact-force receiver immediately so Rapier never queues unused events.
        let (contact_force_tx, _) = channel::bounded(0);
        let event_collector = ChannelEventCollector::new(collision_tx, contact_force_tx);
        let integration_parameters = IntegrationParameters {
            dt: DEFAULT_FIXED_TIMESTEP,
            ..IntegrationParameters::default()
        };

        Self {
            gravity: DEFAULT_GRAVITY,
            fixed_timestep: DEFAULT_FIXED_TIMESTEP,
            max_substeps: DEFAULT_MAX_SUBSTEPS,
            accumulator: 0.0,
            query_dirty: false,
            pipeline: PhysicsPipeline::new(),
            integration_parameters,
            island_manager: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            rigid_body_set: RigidBodySet::new(),
            collider_set: ColliderSet::new(),
            impulse_joint_set: ImpulseJointSet::new(),
            multibody_joint_set: MultibodyJointSet::new(),
            ccd_solver: CCDSolver::new(),
            query_pipeline: QueryPipeline::new(),
            event_collector,
            collision_rx,
            bodies: Pool::new(),
            joints: Pool::new(),
            collision_events: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub fn gravity(&self) -> Vec3 {
        self.gravity
    }

    /// Sets world gravity; non-finite vectors are ignored.
    #[inline]
    pub fn set_gravity(&mut self, gravity: Vec3) {
        if gravity.is_finite() {
            self.gravity = gravity;
        }
    }

    #[inline]
    #[must_use]
    pub fn fixed_timestep(&self) -> f32 {
        self.fixed_timestep
    }

    /// Configures the fixed simulation step size in seconds.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidTimestep`] when `dt_seconds` is not finite or `<= 0.0`.
    pub fn set_fixed_timestep(&mut self, dt_seconds: f32) -> Result<(), PhysicsError> {
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return Err(PhysicsError::InvalidTimestep(dt_seconds));
        }
        self.fixed_timestep = dt_seconds;
        self.integration_parameters.dt = dt_seconds;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub fn max_substeps(&self) -> u32 {
        self.max_substeps
    }

    #[inline]
    pub fn set_max_substeps(&mut self, max_substeps: u32) {
        self.max_substeps = max_substeps.max(1);
    }

    #[inline]
    #[must_use]
    pub fn solver_iterations(&self) -> usize {
        self.integration_parameters.num_solver_iterations.get()
    }

    #[inline]
    pub fn set_solver_iterations(&mut self, iterations: usize) {
        if let Some(nz) = NonZeroUsize::new(iterations.max(1)) {
            self.integration_parameters.num_solver_iterations = nz;
        }
    }

    /// Configures internal PGS and stabilization sub-iterations for stiff multi-link joint chains.
    #[inline]
    pub fn set_internal_iterations(
        &mut self,
        pgs_iterations: usize,
        stabilization_iterations: usize,
    ) {
        self.integration_parameters.num_internal_pgs_iterations = pgs_iterations.max(1);
        self.integration_parameters
            .num_internal_stabilization_iterations = stabilization_iterations.max(1);
    }

    /// Sets the characteristic length scale in meters used by Rapier's tolerances and stabilization.
    #[inline]
    pub fn set_length_unit(&mut self, length_unit: f32) {
        if length_unit.is_finite() && length_unit > 1e-4 {
            self.integration_parameters.length_unit = length_unit;
        }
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

    /// Adds a rigid body with a single primitive collider scaled by `desc.transform.scale`.
    ///
    /// # Errors
    /// Returns an error if scale, shape dimensions, or explicit mass are invalid, or if the
    /// body pool is full.
    pub fn add_body(&mut self, desc: BodyDesc) -> Result<BodyHandle, PhysicsError> {
        validate_scale(desc.transform.scale)?;
        let shape = build_scaled_shape(desc.shape, desc.transform.scale)?;
        self.insert_body_with_shape(desc, shape)
    }

    /// Adds a static or kinematic triangle mesh body scaled by `desc.transform.scale`.
    ///
    /// # Errors
    /// Returns [`PhysicsError::EmptyMesh`] when `vertices` or `indices` is empty, or an error
    /// if scale, mass, or pool capacity validation fails.
    pub fn add_triangle_mesh(
        &mut self,
        vertices: &[Vec3],
        indices: &[[u32; 3]],
        desc: BodyDesc,
    ) -> Result<BodyHandle, PhysicsError> {
        if vertices.is_empty() || indices.is_empty() {
            return Err(PhysicsError::EmptyMesh);
        }
        if vertices.iter().any(|v| !v.is_finite()) {
            return Err(PhysicsError::InvalidParameter {
                name: "vertices",
                reason: "must be finite",
            });
        }
        validate_scale(desc.transform.scale)?;

        let scale = desc.transform.scale;
        let scaled_points: Vec<Point3<f32>> = vertices
            .iter()
            .map(|v| {
                let scaled = *v * scale;
                Point3::new(scaled.x, scaled.y, scaled.z)
            })
            .collect();
        let shape = SharedShape::trimesh(scaled_points, indices.to_vec())
            .map_err(|_| PhysicsError::EmptyMesh)?;

        self.insert_body_with_shape(desc, shape)
    }

    fn insert_body_with_shape(
        &mut self,
        desc: BodyDesc,
        shape: SharedShape,
    ) -> Result<BodyHandle, PhysicsError> {
        validate_body_params(&desc)?;

        let iso = transform_to_isometry(desc.transform);
        let mut rb_builder = match desc.body_type {
            BodyType::Dynamic => RigidBodyBuilder::dynamic(),
            BodyType::Fixed => RigidBodyBuilder::fixed(),
            BodyType::KinematicPosition => RigidBodyBuilder::kinematic_position_based(),
            BodyType::KinematicVelocity => RigidBodyBuilder::kinematic_velocity_based(),
        }
        .position(iso)
        .linear_damping(desc.linear_damping)
        .angular_damping(desc.angular_damping)
        .gravity_scale(desc.gravity_scale)
        .ccd_enabled(desc.ccd_enabled)
        .can_sleep(desc.can_sleep);

        if desc.lock_rotations {
            rb_builder = rb_builder.lock_rotations();
        }
        if desc.lock_translations {
            rb_builder = rb_builder.lock_translations();
        }

        let rb_handle = self.rigid_body_set.insert(rb_builder.build());

        let mut collider_builder = ColliderBuilder::new(shape)
            .restitution(desc.restitution)
            .friction(desc.friction)
            .sensor(desc.is_sensor)
            .collision_groups(to_interaction_groups(desc.collision_groups));

        if let Some(mass) = desc.mass {
            collider_builder = collider_builder.mass(mass);
        } else {
            collider_builder = collider_builder.density(desc.density);
        }

        if desc.enable_collision_events || desc.is_sensor {
            collider_builder = collider_builder.active_events(ActiveEvents::COLLISION_EVENTS);
        }

        let collider_handle = self.collider_set.insert_with_parent(
            collider_builder.build(),
            rb_handle,
            &mut self.rigid_body_set,
        );

        let entry = BodyEntry {
            rb_handle,
            collider_handle,
            shape: desc.shape,
            scale: desc.transform.scale,
            user_data: desc.user_data,
        };

        let body_handle = match self.bodies.insert(entry) {
            Ok(handle) => handle,
            Err(err) => {
                self.rigid_body_set.remove(
                    rb_handle,
                    &mut self.island_manager,
                    &mut self.collider_set,
                    &mut self.impulse_joint_set,
                    &mut self.multibody_joint_set,
                    true,
                );
                return Err(PhysicsError::Pool(err));
            }
        };

        // Store the packed generational handle in Rapier user_data for O(1) reverse lookup.
        let raw_handle = u128::from(body_handle.to_raw_u64());
        if let Some(rb) = self.rigid_body_set.get_mut(rb_handle) {
            rb.user_data = raw_handle;
        }
        if let Some(collider) = self.collider_set.get_mut(collider_handle) {
            collider.user_data = raw_handle;
        }

        self.query_dirty = true;
        Ok(body_handle)
    }

    /// Removes a body, its attached collider, and any connected joints.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown.
    pub fn remove_body(&mut self, handle: BodyHandle) -> Result<(), PhysicsError> {
        let entry = self
            .bodies
            .remove(handle)
            .ok_or(PhysicsError::InvalidBodyHandle)?;

        self.rigid_body_set.remove(
            entry.rb_handle,
            &mut self.island_manager,
            &mut self.collider_set,
            &mut self.impulse_joint_set,
            &mut self.multibody_joint_set,
            true,
        );

        // Reap any joint handles that Rapier removed alongside this rigid body.
        let impulse_joints = &self.impulse_joint_set;
        self.joints
            .retain(|_, joint| impulse_joints.contains(joint.joint_handle));

        self.query_dirty = true;
        Ok(())
    }

    /// Advances the simulation using a fixed-timestep accumulator.
    ///
    /// Returns the number of fixed steps executed. Non-finite or non-positive `dt_seconds`
    /// values are ignored.
    pub fn step(&mut self, dt_seconds: f32) -> u32 {
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return 0;
        }

        self.accumulator += dt_seconds;
        let mut steps_executed = 0u32;

        for _ in 0..self.max_substeps {
            if self.accumulator < self.fixed_timestep {
                break;
            }
            self.step_fixed();
            self.accumulator -= self.fixed_timestep;
            steps_executed += 1;
        }

        // Cap leftover backlog after a substep-limited hitch so the next frame does not burst.
        if steps_executed == self.max_substeps && self.accumulator > self.fixed_timestep {
            self.accumulator = self.fixed_timestep;
        }

        steps_executed
    }

    /// Runs exactly one fixed physics step and collects collision events.
    pub fn step_fixed(&mut self) {
        let gravity = Vector3::new(self.gravity.x, self.gravity.y, self.gravity.z);
        self.pipeline.step(
            &gravity,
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
            &self.event_collector,
        );
        self.collect_collision_events();
        self.query_dirty = true;
    }

    /// Drains all collision and sensor events accumulated since the last drain.
    pub fn drain_collision_events(&mut self) -> Drain<'_, CollisionEvent> {
        self.collision_events.drain(..)
    }

    /// Returns the primitive collider shape stored for a body (before applying `transform.scale`).
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown.
    pub fn shape(&self, handle: BodyHandle) -> Result<ColliderShape, PhysicsError> {
        let entry = self
            .bodies
            .get(handle)
            .ok_or(PhysicsError::InvalidBodyHandle)?;
        Ok(entry.shape)
    }

    /// Returns the current world transform (preserving the body's scale).
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown.
    pub fn transform(&self, handle: BodyHandle) -> Result<Transform, PhysicsError> {
        let entry = self
            .bodies
            .get(handle)
            .ok_or(PhysicsError::InvalidBodyHandle)?;
        let rb = self
            .rigid_body_set
            .get(entry.rb_handle)
            .ok_or(PhysicsError::InvalidBodyHandle)?;
        Ok(isometry_to_transform(rb.position(), entry.scale))
    }

    /// Teleports a body to a new transform and marks the query pipeline dirty immediately.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown, or
    /// [`PhysicsError::InvalidScale`] if any scale component is non-finite or `<= 0.0`.
    pub fn set_transform(
        &mut self,
        handle: BodyHandle,
        transform: Transform,
    ) -> Result<(), PhysicsError> {
        validate_scale(transform.scale)?;
        let entry = self
            .bodies
            .get_mut(handle)
            .ok_or(PhysicsError::InvalidBodyHandle)?;
        let rb_handle = entry.rb_handle;
        let collider_handle = entry.collider_handle;
        entry.scale = transform.scale;

        let iso = transform_to_isometry(transform);
        let rb = self
            .rigid_body_set
            .get_mut(rb_handle)
            .ok_or(PhysicsError::InvalidBodyHandle)?;
        rb.set_position(iso, true);

        // Sync collider world pose immediately so raycasts before the next step see it.
        if let Some(collider) = self.collider_set.get_mut(collider_handle) {
            collider.set_position(iso);
        }

        self.query_dirty = true;
        Ok(())
    }

    /// Sets the target transform for a kinematic position-based body on the next step.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown, or
    /// [`PhysicsError::InvalidScale`] if scale is invalid.
    pub fn set_next_kinematic_transform(
        &mut self,
        handle: BodyHandle,
        transform: Transform,
    ) -> Result<(), PhysicsError> {
        validate_scale(transform.scale)?;
        let entry = self
            .bodies
            .get_mut(handle)
            .ok_or(PhysicsError::InvalidBodyHandle)?;
        entry.scale = transform.scale;
        let rb = self
            .rigid_body_set
            .get_mut(entry.rb_handle)
            .ok_or(PhysicsError::InvalidBodyHandle)?;
        rb.set_next_kinematic_position(transform_to_isometry(transform));
        self.query_dirty = true;
        Ok(())
    }

    /// Returns the caller-defined `u64` user data stored for a body.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown.
    pub fn user_data(&self, handle: BodyHandle) -> Result<u64, PhysicsError> {
        let entry = self
            .bodies
            .get(handle)
            .ok_or(PhysicsError::InvalidBodyHandle)?;
        Ok(entry.user_data)
    }

    /// Updates the caller-defined `u64` user data stored for a body.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown.
    pub fn set_user_data(
        &mut self,
        handle: BodyHandle,
        user_data: u64,
    ) -> Result<(), PhysicsError> {
        let entry = self
            .bodies
            .get_mut(handle)
            .ok_or(PhysicsError::InvalidBodyHandle)?;
        entry.user_data = user_data;
        Ok(())
    }

    /// Returns the linear velocity of a body.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown.
    pub fn linear_velocity(&self, handle: BodyHandle) -> Result<Vec3, PhysicsError> {
        let rb = self.rigid_body(handle)?;
        let vel = rb.linvel();
        Ok(Vec3::new(vel.x, vel.y, vel.z))
    }

    /// Sets the linear velocity of a body.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown, or
    /// [`PhysicsError::InvalidParameter`] if `velocity` is non-finite.
    pub fn set_linear_velocity(
        &mut self,
        handle: BodyHandle,
        velocity: Vec3,
        wake_up: bool,
    ) -> Result<(), PhysicsError> {
        validate_finite_vec3(velocity, "velocity")?;
        let rb = self.rigid_body_mut(handle)?;
        rb.set_linvel(Vector3::new(velocity.x, velocity.y, velocity.z), wake_up);
        Ok(())
    }

    /// Returns the angular velocity of a body in radians per second.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown.
    pub fn angular_velocity(&self, handle: BodyHandle) -> Result<Vec3, PhysicsError> {
        let rb = self.rigid_body(handle)?;
        let vel = rb.angvel();
        Ok(Vec3::new(vel.x, vel.y, vel.z))
    }

    /// Sets the angular velocity of a body in radians per second.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown, or
    /// [`PhysicsError::InvalidParameter`] if `velocity` is non-finite.
    pub fn set_angular_velocity(
        &mut self,
        handle: BodyHandle,
        velocity: Vec3,
        wake_up: bool,
    ) -> Result<(), PhysicsError> {
        validate_finite_vec3(velocity, "velocity")?;
        let rb = self.rigid_body_mut(handle)?;
        rb.set_angvel(Vector3::new(velocity.x, velocity.y, velocity.z), wake_up);
        Ok(())
    }

    /// Adds a continuous force to a body for the next simulation step.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown, or
    /// [`PhysicsError::InvalidParameter`] if `force` is non-finite.
    pub fn apply_force(
        &mut self,
        handle: BodyHandle,
        force: Vec3,
        wake_up: bool,
    ) -> Result<(), PhysicsError> {
        validate_finite_vec3(force, "force")?;
        let rb = self.rigid_body_mut(handle)?;
        rb.add_force(Vector3::new(force.x, force.y, force.z), wake_up);
        Ok(())
    }

    /// Applies an instantaneous linear impulse to a body.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown, or
    /// [`PhysicsError::InvalidParameter`] if `impulse` is non-finite.
    pub fn apply_impulse(
        &mut self,
        handle: BodyHandle,
        impulse: Vec3,
        wake_up: bool,
    ) -> Result<(), PhysicsError> {
        validate_finite_vec3(impulse, "impulse")?;
        let rb = self.rigid_body_mut(handle)?;
        rb.apply_impulse(Vector3::new(impulse.x, impulse.y, impulse.z), wake_up);
        Ok(())
    }

    /// Adds a continuous torque to a body for the next simulation step.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown, or
    /// [`PhysicsError::InvalidParameter`] if `torque` is non-finite.
    pub fn apply_torque(
        &mut self,
        handle: BodyHandle,
        torque: Vec3,
        wake_up: bool,
    ) -> Result<(), PhysicsError> {
        validate_finite_vec3(torque, "torque")?;
        let rb = self.rigid_body_mut(handle)?;
        rb.add_torque(Vector3::new(torque.x, torque.y, torque.z), wake_up);
        Ok(())
    }

    /// Applies an instantaneous angular impulse to a body.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown, or
    /// [`PhysicsError::InvalidParameter`] if `torque_impulse` is non-finite.
    pub fn apply_torque_impulse(
        &mut self,
        handle: BodyHandle,
        torque_impulse: Vec3,
        wake_up: bool,
    ) -> Result<(), PhysicsError> {
        validate_finite_vec3(torque_impulse, "torque_impulse")?;
        let rb = self.rigid_body_mut(handle)?;
        rb.apply_torque_impulse(
            Vector3::new(torque_impulse.x, torque_impulse.y, torque_impulse.z),
            wake_up,
        );
        Ok(())
    }

    /// Returns the per-body gravity multiplier.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown.
    pub fn gravity_scale(&self, handle: BodyHandle) -> Result<f32, PhysicsError> {
        Ok(self.rigid_body(handle)?.gravity_scale())
    }

    /// Sets the per-body gravity multiplier.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown, or
    /// [`PhysicsError::InvalidParameter`] if `scale` is non-finite.
    pub fn set_gravity_scale(
        &mut self,
        handle: BodyHandle,
        scale: f32,
        wake_up: bool,
    ) -> Result<(), PhysicsError> {
        validate_finite_f32(scale, "gravity_scale")?;
        self.rigid_body_mut(handle)?
            .set_gravity_scale(scale, wake_up);
        Ok(())
    }

    /// Returns whether continuous collision detection is enabled on a body.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown.
    pub fn is_ccd_enabled(&self, handle: BodyHandle) -> Result<bool, PhysicsError> {
        Ok(self.rigid_body(handle)?.is_ccd_enabled())
    }

    /// Toggles continuous collision detection on a body.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if `handle` is stale or unknown.
    pub fn set_ccd_enabled(
        &mut self,
        handle: BodyHandle,
        enabled: bool,
    ) -> Result<(), PhysicsError> {
        self.rigid_body_mut(handle)?.enable_ccd(enabled);
        Ok(())
    }

    /// Casts a ray and returns the closest matching hit within `max_distance`.
    pub fn raycast(
        &mut self,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
        filter: QueryFilter,
    ) -> Option<RaycastHit> {
        if !origin.is_finite() || !max_distance.is_finite() || max_distance <= 0.0 {
            return None;
        }
        let dir_norm = direction.try_normalize()?;
        self.sync_query_pipeline();

        let ray = Ray::new(
            Point3::new(origin.x, origin.y, origin.z),
            Vector3::new(dir_norm.x, dir_norm.y, dir_norm.z),
        );
        let rapier_filter = self.build_query_filter(filter);

        let (collider_handle, hit) = self.query_pipeline.cast_ray_and_get_normal(
            &self.rigid_body_set,
            &self.collider_set,
            &ray,
            max_distance,
            true,
            rapier_filter,
        )?;

        let body = self.body_handle_from_collider(collider_handle)?;
        let user_data = self.bodies.get(body).map_or(0, |entry| entry.user_data);
        let hit_point = origin + dir_norm * hit.time_of_impact;
        let normal = Vec3::new(hit.normal.x, hit.normal.y, hit.normal.z);

        Some(RaycastHit {
            body,
            point: hit_point,
            normal,
            distance: hit.time_of_impact,
            user_data,
        })
    }

    /// Sweeps a primitive shape along `direction` and returns the closest matching hit.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidDimensions`] if `shape` has non-positive or non-finite
    /// dimensions.
    pub fn shapecast(
        &mut self,
        shape: ColliderShape,
        origin: Transform,
        direction: Vec3,
        max_distance: f32,
        filter: QueryFilter,
    ) -> Result<Option<ShapecastHit>, PhysicsError> {
        validate_scale(origin.scale)?;
        let rapier_shape = build_scaled_shape(shape, origin.scale)?;
        if !max_distance.is_finite() || max_distance <= 0.0 {
            return Ok(None);
        }
        let Some(dir_norm) = direction.try_normalize() else {
            return Ok(None);
        };

        self.sync_query_pipeline();

        let shape_pos = transform_to_isometry(origin);
        let shape_vel = Vector3::new(dir_norm.x, dir_norm.y, dir_norm.z);
        let options = ShapeCastOptions {
            max_time_of_impact: max_distance,
            stop_at_penetration: true,
            ..ShapeCastOptions::default()
        };
        let rapier_filter = self.build_query_filter(filter);

        let result = self.query_pipeline.cast_shape(
            &self.rigid_body_set,
            &self.collider_set,
            &shape_pos,
            &shape_vel,
            rapier_shape.as_ref(),
            options,
            rapier_filter,
        );

        let Some((collider_handle, hit)) = result else {
            return Ok(None);
        };

        let Some(body) = self.body_handle_from_collider(collider_handle) else {
            return Ok(None);
        };
        let user_data = self.bodies.get(body).map_or(0, |entry| entry.user_data);

        Ok(Some(ShapecastHit {
            body,
            point: Vec3::new(hit.witness1.x, hit.witness1.y, hit.witness1.z),
            normal: Vec3::new(hit.normal1.x, hit.normal1.y, hit.normal1.z),
            distance: hit.time_of_impact,
            user_data,
        }))
    }

    /// Connects two bodies with a fixed joint.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if either body handle is invalid, or
    /// [`PhysicsError::Pool`] if the joint pool is full.
    pub fn add_fixed_joint(
        &mut self,
        body_a: BodyHandle,
        body_b: BodyHandle,
        desc: FixedJointDesc,
    ) -> Result<JointHandle, PhysicsError> {
        validate_finite_vec3(desc.local_anchor_a, "local_anchor_a")?;
        validate_finite_vec3(desc.local_anchor_b, "local_anchor_b")?;
        let joint = FixedJointBuilder::new()
            .local_anchor1(Point3::new(
                desc.local_anchor_a.x,
                desc.local_anchor_a.y,
                desc.local_anchor_a.z,
            ))
            .local_anchor2(Point3::new(
                desc.local_anchor_b.x,
                desc.local_anchor_b.y,
                desc.local_anchor_b.z,
            ))
            .contacts_enabled(desc.contacts_enabled)
            .build();
        self.insert_joint(body_a, body_b, joint.into())
    }

    /// Connects two bodies with a revolute (hinge) joint.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidAxis`] if `desc.axis` is zero or non-finite, or
    /// [`PhysicsError::InvalidBodyHandle`] if either body handle is invalid.
    pub fn add_revolute_joint(
        &mut self,
        body_a: BodyHandle,
        body_b: BodyHandle,
        desc: RevoluteJointDesc,
    ) -> Result<JointHandle, PhysicsError> {
        let axis_norm = desc.axis.try_normalize().ok_or(PhysicsError::InvalidAxis)?;
        validate_finite_vec3(desc.local_anchor_a, "local_anchor_a")?;
        validate_finite_vec3(desc.local_anchor_b, "local_anchor_b")?;
        if let Some(limits) = desc.limits {
            validate_joint_limits(limits)?;
        }
        if let Some(motor) = desc.motor {
            validate_joint_motor(motor)?;
        }
        let rapier_axis = Unit::new_normalize(Vector3::new(axis_norm.x, axis_norm.y, axis_norm.z));

        let mut builder = RevoluteJointBuilder::new(rapier_axis)
            .local_anchor1(Point3::new(
                desc.local_anchor_a.x,
                desc.local_anchor_a.y,
                desc.local_anchor_a.z,
            ))
            .local_anchor2(Point3::new(
                desc.local_anchor_b.x,
                desc.local_anchor_b.y,
                desc.local_anchor_b.z,
            ))
            .contacts_enabled(desc.contacts_enabled);

        if let Some(limits) = desc.limits {
            builder = builder.limits([limits.min, limits.max]);
        }
        if let Some(motor) = desc.motor {
            builder = builder
                .motor(
                    motor.target_position,
                    motor.target_velocity,
                    motor.stiffness,
                    motor.damping,
                )
                .motor_model(to_rapier_motor_model(motor.model));
            if let Some(max_force) = motor.max_force {
                builder = builder.motor_max_force(max_force);
            }
        }

        self.insert_joint(body_a, body_b, builder.build().into())
    }

    /// Connects two bodies with a spherical (ball-and-socket) joint.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if either body handle is invalid.
    pub fn add_spherical_joint(
        &mut self,
        body_a: BodyHandle,
        body_b: BodyHandle,
        desc: SphericalJointDesc,
    ) -> Result<JointHandle, PhysicsError> {
        validate_finite_vec3(desc.local_anchor_a, "local_anchor_a")?;
        validate_finite_vec3(desc.local_anchor_b, "local_anchor_b")?;
        let joint = SphericalJointBuilder::new()
            .local_anchor1(Point3::new(
                desc.local_anchor_a.x,
                desc.local_anchor_a.y,
                desc.local_anchor_a.z,
            ))
            .local_anchor2(Point3::new(
                desc.local_anchor_b.x,
                desc.local_anchor_b.y,
                desc.local_anchor_b.z,
            ))
            .contacts_enabled(desc.contacts_enabled)
            .build();
        self.insert_joint(body_a, body_b, joint.into())
    }

    /// Connects two bodies with a configurable 6-DOF generic joint.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidBodyHandle`] if either body handle is invalid, or
    /// [`PhysicsError::InvalidParameter`] if any anchor, limit, or motor parameter is non-finite.
    pub fn add_generic_joint(
        &mut self,
        body_a: BodyHandle,
        body_b: BodyHandle,
        desc: GenericJointDesc,
    ) -> Result<JointHandle, PhysicsError> {
        validate_finite_vec3(desc.local_anchor_a, "local_anchor_a")?;
        validate_finite_vec3(desc.local_anchor_b, "local_anchor_b")?;
        for limits in desc.limits.into_iter().flatten() {
            validate_joint_limits(limits)?;
        }
        for motor in desc.motors.into_iter().flatten() {
            validate_joint_motor(motor)?;
        }

        let local_frame1 = local_frame_to_isometry(desc.local_anchor_a, desc.local_basis_a);
        let local_frame2 = local_frame_to_isometry(desc.local_anchor_b, desc.local_basis_b);
        let mut joint = GenericJointBuilder::new(to_rapier_axes_mask(desc.locked_axes))
            .local_frame1(local_frame1)
            .local_frame2(local_frame2)
            .contacts_enabled(desc.contacts_enabled)
            .build();

        const ALL_AXES: [JointAxis; 6] = [
            JointAxis::LinX,
            JointAxis::LinY,
            JointAxis::LinZ,
            JointAxis::AngX,
            JointAxis::AngY,
            JointAxis::AngZ,
        ];

        for (index, axis) in ALL_AXES.into_iter().enumerate() {
            let rapier_axis = to_rapier_axis(axis);
            if let Some(limits) = desc.limits[index] {
                joint.set_limits(rapier_axis, [limits.min, limits.max]);
            }
            if let Some(motor) = desc.motors[index] {
                apply_motor(&mut joint, rapier_axis, motor);
            }
        }

        self.insert_joint(body_a, body_b, joint)
    }

    /// Removes a joint from the world.
    ///
    /// # Errors
    /// Returns [`PhysicsError::InvalidJointHandle`] if `handle` is stale or unknown.
    pub fn remove_joint(&mut self, handle: JointHandle) -> Result<(), PhysicsError> {
        let entry = self
            .joints
            .remove(handle)
            .ok_or(PhysicsError::InvalidJointHandle)?;
        self.impulse_joint_set.remove(entry.joint_handle, true);
        Ok(())
    }

    fn insert_joint(
        &mut self,
        body_a: BodyHandle,
        body_b: BodyHandle,
        joint: GenericJoint,
    ) -> Result<JointHandle, PhysicsError> {
        let rb_a = self
            .bodies
            .get(body_a)
            .ok_or(PhysicsError::InvalidBodyHandle)?
            .rb_handle;
        let rb_b = self
            .bodies
            .get(body_b)
            .ok_or(PhysicsError::InvalidBodyHandle)?
            .rb_handle;

        let joint_handle = self.impulse_joint_set.insert(rb_a, rb_b, joint, true);
        match self.joints.insert(JointEntry { joint_handle }) {
            Ok(handle) => Ok(handle),
            Err(err) => {
                self.impulse_joint_set.remove(joint_handle, true);
                Err(PhysicsError::Pool(err))
            }
        }
    }

    fn sync_query_pipeline(&mut self) {
        if self.query_dirty {
            self.query_pipeline.update(&self.collider_set);
            self.query_dirty = false;
        }
    }

    fn build_query_filter(&self, filter: QueryFilter) -> RapierQueryFilter<'static> {
        let mut flags = QueryFilterFlags::empty();
        if filter.exclude_sensors {
            flags |= QueryFilterFlags::EXCLUDE_SENSORS;
        }
        if filter.exclude_solids {
            flags |= QueryFilterFlags::EXCLUDE_SOLIDS;
        }
        if filter.exclude_fixed {
            flags |= QueryFilterFlags::EXCLUDE_FIXED;
        }
        if filter.exclude_kinematic {
            flags |= QueryFilterFlags::EXCLUDE_KINEMATIC;
        }
        if filter.exclude_dynamic {
            flags |= QueryFilterFlags::EXCLUDE_DYNAMIC;
        }

        let mut rapier_filter = RapierQueryFilter::from(flags);
        if let Some(groups) = filter.groups {
            rapier_filter = rapier_filter.groups(to_interaction_groups(groups));
        }
        if let Some(body) = filter.exclude_body
            && let Some(entry) = self.bodies.get(body)
        {
            rapier_filter = rapier_filter.exclude_rigid_body(entry.rb_handle);
        }
        rapier_filter
    }

    fn collect_collision_events(&mut self) {
        for _ in 0..COLLISION_EVENTS_MAX {
            let Ok(event) = self.collision_rx.try_recv() else {
                break;
            };
            let (c1, c2, kind, is_sensor) = match event {
                RapierCollisionEvent::Started(c1, c2, flags) => (
                    c1,
                    c2,
                    CollisionEventKind::Started,
                    flags.contains(CollisionEventFlags::SENSOR),
                ),
                RapierCollisionEvent::Stopped(c1, c2, flags) => (
                    c1,
                    c2,
                    CollisionEventKind::Stopped,
                    flags.contains(CollisionEventFlags::SENSOR),
                ),
            };
            let Some(body_a) = self.body_handle_from_collider(c1) else {
                continue;
            };
            let Some(body_b) = self.body_handle_from_collider(c2) else {
                continue;
            };
            if self.collision_events.len() < COLLISION_EVENTS_MAX {
                self.collision_events.push(CollisionEvent {
                    body_a,
                    body_b,
                    kind,
                    is_sensor,
                });
            }
        }
    }

    fn body_handle_from_collider(
        &self,
        collider_handle: rapier3d::geometry::ColliderHandle,
    ) -> Option<BodyHandle> {
        let collider = self.collider_set.get(collider_handle)?;
        let raw = u64::try_from(collider.user_data).ok()?;
        let handle = Handle::<BodyEntry>::from_raw_u64(raw)?;
        if self.bodies.contains(handle) {
            Some(handle)
        } else {
            None
        }
    }

    fn rigid_body(
        &self,
        handle: BodyHandle,
    ) -> Result<&rapier3d::dynamics::RigidBody, PhysicsError> {
        let entry = self
            .bodies
            .get(handle)
            .ok_or(PhysicsError::InvalidBodyHandle)?;
        self.rigid_body_set
            .get(entry.rb_handle)
            .ok_or(PhysicsError::InvalidBodyHandle)
    }

    fn rigid_body_mut(
        &mut self,
        handle: BodyHandle,
    ) -> Result<&mut rapier3d::dynamics::RigidBody, PhysicsError> {
        let entry = self
            .bodies
            .get(handle)
            .ok_or(PhysicsError::InvalidBodyHandle)?;
        self.rigid_body_set
            .get_mut(entry.rb_handle)
            .ok_or(PhysicsError::InvalidBodyHandle)
    }
}

fn validate_scale(scale: Vec3) -> Result<(), PhysicsError> {
    if !scale.is_finite() || scale.x <= 0.0 || scale.y <= 0.0 || scale.z <= 0.0 {
        return Err(PhysicsError::InvalidScale);
    }
    Ok(())
}

fn validate_finite_f32(value: f32, name: &'static str) -> Result<(), PhysicsError> {
    if !value.is_finite() {
        return Err(PhysicsError::InvalidParameter {
            name,
            reason: "must be finite",
        });
    }
    Ok(())
}

fn validate_finite_vec3(value: Vec3, name: &'static str) -> Result<(), PhysicsError> {
    if !value.is_finite() {
        return Err(PhysicsError::InvalidParameter {
            name,
            reason: "must be finite",
        });
    }
    Ok(())
}

fn validate_body_params(desc: &BodyDesc) -> Result<(), PhysicsError> {
    if let Some(mass) = desc.mass
        && (!mass.is_finite() || mass < 0.0)
    {
        return Err(PhysicsError::InvalidMass(mass));
    }
    validate_finite_f32(desc.linear_damping, "linear_damping")?;
    validate_finite_f32(desc.angular_damping, "angular_damping")?;
    validate_finite_f32(desc.friction, "friction")?;
    validate_finite_f32(desc.restitution, "restitution")?;
    validate_finite_f32(desc.density, "density")?;
    if desc.density < 0.0 {
        return Err(PhysicsError::InvalidParameter {
            name: "density",
            reason: "must be non-negative",
        });
    }
    validate_finite_f32(desc.gravity_scale, "gravity_scale")?;
    Ok(())
}

fn validate_joint_limits(limits: JointLimits) -> Result<(), PhysicsError> {
    validate_finite_f32(limits.min, "limits.min")?;
    validate_finite_f32(limits.max, "limits.max")?;
    Ok(())
}

fn validate_joint_motor(motor: JointMotor) -> Result<(), PhysicsError> {
    validate_finite_f32(motor.target_position, "motor.target_position")?;
    validate_finite_f32(motor.target_velocity, "motor.target_velocity")?;
    validate_finite_f32(motor.stiffness, "motor.stiffness")?;
    validate_finite_f32(motor.damping, "motor.damping")?;
    if let Some(max_force) = motor.max_force {
        validate_finite_f32(max_force, "motor.max_force")?;
    }
    Ok(())
}

fn build_scaled_shape(shape: ColliderShape, scale: Vec3) -> Result<SharedShape, PhysicsError> {
    match shape {
        ColliderShape::Cuboid { half_extents } => {
            let scaled = half_extents * scale;
            if !scaled.is_finite() || scaled.x <= 0.0 || scaled.y <= 0.0 || scaled.z <= 0.0 {
                return Err(PhysicsError::InvalidDimensions {
                    reason: "cuboid half_extents must be finite and positive",
                });
            }
            Ok(SharedShape::cuboid(scaled.x, scaled.y, scaled.z))
        }
        ColliderShape::Sphere { radius } => {
            let scaled_radius = radius * scale.max_element();
            if !scaled_radius.is_finite() || scaled_radius <= 0.0 {
                return Err(PhysicsError::InvalidDimensions {
                    reason: "sphere radius must be finite and positive",
                });
            }
            Ok(SharedShape::ball(scaled_radius))
        }
        ColliderShape::CapsuleY {
            half_height,
            radius,
        } => {
            let scaled_hh = half_height * scale.y;
            let scaled_radius = radius * scale.x.max(scale.z);
            if !scaled_hh.is_finite()
                || !scaled_radius.is_finite()
                || scaled_hh < 0.0
                || scaled_radius <= 0.0
            {
                return Err(PhysicsError::InvalidDimensions {
                    reason: "capsule half_height must be >= 0 and radius must be > 0",
                });
            }
            Ok(SharedShape::capsule_y(scaled_hh, scaled_radius))
        }
        ColliderShape::Cylinder {
            half_height,
            radius,
        } => {
            let scaled_hh = half_height * scale.y;
            let scaled_radius = radius * scale.x.max(scale.z);
            if !scaled_hh.is_finite()
                || !scaled_radius.is_finite()
                || scaled_hh <= 0.0
                || scaled_radius <= 0.0
            {
                return Err(PhysicsError::InvalidDimensions {
                    reason: "cylinder dimensions must be finite and positive",
                });
            }
            Ok(SharedShape::cylinder(scaled_hh, scaled_radius))
        }
        ColliderShape::Cone {
            half_height,
            radius,
        } => {
            let scaled_hh = half_height * scale.y;
            let scaled_radius = radius * scale.x.max(scale.z);
            if !scaled_hh.is_finite()
                || !scaled_radius.is_finite()
                || scaled_hh <= 0.0
                || scaled_radius <= 0.0
            {
                return Err(PhysicsError::InvalidDimensions {
                    reason: "cone dimensions must be finite and positive",
                });
            }
            Ok(SharedShape::cone(scaled_hh, scaled_radius))
        }
        ColliderShape::HalfSpaceY => Ok(SharedShape::halfspace(Vector3::y_axis())),
    }
}

fn sanitize_quat(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if q.is_finite() && len_sq.is_finite() && len_sq > 1e-10 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

fn local_frame_to_isometry(anchor: Vec3, basis: Quat) -> Isometry3<f32> {
    let q = sanitize_quat(basis);
    let translation = Translation3::new(anchor.x, anchor.y, anchor.z);
    let rotation = UnitQuaternion::from_quaternion(Quaternion::new(q.w, q.x, q.y, q.z));
    Isometry3::from_parts(translation, rotation)
}

fn transform_to_isometry(transform: Transform) -> Isometry3<f32> {
    let pos = if transform.position.is_finite() {
        transform.position
    } else {
        Vec3::ZERO
    };
    local_frame_to_isometry(pos, transform.rotation)
}

fn isometry_to_transform(iso: &Isometry3<f32>, scale: Vec3) -> Transform {
    let t = iso.translation.vector;
    let q = iso.rotation.quaternion();
    Transform {
        position: Vec3::new(t.x, t.y, t.z),
        rotation: Quat::from_xyzw(q.i, q.j, q.k, q.w),
        scale,
    }
}

fn to_interaction_groups(groups: CollisionGroups) -> InteractionGroups {
    InteractionGroups::new(
        Group::from_bits_truncate(groups.memberships),
        Group::from_bits_truncate(groups.filters),
    )
}

fn to_rapier_axes_mask(mask: JointAxisMask) -> JointAxesMask {
    let mut out = JointAxesMask::empty();
    if mask.contains(JointAxisMask::LIN_X) {
        out |= JointAxesMask::LIN_X;
    }
    if mask.contains(JointAxisMask::LIN_Y) {
        out |= JointAxesMask::LIN_Y;
    }
    if mask.contains(JointAxisMask::LIN_Z) {
        out |= JointAxesMask::LIN_Z;
    }
    if mask.contains(JointAxisMask::ANG_X) {
        out |= JointAxesMask::ANG_X;
    }
    if mask.contains(JointAxisMask::ANG_Y) {
        out |= JointAxesMask::ANG_Y;
    }
    if mask.contains(JointAxisMask::ANG_Z) {
        out |= JointAxesMask::ANG_Z;
    }
    out
}

fn to_rapier_axis(axis: JointAxis) -> RapierJointAxis {
    match axis {
        JointAxis::LinX => RapierJointAxis::LinX,
        JointAxis::LinY => RapierJointAxis::LinY,
        JointAxis::LinZ => RapierJointAxis::LinZ,
        JointAxis::AngX => RapierJointAxis::AngX,
        JointAxis::AngY => RapierJointAxis::AngY,
        JointAxis::AngZ => RapierJointAxis::AngZ,
    }
}

fn to_rapier_motor_model(model: JointMotorModel) -> RapierMotorModel {
    match model {
        JointMotorModel::AccelerationBased => RapierMotorModel::AccelerationBased,
        JointMotorModel::ForceBased => RapierMotorModel::ForceBased,
    }
}

fn apply_motor(joint: &mut GenericJoint, axis: RapierJointAxis, motor: JointMotor) {
    joint.set_motor_model(axis, to_rapier_motor_model(motor.model));
    joint.set_motor(
        axis,
        motor.target_position,
        motor.target_velocity,
        motor.stiffness,
        motor.damping,
    );
    if let Some(max_force) = motor.max_force {
        joint.set_motor_max_force(axis, max_force);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gravity_pulls_dynamic_body_onto_fixed_floor_and_emits_collision_event() {
        let mut world = PhysicsWorld::new();

        let floor = world
            .add_body(BodyDesc {
                body_type: BodyType::Fixed,
                shape: ColliderShape::Cuboid {
                    half_extents: Vec3::new(10.0, 0.5, 10.0),
                },
                transform: Transform::from_position(Vec3::new(0.0, -0.5, 0.0)),
                enable_collision_events: true,
                ..BodyDesc::default()
            })
            .unwrap();

        let ball = world
            .add_body(BodyDesc {
                body_type: BodyType::Dynamic,
                shape: ColliderShape::Sphere { radius: 0.5 },
                transform: Transform::from_position(Vec3::new(0.0, 2.0, 0.0)),
                enable_collision_events: true,
                user_data: 42,
                ..BodyDesc::default()
            })
            .unwrap();

        let mut saw_started = false;
        for _ in 0..90 {
            world.step_fixed();
            for event in world.drain_collision_events() {
                let matches_pair = (event.body_a == floor && event.body_b == ball)
                    || (event.body_a == ball && event.body_b == floor);
                if matches_pair && event.kind == CollisionEventKind::Started && !event.is_sensor {
                    saw_started = true;
                }
            }
        }

        assert!(saw_started);
        let pos = world.transform(ball).unwrap().position;
        assert!(pos.y > 0.3 && pos.y < 0.7, "ball y was {}", pos.y);
    }

    #[test]
    fn sensor_triggers_overlap_event_without_blocking_motion() {
        let mut world = PhysicsWorld::new();

        let sensor = world
            .add_body(BodyDesc {
                body_type: BodyType::Fixed,
                shape: ColliderShape::Cuboid {
                    half_extents: Vec3::splat(1.0),
                },
                transform: Transform::from_position(Vec3::new(0.0, 0.0, 0.0)),
                is_sensor: true,
                ..BodyDesc::default()
            })
            .unwrap();

        let body = world
            .add_body(BodyDesc {
                body_type: BodyType::Dynamic,
                shape: ColliderShape::Sphere { radius: 0.25 },
                transform: Transform::from_position(Vec3::new(0.0, 2.0, 0.0)),
                ..BodyDesc::default()
            })
            .unwrap();

        let mut saw_sensor_start = false;
        for _ in 0..90 {
            world.step_fixed();
            for event in world.drain_collision_events() {
                if event.is_sensor
                    && event.kind == CollisionEventKind::Started
                    && (event.body_a == sensor || event.body_b == sensor)
                {
                    saw_sensor_start = true;
                }
            }
        }

        assert!(saw_sensor_start);
        assert!(world.transform(body).unwrap().position.y < -1.0);
    }

    #[test]
    fn immediate_raycast_after_set_transform_hits_new_position() {
        let mut world = PhysicsWorld::new();
        let body = world
            .add_body(BodyDesc {
                body_type: BodyType::Fixed,
                shape: ColliderShape::Cuboid {
                    half_extents: Vec3::splat(0.5),
                },
                transform: Transform::from_position(Vec3::new(0.0, 0.0, 0.0)),
                user_data: 99,
                ..BodyDesc::default()
            })
            .unwrap();

        let hit_before = world.raycast(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::NEG_Z,
            10.0,
            QueryFilter::new(),
        );
        assert_eq!(hit_before.map(|h| h.body), Some(body));

        let moved = Transform {
            position: Vec3::new(5.0, 0.0, 0.0),
            rotation: Quat::IDENTITY,
            scale: Vec3::new(2.0, 1.0, 1.0),
        };
        world.set_transform(body, moved).unwrap();

        // Old position must miss immediately without calling step().
        let old_pos_hit = world.raycast(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::NEG_Z,
            10.0,
            QueryFilter::new(),
        );
        assert!(old_pos_hit.is_none());

        // New position must hit immediately without calling step().
        let new_pos_hit = world
            .raycast(
                Vec3::new(5.0, 0.0, 5.0),
                Vec3::NEG_Z,
                10.0,
                QueryFilter::new(),
            )
            .unwrap();
        assert_eq!(new_pos_hit.body, body);
        assert_eq!(new_pos_hit.user_data, 99);
        assert_eq!(world.transform(body).unwrap().scale, moved.scale);
    }

    #[test]
    fn raycast_respects_collision_groups_and_scaled_colliders() {
        let mut world = PhysicsWorld::new();
        let group_a = CollisionGroups::new(1 << 0, 1 << 0);
        let group_b = CollisionGroups::new(1 << 1, 1 << 1);

        let body_a = world
            .add_body(BodyDesc {
                body_type: BodyType::Fixed,
                shape: ColliderShape::Cuboid {
                    half_extents: Vec3::splat(0.5),
                },
                transform: Transform {
                    position: Vec3::new(0.0, 0.0, 0.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::new(4.0, 1.0, 1.0),
                },
                collision_groups: group_a,
                ..BodyDesc::default()
            })
            .unwrap();

        let _body_b = world
            .add_body(BodyDesc {
                body_type: BodyType::Fixed,
                shape: ColliderShape::Cuboid {
                    half_extents: Vec3::splat(0.5),
                },
                transform: Transform::from_position(Vec3::new(0.0, 0.0, 2.0)),
                collision_groups: group_b,
                ..BodyDesc::default()
            })
            .unwrap();

        // Filter for group_a should bypass body_b and hit body_a at x=1.5 (only inside scaled X=4 box).
        let hit = world
            .raycast(
                Vec3::new(1.5, 0.0, 5.0),
                Vec3::NEG_Z,
                10.0,
                QueryFilter::new().with_groups(group_a),
            )
            .unwrap();
        assert_eq!(hit.body, body_a);
    }

    #[test]
    fn fixed_joint_holds_dynamic_body_attached_to_anchor() {
        let mut world = PhysicsWorld::new();

        let anchor = world
            .add_body(BodyDesc {
                body_type: BodyType::Fixed,
                shape: ColliderShape::Sphere { radius: 0.2 },
                transform: Transform::from_position(Vec3::new(0.0, 5.0, 0.0)),
                ..BodyDesc::default()
            })
            .unwrap();

        let weight = world
            .add_body(BodyDesc {
                body_type: BodyType::Dynamic,
                shape: ColliderShape::Sphere { radius: 0.2 },
                transform: Transform::from_position(Vec3::new(0.0, 4.0, 0.0)),
                ..BodyDesc::default()
            })
            .unwrap();

        let joint = world
            .add_fixed_joint(
                anchor,
                weight,
                FixedJointDesc {
                    local_anchor_a: Vec3::new(0.0, -1.0, 0.0),
                    local_anchor_b: Vec3::ZERO,
                    contacts_enabled: false,
                },
            )
            .unwrap();

        for _ in 0..60 {
            world.step_fixed();
        }

        let held_y = world.transform(weight).unwrap().position.y;
        assert!((held_y - 4.0).abs() < 0.1, "held_y was {}", held_y);

        // Removing the joint lets gravity pull the weight down.
        world.remove_joint(joint).unwrap();
        assert!(matches!(
            world.remove_joint(joint),
            Err(PhysicsError::InvalidJointHandle)
        ));

        for _ in 0..60 {
            world.step_fixed();
        }
        assert!(world.transform(weight).unwrap().position.y < 1.0);
    }

    #[test]
    fn stale_body_handles_are_rejected_and_joints_are_reaped() {
        let mut world = PhysicsWorld::new();
        let a = world.add_body(BodyDesc::default()).unwrap();
        let b = world
            .add_body(BodyDesc {
                transform: Transform::from_position(Vec3::new(2.0, 0.0, 0.0)),
                ..BodyDesc::default()
            })
            .unwrap();
        let joint = world
            .add_spherical_joint(a, b, SphericalJointDesc::default())
            .unwrap();
        assert_eq!(world.joint_count(), 1);

        world.remove_body(a).unwrap();
        assert_eq!(world.joint_count(), 0);
        assert!(matches!(
            world.transform(a),
            Err(PhysicsError::InvalidBodyHandle)
        ));
        assert!(matches!(
            world.remove_joint(joint),
            Err(PhysicsError::InvalidJointHandle)
        ));
    }

    #[test]
    fn explicit_mass_is_not_double_counted_with_density() {
        let mut world = PhysicsWorld::new();
        world.set_gravity(Vec3::ZERO);

        let Ok(body) = world.add_body(BodyDesc {
            body_type: BodyType::Dynamic,
            shape: ColliderShape::Cuboid {
                half_extents: Vec3::splat(1.0),
            },
            mass: Some(2.5),
            density: 1.0,
            ..BodyDesc::default()
        }) else {
            panic!("add_body should succeed for valid explicit mass");
        };

        let Ok(rb) = world.rigid_body(body) else {
            panic!("rigid_body should exist");
        };
        let actual_mass = rb.mass();
        assert!(
            (actual_mass - 2.5).abs() < 1e-4,
            "expected mass ~2.5, got {actual_mass}"
        );

        assert!(
            world
                .apply_impulse(body, Vec3::new(5.0, 0.0, 0.0), true)
                .is_ok()
        );
        world.step_fixed();
        let Ok(vel) = world.linear_velocity(body) else {
            panic!("linear_velocity should succeed");
        };
        assert!(
            (vel.x - 2.0).abs() < 1e-4,
            "expected vx ~2.0 after impulse 5.0 on mass 2.5, got {}",
            vel.x
        );
    }

    #[test]
    fn generic_joint_applies_local_basis_rotations() {
        let mut world = PhysicsWorld::new();
        let Ok(anchor) = world.add_body(BodyDesc {
            body_type: BodyType::Fixed,
            ..BodyDesc::default()
        }) else {
            panic!("anchor add_body failed");
        };
        let Ok(slider) = world.add_body(BodyDesc {
            body_type: BodyType::Dynamic,
            ..BodyDesc::default()
        }) else {
            panic!("slider add_body failed");
        };

        // Rotate local X onto world +Y so gravity slides the body vertically along free LinX.
        let basis = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let locked_all_except_lin_x = JointAxisMask::LIN_Y
            .union(JointAxisMask::LIN_Z)
            .union(JointAxisMask::LOCK_ROTATION);
        let Ok(_joint) = world.add_generic_joint(
            anchor,
            slider,
            GenericJointDesc {
                locked_axes: locked_all_except_lin_x,
                local_basis_a: basis,
                local_basis_b: basis,
                contacts_enabled: false,
                ..GenericJointDesc::default()
            },
        ) else {
            panic!("add_generic_joint failed");
        };

        for _ in 0..30 {
            world.step_fixed();
        }
        let Ok(tf) = world.transform(slider) else {
            panic!("transform failed");
        };
        assert!(
            tf.position.y < -0.5,
            "expected vertical slide, got {:?}",
            tf.position
        );
        assert!(tf.position.x.abs() < 1e-3);
        assert!(tf.position.z.abs() < 1e-3);

        // Non-finite and zero basis quaternions must fall back to identity without producing NaN.
        let Ok(other) = world.add_body(BodyDesc::default()) else {
            panic!("other add_body failed");
        };
        assert!(
            world
                .add_generic_joint(
                    anchor,
                    other,
                    GenericJointDesc {
                        locked_axes: JointAxisMask::LOCK_ALL,
                        local_basis_a: Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0),
                        local_basis_b: Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
                        contacts_enabled: false,
                        ..GenericJointDesc::default()
                    },
                )
                .is_ok()
        );
        world.step_fixed();
        let Ok(other_tf) = world.transform(other) else {
            panic!("other transform failed");
        };
        assert!(other_tf.position.is_finite());
        assert!(other_tf.rotation.is_finite());
    }

    #[test]
    fn nan_and_inf_inputs_are_rejected_or_sanitized() {
        let mut world = PhysicsWorld::new();
        let initial_gravity = world.gravity();
        world.set_gravity(Vec3::new(f32::NAN, -9.81, 0.0));
        world.set_gravity(Vec3::new(0.0, f32::INFINITY, 0.0));
        assert_eq!(world.gravity(), initial_gravity);

        let bad_bodies = [
            BodyDesc {
                linear_damping: f32::NAN,
                ..BodyDesc::default()
            },
            BodyDesc {
                angular_damping: f32::INFINITY,
                ..BodyDesc::default()
            },
            BodyDesc {
                friction: f32::NAN,
                ..BodyDesc::default()
            },
            BodyDesc {
                restitution: f32::NEG_INFINITY,
                ..BodyDesc::default()
            },
            BodyDesc {
                density: f32::NAN,
                ..BodyDesc::default()
            },
            BodyDesc {
                density: -1.0,
                ..BodyDesc::default()
            },
            BodyDesc {
                gravity_scale: f32::INFINITY,
                ..BodyDesc::default()
            },
            BodyDesc {
                mass: Some(f32::NAN),
                ..BodyDesc::default()
            },
        ];
        for desc in bad_bodies {
            assert!(world.add_body(desc).is_err());
        }

        let Ok(body_a) = world.add_body(BodyDesc {
            transform: Transform {
                position: Vec3::new(f32::NAN, f32::INFINITY, 1.0),
                rotation: Quat::from_xyzw(f32::INFINITY, 0.0, 0.0, 1.0),
                scale: Vec3::ONE,
            },
            ..BodyDesc::default()
        }) else {
            panic!("sanitized transform body should succeed");
        };
        let Ok(tf_a) = world.transform(body_a) else {
            panic!("transform should succeed");
        };
        assert_eq!(tf_a.position, Vec3::ZERO);
        assert!(tf_a.rotation.is_finite());

        let nan_vec = Vec3::new(f32::NAN, 0.0, 0.0);
        let inf_vec = Vec3::new(0.0, f32::INFINITY, 0.0);
        assert!(matches!(
            world.set_linear_velocity(body_a, nan_vec, true),
            Err(PhysicsError::InvalidParameter { .. })
        ));
        assert!(matches!(
            world.set_angular_velocity(body_a, inf_vec, true),
            Err(PhysicsError::InvalidParameter { .. })
        ));
        assert!(matches!(
            world.apply_force(body_a, nan_vec, true),
            Err(PhysicsError::InvalidParameter { .. })
        ));
        assert!(matches!(
            world.apply_impulse(body_a, inf_vec, true),
            Err(PhysicsError::InvalidParameter { .. })
        ));
        assert!(matches!(
            world.apply_torque(body_a, nan_vec, true),
            Err(PhysicsError::InvalidParameter { .. })
        ));
        assert!(matches!(
            world.apply_torque_impulse(body_a, inf_vec, true),
            Err(PhysicsError::InvalidParameter { .. })
        ));
        assert!(matches!(
            world.set_gravity_scale(body_a, f32::NAN, true),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let Ok(body_b) = world.add_body(BodyDesc::default()) else {
            panic!("body_b add_body failed");
        };
        let mut bad_limits = [None; 6];
        bad_limits[0] = Some(JointLimits {
            min: f32::NAN,
            max: 1.0,
        });
        let mut bad_motors = [None; 6];
        bad_motors[0] = Some(JointMotor {
            target_position: 0.0,
            target_velocity: 0.0,
            stiffness: f32::INFINITY,
            damping: 1.0,
            max_force: None,
            model: JointMotorModel::AccelerationBased,
        });

        let bad_joints = [
            GenericJointDesc {
                local_anchor_a: nan_vec,
                ..GenericJointDesc::default()
            },
            GenericJointDesc {
                local_anchor_b: inf_vec,
                ..GenericJointDesc::default()
            },
            GenericJointDesc {
                limits: bad_limits,
                ..GenericJointDesc::default()
            },
            GenericJointDesc {
                motors: bad_motors,
                ..GenericJointDesc::default()
            },
        ];
        for desc in bad_joints {
            assert!(matches!(
                world.add_generic_joint(body_a, body_b, desc),
                Err(PhysicsError::InvalidParameter { .. })
            ));
        }
    }

    #[test]
    fn step_clamps_accumulator_after_hitch_to_prevent_next_frame_burst() {
        let mut world = PhysicsWorld::new();
        assert!(world.set_fixed_timestep(1.0 / 60.0).is_ok());
        world.set_max_substeps(4);

        // Hitch of 7.5 steps runs max_substeps (4) and clamps leftover 3.5 steps to 1.0 step.
        assert_eq!(world.step(7.5 / 60.0), 4);
        // Next normal frame adds 1.0 step to the clamped 1.0 step (2 steps, not a 4-step burst).
        assert_eq!(world.step(1.0 / 60.0), 2);
        // Subsequent normal frames settle back to 1 step per frame.
        assert_eq!(world.step(1.0 / 60.0), 1);
    }
}
