use std::collections::HashMap;

use glam::{Quat, Vec3};
use rapier3d::prelude::*;

use crate::core::asset::AssetData;
use crate::core::handle::{Handle, Pool};
use crate::core::transform::Transform;

pub struct BodyTag;
pub type BodyId = Handle<BodyTag>;

pub const ALL_GROUPS: u16 = 0xFFFF;
pub const DEFAULT_GROUP: u16 = 0x0001;

const MIN_DIMENSION: f32 = 0.01;
const MIN_DYNAMIC_MASS: f32 = 0.01;
const MAX_STEP_DT_SECONDS: f32 = 1.0 / 20.0;
const FIXED_STEP_SECONDS: f32 = 1.0 / 60.0;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Axis {
    X,
    #[default]
    Y,
    Z,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MotionType {
    Static = 0,
    Kinematic = 1,
    #[default]
    Dynamic = 2,
}

#[derive(Copy, Clone, Debug)]
pub enum ShapeDesc {
    Sphere {
        radius: f32,
    },
    Box {
        half_extents: [f32; 3],
    },
    Capsule {
        radius: f32,
        height: f32,
        axis: Axis,
    },
    Cylinder {
        half_extents: [f32; 3],
        axis: Axis,
    },
}

impl Default for ShapeDesc {
    fn default() -> Self {
        Self::Capsule {
            radius: 0.25,
            height: 1.0,
            axis: Axis::Y,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct BodyDesc {
    pub user_id: i32,
    pub shape: ShapeDesc,
    pub transform: Transform,
    pub motion: MotionType,
    pub mass: f32,
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub lock_tilt: bool,
    pub collision_group: u16,
    pub collision_mask: u16,
}

impl Default for BodyDesc {
    fn default() -> Self {
        Self {
            user_id: 0,
            shape: ShapeDesc::default(),
            transform: Transform::IDENTITY,
            motion: MotionType::Dynamic,
            mass: 1.0,
            friction: 0.6,
            restitution: 0.2,
            linear_damping: 0.0,
            angular_damping: 0.0,
            lock_tilt: false,
            collision_group: DEFAULT_GROUP,
            collision_mask: ALL_GROUPS,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct MeshColliderDesc {
    pub user_id: i32,
    pub transform: Transform,
    pub friction: f32,
    pub restitution: f32,
    pub collision_group: u16,
    pub collision_mask: u16,
}

impl Default for MeshColliderDesc {
    fn default() -> Self {
        Self {
            user_id: 0,
            transform: Transform::IDENTITY,
            friction: 0.6,
            restitution: 0.2,
            collision_group: DEFAULT_GROUP,
            collision_mask: ALL_GROUPS,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct RayHit {
    pub body_id: BodyId,
    pub user_id: i32,
    pub point: Vec3,
    pub normal: Vec3,
    pub fraction: f32,
}

struct SceneBody {
    user_id: i32,
    motion: MotionType,
    rb_handle: RigidBodyHandle,
    col_handle: ColliderHandle,
}

/// General-purpose 3D rigid body physics world backed by Rapier3D.
pub struct WorldPhysics {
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
    query_pipeline: QueryPipeline,
    bodies: Pool<SceneBody, BodyTag>,
    collider_to_body: HashMap<ColliderHandle, BodyId>,
    accumulator: f32,
}

impl WorldPhysics {
    pub fn new(gravity: Vec3) -> Self {
        let integration_parameters = IntegrationParameters {
            dt: FIXED_STEP_SECONDS,
            ..Default::default()
        };
        Self {
            gravity: vector![gravity.x, gravity.y, gravity.z],
            integration_parameters,
            physics_pipeline: PhysicsPipeline::new(),
            island_manager: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            rigid_body_set: RigidBodySet::new(),
            collider_set: ColliderSet::new(),
            impulse_joint_set: ImpulseJointSet::new(),
            multibody_joint_set: MultibodyJointSet::new(),
            ccd_solver: CCDSolver::new(),
            query_pipeline: QueryPipeline::new(),
            bodies: Pool::new(),
            collider_to_body: HashMap::new(),
            accumulator: 0.0,
        }
    }

    pub fn set_gravity(&mut self, gravity: Vec3) {
        self.gravity = vector![gravity.x, gravity.y, gravity.z];
    }

    pub fn gravity(&self) -> Vec3 {
        Vec3::new(self.gravity.x, self.gravity.y, self.gravity.z)
    }

    pub fn body_count(&self) -> u32 {
        self.bodies.len()
    }

    pub fn contains(&self, id: BodyId) -> bool {
        self.bodies.contains(id)
    }

    pub fn add_body(&mut self, desc: BodyDesc) -> BodyId {
        let iso = transform_to_iso(desc.transform);
        let mut rb_builder = match desc.motion {
            MotionType::Static => RigidBodyBuilder::fixed(),
            MotionType::Kinematic => RigidBodyBuilder::kinematic_position_based(),
            MotionType::Dynamic => RigidBodyBuilder::dynamic()
                .linear_damping(desc.linear_damping.clamp(0.0, 10.0))
                .angular_damping(desc.angular_damping.clamp(0.0, 10.0)),
        }
        .position(iso);

        if desc.motion == MotionType::Dynamic && desc.lock_tilt {
            rb_builder = rb_builder.enabled_rotations(false, true, false);
        }

        let rb_handle = self.rigid_body_set.insert(rb_builder.build());
        let (shape, local_rot) = create_shape(desc.shape);
        let mut col_builder = ColliderBuilder::new(shape)
            .rotation(local_rot)
            .friction(desc.friction)
            .restitution(desc.restitution)
            .collision_groups(InteractionGroups::new(
                Group::from_bits_truncate(u32::from(desc.collision_group)),
                Group::from_bits_truncate(u32::from(desc.collision_mask)),
            ));
        if desc.motion == MotionType::Dynamic {
            col_builder = col_builder.mass(desc.mass.max(MIN_DYNAMIC_MASS));
        }

        let col_handle = self.collider_set.insert_with_parent(
            col_builder.build(),
            rb_handle,
            &mut self.rigid_body_set,
        );

        let id = self.bodies.insert(SceneBody {
            user_id: desc.user_id,
            motion: desc.motion,
            rb_handle,
            col_handle,
        });
        self.collider_to_body.insert(col_handle, id);
        self.query_pipeline.update(&self.collider_set);
        id
    }

    pub fn add_mesh_collider(&mut self, asset: &AssetData, desc: MeshColliderDesc) -> Option<BodyId> {
        let positions: Vec<[f32; 3]> = asset.vertices.iter().map(|v| v.position).collect();
        self.add_triangle_mesh(&positions, &asset.indices, desc)
    }

    pub fn add_triangle_mesh(
        &mut self,
        positions: &[[f32; 3]],
        indices: &[u32],
        desc: MeshColliderDesc,
    ) -> Option<BodyId> {
        if positions.is_empty() || indices.len() < 3 {
            return None;
        }
        let scale = desc.transform.scale;
        let verts: Vec<Point<Real>> = positions
            .iter()
            .map(|p| point![p[0] * scale.x, p[1] * scale.y, p[2] * scale.z])
            .collect();
        let vert_count = verts.len() as u32;
        let mut tris: Vec<[u32; 3]> = Vec::with_capacity(indices.len() / 3);
        for &[i0, i1, i2] in indices.as_chunks::<3>().0 {
            if i0 >= vert_count || i1 >= vert_count || i2 >= vert_count {
                return None;
            }
            tris.push([i0, i1, i2]);
        }
        if tris.is_empty() {
            return None;
        }

        let rb_handle = self
            .rigid_body_set
            .insert(RigidBodyBuilder::fixed().position(transform_to_iso(desc.transform)).build());
        let col = ColliderBuilder::trimesh(verts, tris)
            .ok()?
            .friction(desc.friction)
            .restitution(desc.restitution)
            .collision_groups(InteractionGroups::new(
                Group::from_bits_truncate(u32::from(desc.collision_group)),
                Group::from_bits_truncate(u32::from(desc.collision_mask)),
            ))
            .build();
        let col_handle =
            self.collider_set
                .insert_with_parent(col, rb_handle, &mut self.rigid_body_set);

        let id = self.bodies.insert(SceneBody {
            user_id: desc.user_id,
            motion: MotionType::Static,
            rb_handle,
            col_handle,
        });
        self.collider_to_body.insert(col_handle, id);
        self.query_pipeline.update(&self.collider_set);
        Some(id)
    }

    pub fn remove_body(&mut self, id: BodyId) -> bool {
        let Some(entry) = self.bodies.remove(id) else {
            return false;
        };
        self.collider_to_body.remove(&entry.col_handle);
        self.rigid_body_set.remove(
            entry.rb_handle,
            &mut self.island_manager,
            &mut self.collider_set,
            &mut self.impulse_joint_set,
            &mut self.multibody_joint_set,
            true,
        );
        self.query_pipeline.update(&self.collider_set);
        true
    }

    pub fn transform(&self, id: BodyId) -> Option<Transform> {
        let entry = self.bodies.get(id)?;
        let rb = self.rigid_body_set.get(entry.rb_handle)?;
        Some(iso_to_transform(*rb.position()))
    }

    pub fn set_transform(&mut self, id: BodyId, tf: Transform) -> bool {
        let Some(entry) = self.bodies.get(id) else {
            return false;
        };
        let Some(rb) = self.rigid_body_set.get_mut(entry.rb_handle) else {
            return false;
        };
        let iso = transform_to_iso(tf);
        if entry.motion == MotionType::Kinematic {
            rb.set_next_kinematic_position(iso);
        } else {
            rb.set_position(iso, true);
        }
        true
    }

    pub fn linear_velocity(&self, id: BodyId) -> Option<Vec3> {
        let entry = self.bodies.get(id)?;
        let rb = self.rigid_body_set.get(entry.rb_handle)?;
        let v = rb.linvel();
        Some(Vec3::new(v.x, v.y, v.z))
    }

    pub fn set_linear_velocity(&mut self, id: BodyId, vel: Vec3) -> bool {
        let Some(entry) = self.bodies.get(id) else {
            return false;
        };
        let Some(rb) = self.rigid_body_set.get_mut(entry.rb_handle) else {
            return false;
        };
        rb.set_linvel(vector![vel.x, vel.y, vel.z], true);
        true
    }

    pub fn apply_impulse(&mut self, id: BodyId, impulse: Vec3) -> bool {
        let Some(entry) = self.bodies.get(id) else {
            return false;
        };
        let Some(rb) = self.rigid_body_set.get_mut(entry.rb_handle) else {
            return false;
        };
        rb.apply_impulse(vector![impulse.x, impulse.y, impulse.z], true);
        true
    }

    pub fn step(&mut self, dt_seconds: f32) {
        if dt_seconds <= 0.0 {
            return;
        }
        self.accumulator += dt_seconds.min(MAX_STEP_DT_SECONDS);
        while self.accumulator >= FIXED_STEP_SECONDS {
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
                Some(&mut self.query_pipeline),
                &(),
                &(),
            );
            self.accumulator -= FIXED_STEP_SECONDS;
        }
        self.query_pipeline.update(&self.collider_set);
    }

    pub fn raycast(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
        mask: u16,
    ) -> Option<RayHit> {
        let len = direction.length();
        if len < 1e-6 || max_distance <= 0.0 {
            return None;
        }
        let dir = direction / len;
        let ray = Ray::new(
            point![origin.x, origin.y, origin.z],
            vector![dir.x, dir.y, dir.z],
        );
        let filter = QueryFilter::default().groups(InteractionGroups::new(
            Group::ALL,
            Group::from_bits_truncate(u32::from(mask)),
        ));
        let (col_handle, inter) = self.query_pipeline.cast_ray_and_get_normal(
            &self.rigid_body_set,
            &self.collider_set,
            &ray,
            max_distance,
            true,
            filter,
        )?;
        let &body_id = self.collider_to_body.get(&col_handle)?;
        let user_id = self.bodies.get(body_id).map_or(0, |b| b.user_id);
        let pt = ray.point_at(inter.time_of_impact);
        Some(RayHit {
            body_id,
            user_id,
            point: Vec3::new(pt.x, pt.y, pt.z),
            normal: Vec3::new(inter.normal.x, inter.normal.y, inter.normal.z),
            fraction: inter.time_of_impact / max_distance,
        })
    }
}

fn create_shape(desc: ShapeDesc) -> (SharedShape, Vector<Real>) {
    match desc {
        ShapeDesc::Sphere { radius } => (
            SharedShape::ball(radius.max(MIN_DIMENSION)),
            vector![0.0, 0.0, 0.0],
        ),
        ShapeDesc::Box { half_extents } => (
            SharedShape::cuboid(
                half_extents[0].max(MIN_DIMENSION),
                half_extents[1].max(MIN_DIMENSION),
                half_extents[2].max(MIN_DIMENSION),
            ),
            vector![0.0, 0.0, 0.0],
        ),
        ShapeDesc::Capsule {
            radius,
            height,
            axis,
        } => {
            let r = radius.max(MIN_DIMENSION);
            let hh = (height * 0.5).max(MIN_DIMENSION);
            let shape = match axis {
                Axis::X => SharedShape::capsule_x(hh, r),
                Axis::Y => SharedShape::capsule_y(hh, r),
                Axis::Z => SharedShape::capsule_z(hh, r),
            };
            (shape, vector![0.0, 0.0, 0.0])
        }
        ShapeDesc::Cylinder { half_extents, axis } => match axis {
            Axis::Y => (
                SharedShape::cylinder(
                    half_extents[1].max(MIN_DIMENSION),
                    half_extents[0].max(half_extents[2]).max(MIN_DIMENSION),
                ),
                vector![0.0, 0.0, 0.0],
            ),
            Axis::X => (
                SharedShape::cylinder(
                    half_extents[0].max(MIN_DIMENSION),
                    half_extents[1].max(half_extents[2]).max(MIN_DIMENSION),
                ),
                vector![0.0, 0.0, std::f32::consts::FRAC_PI_2],
            ),
            Axis::Z => (
                SharedShape::cylinder(
                    half_extents[2].max(MIN_DIMENSION),
                    half_extents[0].max(half_extents[1]).max(MIN_DIMENSION),
                ),
                vector![std::f32::consts::FRAC_PI_2, 0.0, 0.0],
            ),
        },
    }
}

fn transform_to_iso(tf: Transform) -> Isometry<Real> {
    let q = tf.rotation.normalize();
    let rot = nalgebra::UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
        q.w, q.x, q.y, q.z,
    ));
    Isometry::from_parts(
        Translation::new(tf.position.x, tf.position.y, tf.position.z),
        rot,
    )
}

fn iso_to_transform(iso: Isometry<Real>) -> Transform {
    let t = iso.translation.vector;
    let q = iso.rotation.quaternion();
    Transform {
        position: Vec3::new(t.x, t.y, t.z),
        rotation: Quat::from_xyzw(q.i, q.j, q.k, q.w).normalize(),
        scale: Vec3::ONE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_physics_gravity_collision_and_raycast() {
        let mut phys = WorldPhysics::new(Vec3::new(0.0, -9.81, 0.0));
        let floor = phys.add_body(BodyDesc {
            user_id: 1,
            shape: ShapeDesc::Box {
                half_extents: [10.0, 0.5, 10.0],
            },
            transform: Transform::from_position(0.0, -0.5, 0.0),
            motion: MotionType::Static,
            ..Default::default()
        });
        let ball = phys.add_body(BodyDesc {
            user_id: 2,
            shape: ShapeDesc::Sphere { radius: 0.5 },
            transform: Transform::from_position(0.0, 3.0, 0.0),
            motion: MotionType::Dynamic,
            ..Default::default()
        });
        assert_eq!(phys.body_count(), 2);

        for _ in 0..90 {
            phys.step(1.0 / 60.0);
        }
        let tf = phys.transform(ball).unwrap();
        assert!(tf.position.y < 1.5 && tf.position.y > 0.3);

        let hit = phys
            .raycast(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y, 10.0, ALL_GROUPS)
            .unwrap();
        assert_eq!(hit.body_id, ball);
        assert_eq!(hit.user_id, 2);

        assert!(phys.remove_body(floor));
        assert_eq!(phys.body_count(), 1);
    }

    #[test]
    fn cylinder_respects_axis_and_trimesh_applies_scale() {
        let mut phys = WorldPhysics::new(Vec3::new(0.0, -9.81, 0.0));
        let cyl = phys.add_body(BodyDesc {
            user_id: 7,
            shape: ShapeDesc::Cylinder {
                half_extents: [2.0, 0.25, 0.25],
                axis: Axis::X,
            },
            transform: Transform::from_position(0.0, 0.0, 0.0),
            motion: MotionType::Static,
            ..Default::default()
        });
        let hit_x = phys.raycast(Vec3::new(1.5, 2.0, 0.0), Vec3::NEG_Y, 5.0, ALL_GROUPS);
        assert!(hit_x.is_some());
        assert_eq!(hit_x.unwrap().body_id, cyl);
        let miss_y = phys.raycast(Vec3::new(0.0, 1.5, 2.0), Vec3::NEG_Z, 5.0, ALL_GROUPS);
        assert!(miss_y.is_none());

        let positions = [[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
        let indices = [0, 1, 2];
        let mut tf = Transform::from_position(0.0, -5.0, 0.0);
        tf.scale = Vec3::new(4.0, 1.0, 4.0);
        let mesh = phys
            .add_triangle_mesh(
                &positions,
                &indices,
                MeshColliderDesc {
                    transform: tf,
                    user_id: 9,
                    ..Default::default()
                },
            )
            .unwrap();
        let mesh_hit = phys
            .raycast(Vec3::new(2.5, -2.0, -2.5), Vec3::NEG_Y, 5.0, ALL_GROUPS)
            .unwrap();
        assert_eq!(mesh_hit.body_id, mesh);
        assert_eq!(mesh_hit.user_id, 9);
    }
}
