use glam::{Quat, Vec3};
use mani_core::{Handle, Transform};

/// Internal storage entry for a physics body.
#[derive(Debug)]
pub struct BodyEntry {
    pub(crate) rb_handle: rapier3d::dynamics::RigidBodyHandle,
    pub(crate) collider_handle: rapier3d::geometry::ColliderHandle,
    pub(crate) shape: ColliderShape,
    pub(crate) scale: Vec3,
    pub(crate) user_data: u64,
}

/// Internal storage entry for a physics joint.
#[derive(Debug)]
pub struct JointEntry {
    pub(crate) joint_handle: rapier3d::dynamics::ImpulseJointHandle,
}

/// Generational handle to a rigid body in a [`crate::PhysicsWorld`].
pub type BodyHandle = Handle<BodyEntry>;

/// Generational handle to a joint in a [`crate::PhysicsWorld`].
pub type JointHandle = Handle<JointEntry>;

/// Rigid body motion type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BodyType {
    /// Simulated by forces, gravity, and contacts.
    #[default]
    Dynamic,
    /// Immovable static body.
    Fixed,
    /// Moved by setting target transforms directly.
    KinematicPosition,
    /// Moved by setting linear and angular velocities directly.
    KinematicVelocity,
}

/// Primitive collider geometry before applying body scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColliderShape {
    /// Axis-aligned box defined by half-extents along X, Y, Z.
    Cuboid { half_extents: Vec3 },
    /// Sphere defined by radius.
    Sphere { radius: f32 },
    /// Capsule aligned along the local Y axis.
    CapsuleY { half_height: f32, radius: f32 },
    /// Cylinder aligned along the local Y axis.
    Cylinder { half_height: f32, radius: f32 },
    /// Cone aligned along the local Y axis.
    Cone { half_height: f32, radius: f32 },
    /// Infinite plane with outward normal along local +Y.
    HalfSpaceY,
}

/// Bitmask pair controlling which colliders can interact or match queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CollisionGroups {
    /// Groups this collider belongs to.
    pub memberships: u32,
    /// Groups this collider interacts with.
    pub filters: u32,
}

impl CollisionGroups {
    /// Interacts with all groups.
    pub const ALL: Self = Self {
        memberships: u32::MAX,
        filters: u32::MAX,
    };

    /// Interacts with no groups.
    pub const NONE: Self = Self {
        memberships: 0,
        filters: 0,
    };

    /// Creates a collision group pair from membership and filter masks.
    #[inline]
    pub const fn new(memberships: u32, filters: u32) -> Self {
        Self {
            memberships,
            filters,
        }
    }
}

impl Default for CollisionGroups {
    fn default() -> Self {
        Self::ALL
    }
}

/// Configuration for creating a rigid body and its attached collider.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyDesc {
    pub body_type: BodyType,
    pub shape: ColliderShape,
    pub transform: Transform,
    /// Explicit body mass in kilograms; when `None`, collider density determines mass.
    pub mass: Option<f32>,
    pub density: f32,
    pub restitution: f32,
    pub friction: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub ccd_enabled: bool,
    pub is_sensor: bool,
    pub enable_collision_events: bool,
    pub collision_groups: CollisionGroups,
    pub user_data: u64,
    pub lock_rotations: bool,
    pub lock_translations: bool,
    pub can_sleep: bool,
}

impl Default for BodyDesc {
    fn default() -> Self {
        Self {
            body_type: BodyType::Dynamic,
            shape: ColliderShape::Cuboid {
                half_extents: Vec3::splat(0.5),
            },
            transform: Transform::IDENTITY,
            mass: None,
            density: 1.0,
            restitution: 0.0,
            friction: 0.5,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 1.0,
            ccd_enabled: false,
            is_sensor: false,
            enable_collision_events: false,
            collision_groups: CollisionGroups::ALL,
            user_data: 0,
            lock_rotations: false,
            lock_translations: false,
            can_sleep: true,
        }
    }
}

/// Filter controlling which colliders participate in raycasts and shapecasts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QueryFilter {
    pub groups: Option<CollisionGroups>,
    pub exclude_body: Option<BodyHandle>,
    pub exclude_sensors: bool,
    pub exclude_solids: bool,
    pub exclude_fixed: bool,
    pub exclude_kinematic: bool,
    pub exclude_dynamic: bool,
}

impl QueryFilter {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            groups: None,
            exclude_body: None,
            exclude_sensors: false,
            exclude_solids: false,
            exclude_fixed: false,
            exclude_kinematic: false,
            exclude_dynamic: false,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_groups(mut self, groups: CollisionGroups) -> Self {
        self.groups = Some(groups);
        self
    }

    #[inline]
    #[must_use]
    pub const fn exclude_body(mut self, body: BodyHandle) -> Self {
        self.exclude_body = Some(body);
        self
    }

    #[inline]
    #[must_use]
    pub const fn exclude_sensors(mut self) -> Self {
        self.exclude_sensors = true;
        self
    }

    #[inline]
    #[must_use]
    pub const fn exclude_solids(mut self) -> Self {
        self.exclude_solids = true;
        self
    }

    #[inline]
    #[must_use]
    pub const fn exclude_fixed(mut self) -> Self {
        self.exclude_fixed = true;
        self
    }

    #[inline]
    #[must_use]
    pub const fn exclude_kinematic(mut self) -> Self {
        self.exclude_kinematic = true;
        self
    }

    #[inline]
    #[must_use]
    pub const fn exclude_dynamic(mut self) -> Self {
        self.exclude_dynamic = true;
        self
    }
}

/// Closest intersection returned by a raycast query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaycastHit {
    pub body: BodyHandle,
    pub point: Vec3,
    pub normal: Vec3,
    pub distance: f32,
    pub user_data: u64,
}

/// Closest intersection returned by a shape sweep query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapecastHit {
    pub body: BodyHandle,
    pub point: Vec3,
    pub normal: Vec3,
    pub distance: f32,
    pub user_data: u64,
}

/// Whether a collision or sensor overlap started or ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CollisionEventKind {
    Started,
    Stopped,
}

/// Collision or sensor overlap transition reported after stepping the world.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CollisionEvent {
    pub body_a: BodyHandle,
    pub body_b: BodyHandle,
    pub kind: CollisionEventKind,
    pub is_sensor: bool,
}

/// Bitmask of locked degrees of freedom for a generic joint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct JointAxisMask(u8);

impl JointAxisMask {
    pub const NONE: Self = Self(0);
    pub const LIN_X: Self = Self(1 << 0);
    pub const LIN_Y: Self = Self(1 << 1);
    pub const LIN_Z: Self = Self(1 << 2);
    pub const ANG_X: Self = Self(1 << 3);
    pub const ANG_Y: Self = Self(1 << 4);
    pub const ANG_Z: Self = Self(1 << 5);
    pub const LOCK_TRANSLATION: Self = Self(Self::LIN_X.0 | Self::LIN_Y.0 | Self::LIN_Z.0);
    pub const LOCK_ROTATION: Self = Self(Self::ANG_X.0 | Self::ANG_Y.0 | Self::ANG_Z.0);
    pub const LOCK_ALL: Self = Self(Self::LOCK_TRANSLATION.0 | Self::LOCK_ROTATION.0);

    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Single translational or rotational degree of freedom on a joint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JointAxis {
    LinX,
    LinY,
    LinZ,
    AngX,
    AngY,
    AngZ,
}

/// Inclusive `[min, max]` range for a joint axis (meters or radians).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointLimits {
    pub min: f32,
    pub max: f32,
}

/// Integration model for a joint spring-damper motor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum JointMotorModel {
    /// Stiffness and damping act directly as acceleration gains (mass-independent).
    #[default]
    AccelerationBased,
    /// Stiffness and damping act as physical force/torque gains (N/m or N*m/rad).
    ForceBased,
}

/// Spring-damper motor settings for a joint axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointMotor {
    pub target_position: f32,
    pub target_velocity: f32,
    pub stiffness: f32,
    pub damping: f32,
    pub max_force: Option<f32>,
    pub model: JointMotorModel,
}

/// Descriptor for a fixed joint locking all relative motion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedJointDesc {
    pub local_anchor_a: Vec3,
    pub local_anchor_b: Vec3,
    pub contacts_enabled: bool,
}

impl Default for FixedJointDesc {
    fn default() -> Self {
        Self {
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::ZERO,
            contacts_enabled: true,
        }
    }
}

/// Descriptor for a hinge joint rotating around a shared local axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RevoluteJointDesc {
    pub axis: Vec3,
    pub local_anchor_a: Vec3,
    pub local_anchor_b: Vec3,
    pub limits: Option<JointLimits>,
    pub motor: Option<JointMotor>,
    pub contacts_enabled: bool,
}

impl Default for RevoluteJointDesc {
    fn default() -> Self {
        Self {
            axis: Vec3::Y,
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::ZERO,
            limits: None,
            motor: None,
            contacts_enabled: true,
        }
    }
}

/// Descriptor for a ball-and-socket joint locking relative translation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphericalJointDesc {
    pub local_anchor_a: Vec3,
    pub local_anchor_b: Vec3,
    pub contacts_enabled: bool,
}

impl Default for SphericalJointDesc {
    fn default() -> Self {
        Self {
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::ZERO,
            contacts_enabled: true,
        }
    }
}

/// Descriptor for a configurable 6-DOF generic joint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenericJointDesc {
    pub locked_axes: JointAxisMask,
    pub local_anchor_a: Vec3,
    pub local_anchor_b: Vec3,
    pub local_basis_a: Quat,
    pub local_basis_b: Quat,
    pub limits: [Option<JointLimits>; 6],
    pub motors: [Option<JointMotor>; 6],
    pub contacts_enabled: bool,
}

impl Default for GenericJointDesc {
    fn default() -> Self {
        Self {
            locked_axes: JointAxisMask::NONE,
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::ZERO,
            local_basis_a: Quat::IDENTITY,
            local_basis_b: Quat::IDENTITY,
            limits: [None; 6],
            motors: [None; 6],
            contacts_enabled: true,
        }
    }
}
