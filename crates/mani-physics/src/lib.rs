//! 3D physics simulation wrapper built on Rapier3D with `glam` math and generational handles.

pub mod error;
pub mod types;
pub mod world;

pub use error::PhysicsError;
pub use types::{
    BodyDesc, BodyEntry, BodyHandle, BodyType, ColliderShape, CollisionEvent, CollisionEventKind,
    CollisionGroups, FixedJointDesc, GenericJointDesc, JointAxis, JointAxisMask, JointEntry,
    JointHandle, JointLimits, JointMotor, JointMotorModel, QueryFilter, RaycastHit,
    RevoluteJointDesc, ShapecastHit, SphericalJointDesc,
};
pub use world::PhysicsWorld;
