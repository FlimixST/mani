use thiserror::Error;

/// Errors returned by [`crate::PhysicsWorld`] operations.
#[derive(Debug, Error)]
pub enum PhysicsError {
    #[error("invalid or stale body handle")]
    InvalidBodyHandle,

    #[error("invalid or stale joint handle")]
    InvalidJointHandle,

    #[error("invalid collider dimensions: {reason}")]
    InvalidDimensions { reason: &'static str },

    #[error("invalid joint axis: must be finite and non-zero")]
    InvalidAxis,

    #[error("triangle mesh requires at least one vertex and one triangle")]
    EmptyMesh,

    #[error("invalid timestep {0}: must be finite and positive")]
    InvalidTimestep(f32),

    #[error("invalid mass {0}: must be finite and non-negative")]
    InvalidMass(f32),

    #[error("invalid scale: all components must be finite and positive")]
    InvalidScale,

    #[error("invalid physics parameter '{name}': {reason}")]
    InvalidParameter {
        name: &'static str,
        reason: &'static str,
    },

    #[error("body pool error: {0}")]
    Pool(#[from] mani_core::CoreError),
}
