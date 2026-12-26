use mani_core::CoreError;
use thiserror::Error;

use crate::scene::EntityId;

/// Errors returned by scene hierarchy and entity operations.
#[derive(Debug, Error)]
pub enum SceneError {
    #[error("entity not found: {0:?}")]
    EntityNotFound(EntityId),

    #[error("parent entity not found: {0:?}")]
    ParentNotFound(EntityId),

    #[error("setting parent {parent:?} for {child:?} would create a hierarchy cycle")]
    HierarchyCycle { child: EntityId, parent: EntityId },

    #[error(transparent)]
    Core(#[from] CoreError),
}
