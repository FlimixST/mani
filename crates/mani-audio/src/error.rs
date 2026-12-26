use thiserror::Error;

/// Errors returned by [`crate::AudioEngine`] operations.
#[derive(Debug, Error)]
pub enum AudioError {
    #[error("audio backend initialization failed: {0}")]
    BackendInit(String),

    #[error("failed to load audio asset: {0}")]
    LoadFailed(String),

    #[error("failed to start playback: {0}")]
    PlaybackFailed(String),

    #[error("audio resource limit reached: {0}")]
    ResourceLimit(String),

    #[error("invalid or stale sound handle")]
    InvalidSoundHandle,

    #[error("invalid or stale voice handle")]
    InvalidVoiceHandle,

    #[error("invalid {name}: {value}")]
    InvalidParameter { name: &'static str, value: f64 },

    #[error("audio pool error: {0}")]
    Pool(#[from] mani_core::CoreError),
}
