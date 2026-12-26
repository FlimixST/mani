//! 2D and 3D audio engine built on Kira with mixer buses, generational handles, and clocks.

pub mod clock;
pub mod engine;
pub mod error;
pub mod types;

pub use clock::AudioClock;
pub use engine::AudioEngine;
pub use error::AudioError;
pub use types::{
    AudioBus, PlayOptions, PlaybackState, SoundEntry, SoundHandle, SpatialOptions, VoiceEntry,
    VoiceHandle,
};
