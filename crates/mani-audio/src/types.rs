use std::time::Duration;

use glam::Vec3;
use kira::sound::PlaybackState as KiraPlaybackState;
use kira::sound::static_sound::{StaticSoundData, StaticSoundHandle};
use kira::track::SpatialTrackHandle;
use kira::{Decibels, Easing, Tween};
use mani_core::Handle;

/// Internal storage entry for a decoded audio asset.
#[derive(Debug)]
pub struct SoundEntry {
    pub(crate) data: StaticSoundData,
}

/// Internal storage entry for an active playing voice.
#[derive(Debug)]
pub struct VoiceEntry {
    pub(crate) handle: StaticSoundHandle,
    pub(crate) spatial_track: Option<SpatialTrackHandle>,
}

/// Generational handle to a loaded sound asset in [`crate::AudioEngine`].
pub type SoundHandle = Handle<SoundEntry>;

/// Generational handle to an active playing voice in [`crate::AudioEngine`].
pub type VoiceHandle = Handle<VoiceEntry>;

/// Logical mixer bus with independent volume and mute state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AudioBus {
    Master,
    #[default]
    Sfx,
    Music,
    Ui,
}

impl AudioBus {
    pub(crate) const COUNT: usize = 4;

    #[inline]
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Master => 0,
            Self::Sfx => 1,
            Self::Music => 2,
            Self::Ui => 3,
        }
    }
}

/// Current playback state of a voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaybackState {
    Playing,
    Pausing,
    Paused,
    WaitingToResume,
    Resuming,
    Stopping,
    Stopped,
}

impl From<KiraPlaybackState> for PlaybackState {
    fn from(state: KiraPlaybackState) -> Self {
        match state {
            KiraPlaybackState::Playing => Self::Playing,
            KiraPlaybackState::Pausing => Self::Pausing,
            KiraPlaybackState::Paused => Self::Paused,
            KiraPlaybackState::WaitingToResume => Self::WaitingToResume,
            KiraPlaybackState::Resuming => Self::Resuming,
            KiraPlaybackState::Stopping => Self::Stopping,
            KiraPlaybackState::Stopped => Self::Stopped,
        }
    }
}

/// Playback parameters for 2D and spatial voices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayOptions {
    pub bus: AudioBus,
    /// Linear gain (`0.0` is silent, `1.0` is unity gain).
    pub volume: f32,
    /// Speed and pitch multiplier (`1.0` is normal).
    pub playback_rate: f64,
    /// Stereo pan (`-1.0` left, `0.0` center, `1.0` right).
    pub panning: f32,
    pub looping: bool,
    pub fade_in: Duration,
    pub start_position_seconds: f64,
}

impl Default for PlayOptions {
    fn default() -> Self {
        Self {
            bus: AudioBus::Sfx,
            volume: 1.0,
            playback_rate: 1.0,
            panning: 0.0,
            looping: false,
            fade_in: Duration::ZERO,
            start_position_seconds: 0.0,
        }
    }
}

/// Playback parameters for a 3D spatialized voice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialOptions {
    pub position: Vec3,
    pub min_distance: f32,
    pub max_distance: f32,
    /// Panning strength in `0.0..=1.0`.
    pub spatialization_strength: f32,
    pub play: PlayOptions,
}

impl Default for SpatialOptions {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            min_distance: 1.0,
            max_distance: 100.0,
            spatialization_strength: 0.75,
            play: PlayOptions::default(),
        }
    }
}

/// Converts a linear gain factor to Kira decibels.
#[inline]
pub(crate) fn linear_to_decibels(gain: f32) -> Decibels {
    if !gain.is_finite() || gain <= 0.001 {
        Decibels::SILENCE
    } else {
        Decibels(20.0 * gain.log10())
    }
}

/// Builds a linear Kira tween for a fade duration.
#[inline]
pub(crate) fn linear_tween(duration: Duration) -> Tween {
    Tween {
        duration,
        easing: Easing::Linear,
        ..Tween::default()
    }
}
