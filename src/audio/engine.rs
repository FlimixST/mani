use std::path::Path;

use glam::{Quat, Vec3};
use kira::backend::DefaultBackend;
use kira::backend::mock::{MockBackend, MockBackendSettings};
use kira::listener::ListenerHandle;
use kira::sound::PlaybackState;
use kira::sound::static_sound::{StaticSoundData, StaticSoundHandle};
use kira::sound::streaming::{StreamingSoundData, StreamingSoundHandle};
use kira::track::{SpatialTrackBuilder, SpatialTrackDistances, SpatialTrackHandle};
use kira::{AudioManager, AudioManagerSettings, Decibels, Tween};
use thiserror::Error;

use crate::core::handle::{Handle, Pool};

pub struct SoundTag;
pub type SoundId = Handle<SoundTag>;

pub struct VoiceTag;
pub type VoiceId = Handle<VoiceTag>;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("audio backend error: {0}")]
    Backend(String),
    #[error("failed to load sound file: {0}")]
    Load(String),
    #[error("invalid sound id")]
    InvalidSoundId,
    #[error("audio clock has no loaded stream")]
    NotLoaded,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct EngineConfig {
    pub no_device: bool,
    pub sample_rate: u32,
}

#[derive(Copy, Clone, Debug)]
pub struct ListenerOptions {
    pub position: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
}

impl Default for ListenerOptions {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Play2dOptions {
    pub volume: f32,
    pub pitch: f32,
    pub loop_sound: bool,
}

impl Default for Play2dOptions {
    fn default() -> Self {
        Self {
            volume: 1.0,
            pitch: 1.0,
            loop_sound: false,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Play3dOptions {
    pub position: Vec3,
    pub volume: f32,
    pub pitch: f32,
    pub loop_sound: bool,
    pub min_distance: f32,
    pub max_distance: f32,
}

impl Default for Play3dOptions {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            volume: 1.0,
            pitch: 1.0,
            loop_sound: false,
            min_distance: 1.0,
            max_distance: 100.0,
        }
    }
}

enum BackendManager {
    Live(Box<AudioManager<DefaultBackend>>),
    Headless(Box<AudioManager<MockBackend>>),
}

impl BackendManager {
    fn play_static(&mut self, data: StaticSoundData) -> Result<StaticSoundHandle, AudioError> {
        match self {
            Self::Live(m) => m.play(data).map_err(|e| AudioError::Backend(e.to_string())),
            Self::Headless(m) => m.play(data).map_err(|e| AudioError::Backend(e.to_string())),
        }
    }

    fn play_streaming(
        &mut self,
        data: StreamingSoundData<kira::sound::FromFileError>,
    ) -> Result<StreamingSoundHandle<kira::sound::FromFileError>, AudioError> {
        match self {
            Self::Live(m) => m.play(data).map_err(|e| AudioError::Backend(e.to_string())),
            Self::Headless(m) => m.play(data).map_err(|e| AudioError::Backend(e.to_string())),
        }
    }

    fn set_master_volume(&mut self, db: Decibels) {
        match self {
            Self::Live(m) => m.main_track().set_volume(db, Tween::default()),
            Self::Headless(m) => m.main_track().set_volume(db, Tween::default()),
        }
    }

    fn add_spatial_track(
        &mut self,
        listener: &ListenerHandle,
        position: Vec3,
        min_distance: f32,
        max_distance: f32,
    ) -> Result<SpatialTrackHandle, AudioError> {
        let builder = SpatialTrackBuilder::new().distances(SpatialTrackDistances {
            min_distance: min_distance.max(0.01),
            max_distance: max_distance.max(min_distance + 0.01),
        });
        match self {
            Self::Live(m) => m
                .add_spatial_sub_track(listener, position, builder)
                .map_err(|e| AudioError::Backend(e.to_string())),
            Self::Headless(m) => m
                .add_spatial_sub_track(listener, position, builder)
                .map_err(|e| AudioError::Backend(e.to_string())),
        }
    }
}

struct VoiceEntry {
    handle: StaticSoundHandle,
    spatial_track: Option<SpatialTrackHandle>,
    paused: bool,
    looping: bool,
}

/// Unified audio engine owning a Kira backend, decoded SFX bank, listener, and voice pool.
pub struct AudioEngine {
    manager: BackendManager,
    listener: ListenerHandle,
    sounds: Pool<StaticSoundData, SoundTag>,
    voices: Pool<VoiceEntry, VoiceTag>,
}

impl AudioEngine {
    pub fn new(config: EngineConfig) -> Result<Self, AudioError> {
        let (manager, listener) = if config.no_device {
            let sr = if config.sample_rate > 0 {
                config.sample_rate
            } else {
                48_000
            };
            let mut m = AudioManager::<MockBackend>::new(AudioManagerSettings {
                backend_settings: MockBackendSettings { sample_rate: sr },
                ..Default::default()
            })
            .map_err(|()| AudioError::Backend("mock backend init failed".into()))?;
            let listener = m
                .add_listener(Vec3::ZERO, Quat::IDENTITY)
                .map_err(|e| AudioError::Backend(e.to_string()))?;
            (BackendManager::Headless(Box::new(m)), listener)
        } else {
            let mut m = AudioManager::<DefaultBackend>::new(AudioManagerSettings::default())
                .map_err(|e| AudioError::Backend(e.to_string()))?;
            let listener = m
                .add_listener(Vec3::ZERO, Quat::IDENTITY)
                .map_err(|e| AudioError::Backend(e.to_string()))?;
            (BackendManager::Live(Box::new(m)), listener)
        };

        Ok(Self {
            manager,
            listener,
            sounds: Pool::new(),
            voices: Pool::new(),
        })
    }

    pub fn set_master_volume(&mut self, volume: f32) {
        self.manager.set_master_volume(linear_to_db(volume));
    }

    pub fn set_listener(&mut self, options: ListenerOptions) {
        self.listener.set_position(options.position, Tween::default());
        let fwd = options.forward.normalize_or(Vec3::NEG_Z);
        let up = options.up.normalize_or(Vec3::Y);
        let right = fwd.cross(up).normalize_or(Vec3::X);
        let ortho_up = right.cross(fwd);
        let basis = glam::Mat3::from_cols(right, ortho_up, -fwd);
        let rot = Quat::from_mat3(&basis).normalize();
        self.listener.set_orientation(rot, Tween::default());
    }

    pub fn sound_count(&self) -> u32 {
        self.sounds.len()
    }

    pub fn has_sound(&self, id: SoundId) -> bool {
        self.sounds.contains(id)
    }

    pub fn voice_count(&self) -> u32 {
        self.voices.len()
    }

    pub fn load_sound(&mut self, path: impl AsRef<Path>) -> Result<SoundId, AudioError> {
        let data =
            StaticSoundData::from_file(path).map_err(|e| AudioError::Load(e.to_string()))?;
        Ok(self.sounds.insert(data))
    }

    pub fn unload_sound(&mut self, id: SoundId) -> bool {
        self.sounds.remove(id).is_some()
    }

    pub fn play_2d(&mut self, sound_id: SoundId, options: Play2dOptions) -> Result<VoiceId, AudioError> {
        let template = self.sounds.get(sound_id).ok_or(AudioError::InvalidSoundId)?;
        let mut data = template
            .volume(linear_to_db(options.volume))
            .playback_rate(f64::from(options.pitch.max(0.01)));
        if options.loop_sound {
            data = data.loop_region(..);
        }
        let handle = self.manager.play_static(data)?;
        Ok(self.voices.insert(VoiceEntry {
            handle,
            spatial_track: None,
            paused: false,
            looping: options.loop_sound,
        }))
    }

    pub fn play_3d(&mut self, sound_id: SoundId, options: Play3dOptions) -> Result<VoiceId, AudioError> {
        let template = self
            .sounds
            .get(sound_id)
            .ok_or(AudioError::InvalidSoundId)?
            .clone();
        let mut track = self.manager.add_spatial_track(
            &self.listener,
            options.position,
            options.min_distance,
            options.max_distance,
        )?;
        let mut data = template
            .volume(linear_to_db(options.volume))
            .playback_rate(f64::from(options.pitch.max(0.01)));
        if options.loop_sound {
            data = data.loop_region(..);
        }
        let handle = track
            .play(data)
            .map_err(|e| AudioError::Backend(e.to_string()))?;
        Ok(self.voices.insert(VoiceEntry {
            handle,
            spatial_track: Some(track),
            paused: false,
            looping: options.loop_sound,
        }))
    }

    pub fn stop_voice(&mut self, id: VoiceId) -> bool {
        let Some(mut entry) = self.voices.remove(id) else {
            return false;
        };
        entry.handle.stop(Tween::default());
        true
    }

    pub fn stop_all_voices(&mut self) {
        for (_, entry) in self.voices.iter_mut() {
            entry.handle.stop(Tween::default());
        }
        self.voices.clear();
    }

    pub fn pause_voice(&mut self, id: VoiceId) -> bool {
        let Some(entry) = self.voices.get_mut(id) else {
            return false;
        };
        entry.handle.pause(Tween::default());
        entry.paused = true;
        true
    }

    pub fn resume_voice(&mut self, id: VoiceId) -> bool {
        let Some(entry) = self.voices.get_mut(id) else {
            return false;
        };
        entry.handle.resume(Tween::default());
        entry.paused = false;
        true
    }

    pub fn set_voice_volume(&mut self, id: VoiceId, volume: f32) -> bool {
        let Some(entry) = self.voices.get_mut(id) else {
            return false;
        };
        entry
            .handle
            .set_volume(linear_to_db(volume), Tween::default());
        true
    }

    pub fn set_voice_pitch(&mut self, id: VoiceId, pitch: f32) -> bool {
        let Some(entry) = self.voices.get_mut(id) else {
            return false;
        };
        entry
            .handle
            .set_playback_rate(f64::from(pitch.max(0.01)), Tween::default());
        true
    }

    pub fn set_voice_position(&mut self, id: VoiceId, position: Vec3) -> bool {
        let Some(entry) = self.voices.get_mut(id) else {
            return false;
        };
        if let Some(track) = &mut entry.spatial_track {
            track.set_position(position, Tween::default());
            return true;
        }
        false
    }

    pub fn is_voice_playing(&self, id: VoiceId) -> bool {
        let Some(entry) = self.voices.get(id) else {
            return false;
        };
        !entry.paused && entry.handle.state() == PlaybackState::Playing
    }

    pub fn is_voice_paused(&self, id: VoiceId) -> bool {
        self.voices.get(id).is_some_and(|e| e.paused)
    }

    /// Reaps voices that reached their end while preserving paused voices.
    pub fn update(&mut self) {
        let to_remove: Vec<VoiceId> = self
            .voices
            .iter()
            .filter_map(|(id, e)| {
                let at_end = e.handle.state() == PlaybackState::Stopped;
                if should_reap_voice(e.paused, e.looping, at_end) {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        for id in to_remove {
            self.voices.remove(id);
        }
    }
}

fn should_reap_voice(paused: bool, looping: bool, at_end: bool) -> bool {
    if paused || looping {
        return false;
    }
    at_end
}

fn linear_to_db(volume: f32) -> Decibels {
    if volume <= 1e-5 {
        Decibels::SILENCE
    } else {
        Decibels(20.0 * volume.log10())
    }
}

/// Streaming music/timeline clock sharing an existing AudioEngine instance.
#[derive(Default)]
pub struct AudioClock {
    handle: Option<StreamingSoundHandle<kira::sound::FromFileError>>,
    duration: Option<f32>,
}

impl AudioClock {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn load(
        &mut self,
        engine: &mut AudioEngine,
        path: impl AsRef<Path>,
        loop_stream: bool,
    ) -> Result<(), AudioError> {
        self.unload();
        let mut data =
            StreamingSoundData::from_file(path).map_err(|e| AudioError::Load(e.to_string()))?;
        let duration = data.duration().as_secs_f32();
        if loop_stream {
            data = data.loop_region(..);
        }
        let mut handle = engine.manager.play_streaming(data)?;
        handle.pause(Tween::default());
        self.handle = Some(handle);
        self.duration = Some(duration);
        Ok(())
    }

    pub fn unload(&mut self) {
        if let Some(mut h) = self.handle.take() {
            h.stop(Tween::default());
        }
        self.duration = None;
    }

    pub fn play(&mut self) -> Result<(), AudioError> {
        let h = self.handle.as_mut().ok_or(AudioError::NotLoaded)?;
        h.resume(Tween::default());
        Ok(())
    }

    pub fn pause(&mut self) {
        if let Some(h) = &mut self.handle {
            h.pause(Tween::default());
        }
    }

    pub fn stop(&mut self) {
        if let Some(h) = &mut self.handle {
            h.pause(Tween::default());
            h.seek_to(0.0);
        }
    }

    pub fn seek(&mut self, seconds: f32) -> Result<(), AudioError> {
        let h = self.handle.as_mut().ok_or(AudioError::NotLoaded)?;
        h.seek_to(f64::from(seconds.max(0.0)));
        Ok(())
    }

    pub fn position_seconds(&self) -> Option<f32> {
        self.handle.as_ref().map(|h| h.position() as f32)
    }

    pub fn duration_seconds(&self) -> Option<f32> {
        self.duration
    }

    pub fn is_playing(&self) -> bool {
        self.handle
            .as_ref()
            .is_some_and(|h| h.state() == PlaybackState::Playing)
    }

    pub fn set_volume(&mut self, volume: f32) {
        if let Some(h) = &mut self.handle {
            h.set_volume(linear_to_db(volume), Tween::default());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_reap_voice_keeps_paused_and_looping_alive() {
        assert!(!should_reap_voice(true, false, true));
        assert!(!should_reap_voice(true, false, false));
        assert!(!should_reap_voice(false, true, true));
        assert!(!should_reap_voice(false, false, false));
        assert!(should_reap_voice(false, false, true));
    }

    #[test]
    fn audio_engine_initializes_headless_and_rejects_invalid_handles() {
        let mut audio = AudioEngine::new(EngineConfig {
            no_device: true,
            sample_rate: 48_000,
        })
        .unwrap();

        assert_eq!(audio.sound_count(), 0);
        assert_eq!(audio.voice_count(), 0);

        audio.set_listener(ListenerOptions {
            position: Vec3::new(0.0, 1.5, 0.0),
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
        });
        audio.set_master_volume(0.8);

        assert!(!audio.has_sound(SoundId::INVALID));
        assert!(!audio.unload_sound(SoundId::INVALID));
        assert!(matches!(
            audio.play_2d(SoundId::INVALID, Play2dOptions::default()),
            Err(AudioError::InvalidSoundId)
        ));
        assert!(matches!(
            audio.play_3d(SoundId::INVALID, Play3dOptions::default()),
            Err(AudioError::InvalidSoundId)
        ));
        assert!(!audio.stop_voice(VoiceId::INVALID));
        assert!(!audio.pause_voice(VoiceId::INVALID));
        assert!(!audio.resume_voice(VoiceId::INVALID));
        assert!(!audio.set_voice_volume(VoiceId::INVALID, 0.5));
        assert!(!audio.set_voice_pitch(VoiceId::INVALID, 1.2));
        assert!(!audio.set_voice_position(VoiceId::INVALID, Vec3::ONE));
        assert!(!audio.is_voice_playing(VoiceId::INVALID));
        assert!(!audio.is_voice_paused(VoiceId::INVALID));

        audio.update();

        let mut clock = AudioClock::new();
        assert!(!clock.is_playing());
        assert_eq!(clock.position_seconds(), None);
        assert_eq!(clock.duration_seconds(), None);
        assert!(matches!(clock.play(), Err(AudioError::NotLoaded)));
        assert!(matches!(clock.seek(1.0), Err(AudioError::NotLoaded)));
    }
}
