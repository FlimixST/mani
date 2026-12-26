use std::fmt;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use glam::{Quat, Vec3};
use kira::backend::cpal::{CpalBackend, CpalBackendSettings};
use kira::backend::mock::{MockBackend, MockBackendSettings};
use kira::clock::ClockSpeed;
use kira::listener::{ListenerHandle, ListenerId};
use kira::sound::PlaybackState as KiraPlaybackState;
use kira::sound::static_sound::{StaticSoundData, StaticSoundHandle, StaticSoundSettings};
use kira::track::{
    MainTrackHandle, SpatialTrackBuilder, SpatialTrackDistances, SpatialTrackHandle, TrackBuilder,
    TrackHandle,
};
use kira::{AudioManager, AudioManagerSettings, Decibels, Frame, StartTime};
use mani_core::Pool;

use crate::clock::AudioClock;
use crate::error::AudioError;
use crate::types::{
    AudioBus, PlayOptions, PlaybackState, SoundEntry, SoundHandle, SpatialOptions, VoiceEntry,
    VoiceHandle, linear_to_decibels, linear_tween,
};

const DEFAULT_HEADLESS_SAMPLE_RATE: u32 = 44_100;

enum BackendManager {
    Cpal(Box<AudioManager<CpalBackend>>),
    Mock(Box<AudioManager<MockBackend>>),
}

impl BackendManager {
    fn main_track(&mut self) -> &mut MainTrackHandle {
        match self {
            Self::Cpal(manager) => manager.main_track(),
            Self::Mock(manager) => manager.main_track(),
        }
    }

    fn add_sub_track(&mut self, builder: TrackBuilder) -> Result<TrackHandle, AudioError> {
        let result = match self {
            Self::Cpal(manager) => manager.add_sub_track(builder),
            Self::Mock(manager) => manager.add_sub_track(builder),
        };
        result.map_err(|err| AudioError::ResourceLimit(err.to_string()))
    }

    fn add_spatial_sub_track(
        &mut self,
        listener: ListenerId,
        position: [f32; 3],
        builder: SpatialTrackBuilder,
    ) -> Result<SpatialTrackHandle, AudioError> {
        let result = match self {
            Self::Cpal(manager) => manager.add_spatial_sub_track(listener, position, builder),
            Self::Mock(manager) => manager.add_spatial_sub_track(listener, position, builder),
        };
        result.map_err(|err| AudioError::ResourceLimit(err.to_string()))
    }

    fn add_listener(
        &mut self,
        position: [f32; 3],
        orientation: [f32; 4],
    ) -> Result<ListenerHandle, AudioError> {
        let result = match self {
            Self::Cpal(manager) => manager.add_listener(position, orientation),
            Self::Mock(manager) => manager.add_listener(position, orientation),
        };
        result.map_err(|err| AudioError::ResourceLimit(err.to_string()))
    }

    fn add_clock(&mut self, speed: ClockSpeed) -> Result<kira::clock::ClockHandle, AudioError> {
        let result = match self {
            Self::Cpal(manager) => manager.add_clock(speed),
            Self::Mock(manager) => manager.add_clock(speed),
        };
        result.map_err(|err| AudioError::ResourceLimit(err.to_string()))
    }
}

#[derive(Debug, Clone, Copy)]
struct BusState {
    volume: f32,
    muted: bool,
}

impl Default for BusState {
    fn default() -> Self {
        Self {
            volume: 1.0,
            muted: false,
        }
    }
}

/// 2D and 3D audio engine wrapping Kira with bus routing, generational handles, and clocks.
pub struct AudioEngine {
    manager: BackendManager,
    sample_rate: Option<u32>,
    listener: ListenerHandle,
    sfx_track: TrackHandle,
    music_track: TrackHandle,
    ui_track: TrackHandle,
    bus_states: [BusState; AudioBus::COUNT],
    sounds: Pool<SoundEntry>,
    voices: Pool<VoiceEntry>,
}

impl fmt::Debug for AudioEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioEngine")
            .field("sample_rate", &self.sample_rate)
            .field("sound_count", &self.sounds.len())
            .field("active_voice_count", &self.voices.len())
            .field("bus_states", &self.bus_states)
            .finish()
    }
}

impl AudioEngine {
    /// Initializes an audio engine attached to the default OS audio output device.
    ///
    /// # Errors
    /// Returns [`AudioError::BackendInit`] if the audio device cannot be opened, or
    /// [`AudioError::ResourceLimit`] if initial mixer tracks or listener cannot be created.
    pub fn new() -> Result<Self, AudioError> {
        let settings = AudioManagerSettings::<CpalBackend> {
            backend_settings: CpalBackendSettings::default(),
            ..AudioManagerSettings::default()
        };
        let manager = AudioManager::<CpalBackend>::new(settings)
            .map_err(|err| AudioError::BackendInit(err.to_string()))?;
        Self::from_backend(BackendManager::Cpal(Box::new(manager)), None)
    }

    /// Initializes a headless audio engine backed by Kira's `MockBackend` for tests and CI.
    ///
    /// When `sample_rate` is `None`, defaults to 44,100 Hz.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidParameter`] if `sample_rate` is `Some(0)`, or an
    /// initialization error if setup fails.
    pub fn new_headless(sample_rate: Option<u32>) -> Result<Self, AudioError> {
        let resolved_rate = sample_rate.unwrap_or(DEFAULT_HEADLESS_SAMPLE_RATE);
        if resolved_rate == 0 {
            return Err(AudioError::InvalidParameter {
                name: "sample_rate",
                value: 0.0,
            });
        }
        let settings = AudioManagerSettings::<MockBackend> {
            backend_settings: MockBackendSettings {
                sample_rate: resolved_rate,
            },
            ..AudioManagerSettings::default()
        };
        let manager = AudioManager::<MockBackend>::new(settings)
            .map_err(|()| AudioError::BackendInit("mock backend setup failed".to_owned()))?;
        Self::from_backend(BackendManager::Mock(Box::new(manager)), Some(resolved_rate))
    }

    fn from_backend(
        mut manager: BackendManager,
        sample_rate: Option<u32>,
    ) -> Result<Self, AudioError> {
        let listener = manager.add_listener(Vec3::ZERO.to_array(), Quat::IDENTITY.to_array())?;
        let sfx_track = manager.add_sub_track(TrackBuilder::new())?;
        let music_track = manager.add_sub_track(TrackBuilder::new())?;
        let ui_track = manager.add_sub_track(TrackBuilder::new())?;

        Ok(Self {
            manager,
            sample_rate,
            listener,
            sfx_track,
            music_track,
            ui_track,
            bus_states: [BusState::default(); AudioBus::COUNT],
            sounds: Pool::new(),
            voices: Pool::new(),
        })
    }

    /// Returns the known output sample rate in Hz, or `None` when device-managed.
    #[inline]
    #[must_use]
    pub fn sample_rate(&self) -> Option<u32> {
        self.sample_rate
    }

    #[inline]
    #[must_use]
    pub fn sound_count(&self) -> usize {
        self.sounds.len()
    }

    #[inline]
    #[must_use]
    pub fn active_voice_count(&self) -> usize {
        self.voices.len()
    }

    /// Advances the mock backend by one internal audio buffer block. No-op on CPAL.
    pub fn process_headless(&mut self) {
        if let BackendManager::Mock(manager) = &mut self.manager {
            manager.backend_mut().on_start_processing();
            manager.backend_mut().process();
        }
    }

    /// Reaps stopped voices and drops their spatial tracks without allocating.
    pub fn update(&mut self) {
        self.voices
            .retain(|_, entry| entry.handle.state() != KiraPlaybackState::Stopped);
    }

    /// Loads an encoded audio clip (WAV, OGG, MP3, FLAC) from an in-memory byte slice.
    ///
    /// # Errors
    /// Returns [`AudioError::LoadFailed`] if decoding fails, or [`AudioError::Pool`] if full.
    pub fn load_sound_from_bytes(&mut self, bytes: &[u8]) -> Result<SoundHandle, AudioError> {
        let cursor = Cursor::new(bytes.to_vec());
        let data = StaticSoundData::from_cursor(cursor)
            .map_err(|err| AudioError::LoadFailed(err.to_string()))?;
        Ok(self.sounds.insert(SoundEntry { data })?)
    }

    /// Loads an encoded audio clip (WAV, OGG, MP3, FLAC) from disk.
    ///
    /// # Errors
    /// Returns [`AudioError::LoadFailed`] if reading or decoding fails, or [`AudioError::Pool`]
    /// if full.
    pub fn load_sound_from_file(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<SoundHandle, AudioError> {
        let data = StaticSoundData::from_file(path)
            .map_err(|err| AudioError::LoadFailed(err.to_string()))?;
        Ok(self.sounds.insert(SoundEntry { data })?)
    }

    /// Creates a sound asset directly from interleaved stereo PCM frames (`[left, right]`).
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidParameter`] if `sample_rate == 0`, or [`AudioError::Pool`]
    /// if full.
    pub fn load_sound_from_pcm(
        &mut self,
        sample_rate: u32,
        frames: &[[f32; 2]],
    ) -> Result<SoundHandle, AudioError> {
        if sample_rate == 0 {
            return Err(AudioError::InvalidParameter {
                name: "sample_rate",
                value: 0.0,
            });
        }
        let kira_frames: Arc<[Frame]> = frames
            .iter()
            .map(|&[left, right]| Frame::new(left, right))
            .collect();
        let data = StaticSoundData {
            sample_rate,
            frames: kira_frames,
            settings: StaticSoundSettings::default(),
            slice: None,
        };
        Ok(self.sounds.insert(SoundEntry { data })?)
    }

    /// Removes a sound asset from the pool. Already-playing voices continue until finished.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSoundHandle`] if `handle` is stale or unknown.
    pub fn unload_sound(&mut self, handle: SoundHandle) -> Result<(), AudioError> {
        self.sounds
            .remove(handle)
            .ok_or(AudioError::InvalidSoundHandle)?;
        Ok(())
    }

    /// Returns the duration of a loaded sound asset.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSoundHandle`] if `handle` is stale or unknown.
    pub fn sound_duration(&self, handle: SoundHandle) -> Result<Duration, AudioError> {
        let entry = self
            .sounds
            .get(handle)
            .ok_or(AudioError::InvalidSoundHandle)?;
        Ok(entry.data.duration())
    }

    /// Plays a 2D sound on the bus specified in `options`.
    ///
    /// # Errors
    /// Returns an error if `sound` is invalid, `options` has invalid parameters, or playback
    /// cannot start.
    pub fn play(
        &mut self,
        sound: SoundHandle,
        options: PlayOptions,
    ) -> Result<VoiceHandle, AudioError> {
        let configured = self.prepare_sound_data(sound, options, StartTime::Immediate)?;
        let handle = self.play_on_bus(options.bus, configured)?;
        Ok(self.voices.insert(VoiceEntry {
            handle,
            spatial_track: None,
        })?)
    }

    /// Plays a sound scheduled to start `beat_offset` ticks after `clock`'s current tick.
    ///
    /// # Errors
    /// Returns an error if `sound` is invalid, `options` has invalid parameters, or playback
    /// cannot start.
    pub fn play_synced(
        &mut self,
        sound: SoundHandle,
        options: PlayOptions,
        clock: &AudioClock,
        beat_offset: u64,
    ) -> Result<VoiceHandle, AudioError> {
        let start_time = StartTime::ClockTime(clock.clock_time() + beat_offset);
        let configured = self.prepare_sound_data(sound, options, start_time)?;
        let handle = self.play_on_bus(options.bus, configured)?;
        Ok(self.voices.insert(VoiceEntry {
            handle,
            spatial_track: None,
        })?)
    }

    /// Plays a 3D spatialized sound attached to a dedicated spatial track routed under its bus.
    ///
    /// The spatial track is automatically dropped when [`Self::update`] reaps the finished voice.
    ///
    /// # Errors
    /// Returns an error if `sound` is invalid, spatial distances are invalid, or Kira's track
    /// capacity is exceeded.
    pub fn play_spatial(
        &mut self,
        sound: SoundHandle,
        options: SpatialOptions,
    ) -> Result<VoiceHandle, AudioError> {
        if !options.min_distance.is_finite()
            || !options.max_distance.is_finite()
            || options.min_distance < 0.0
            || options.max_distance <= options.min_distance
        {
            return Err(AudioError::InvalidParameter {
                name: "spatial_distances",
                value: f64::from(options.max_distance),
            });
        }

        let configured = self.prepare_sound_data(sound, options.play, StartTime::Immediate)?;
        let builder = SpatialTrackBuilder::new()
            .distances(SpatialTrackDistances {
                min_distance: options.min_distance,
                max_distance: options.max_distance,
            })
            .spatialization_strength(options.spatialization_strength.clamp(0.0, 1.0));

        let listener_id = self.listener.id();
        let pos = options.position.to_array();
        let mut spatial_track = match options.play.bus {
            AudioBus::Master => self
                .manager
                .add_spatial_sub_track(listener_id, pos, builder)?,
            AudioBus::Sfx => self
                .sfx_track
                .add_spatial_sub_track(listener_id, pos, builder)
                .map_err(|err| AudioError::ResourceLimit(err.to_string()))?,
            AudioBus::Music => self
                .music_track
                .add_spatial_sub_track(listener_id, pos, builder)
                .map_err(|err| AudioError::ResourceLimit(err.to_string()))?,
            AudioBus::Ui => self
                .ui_track
                .add_spatial_sub_track(listener_id, pos, builder)
                .map_err(|err| AudioError::ResourceLimit(err.to_string()))?,
        };

        let handle = spatial_track
            .play(configured)
            .map_err(|err| AudioError::PlaybackFailed(err.to_string()))?;

        Ok(self.voices.insert(VoiceEntry {
            handle,
            spatial_track: Some(spatial_track),
        })?)
    }

    /// Stops a playing voice with a fade-out duration.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidVoiceHandle`] if `voice` is stale or unknown.
    pub fn stop_voice(&mut self, voice: VoiceHandle, fade: Duration) -> Result<(), AudioError> {
        let entry = self
            .voices
            .get_mut(voice)
            .ok_or(AudioError::InvalidVoiceHandle)?;
        entry.handle.stop(linear_tween(fade));
        Ok(())
    }

    /// Pauses a playing voice with a fade-out duration.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidVoiceHandle`] if `voice` is stale or unknown.
    pub fn pause_voice(&mut self, voice: VoiceHandle, fade: Duration) -> Result<(), AudioError> {
        let entry = self
            .voices
            .get_mut(voice)
            .ok_or(AudioError::InvalidVoiceHandle)?;
        entry.handle.pause(linear_tween(fade));
        Ok(())
    }

    /// Resumes a paused voice with a fade-in duration.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidVoiceHandle`] if `voice` is stale or unknown.
    pub fn resume_voice(&mut self, voice: VoiceHandle, fade: Duration) -> Result<(), AudioError> {
        let entry = self
            .voices
            .get_mut(voice)
            .ok_or(AudioError::InvalidVoiceHandle)?;
        entry.handle.resume(linear_tween(fade));
        Ok(())
    }

    /// Smoothly changes a voice's linear volume gain over `fade`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidParameter`] if `volume` is negative or non-finite, or
    /// [`AudioError::InvalidVoiceHandle`] if `voice` is stale or unknown.
    pub fn set_voice_volume(
        &mut self,
        voice: VoiceHandle,
        volume: f32,
        fade: Duration,
    ) -> Result<(), AudioError> {
        validate_gain(volume)?;
        let entry = self
            .voices
            .get_mut(voice)
            .ok_or(AudioError::InvalidVoiceHandle)?;
        entry
            .handle
            .set_volume(linear_to_decibels(volume), linear_tween(fade));
        Ok(())
    }

    /// Smoothly changes a voice's playback rate over `fade`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidParameter`] if `rate` is non-positive or non-finite, or
    /// [`AudioError::InvalidVoiceHandle`] if `voice` is stale or unknown.
    pub fn set_voice_playback_rate(
        &mut self,
        voice: VoiceHandle,
        rate: f64,
        fade: Duration,
    ) -> Result<(), AudioError> {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(AudioError::InvalidParameter {
                name: "playback_rate",
                value: rate,
            });
        }
        let entry = self
            .voices
            .get_mut(voice)
            .ok_or(AudioError::InvalidVoiceHandle)?;
        entry.handle.set_playback_rate(rate, linear_tween(fade));
        Ok(())
    }

    /// Smoothly changes a voice's stereo panning (`-1.0..=1.0`) over `fade`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidVoiceHandle`] if `voice` is stale or unknown.
    pub fn set_voice_panning(
        &mut self,
        voice: VoiceHandle,
        panning: f32,
        fade: Duration,
    ) -> Result<(), AudioError> {
        let entry = self
            .voices
            .get_mut(voice)
            .ok_or(AudioError::InvalidVoiceHandle)?;
        entry
            .handle
            .set_panning(panning.clamp(-1.0, 1.0), linear_tween(fade));
        Ok(())
    }

    /// Updates the 3D world position of a spatial voice over `fade`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidVoiceHandle`] if `voice` is stale or unknown.
    pub fn set_voice_position(
        &mut self,
        voice: VoiceHandle,
        position: Vec3,
        fade: Duration,
    ) -> Result<(), AudioError> {
        let entry = self
            .voices
            .get_mut(voice)
            .ok_or(AudioError::InvalidVoiceHandle)?;
        if let Some(track) = entry.spatial_track.as_mut() {
            track.set_position(position.to_array(), linear_tween(fade));
        }
        Ok(())
    }

    /// Returns the current playback state of a voice.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidVoiceHandle`] if `voice` is stale or unknown.
    pub fn voice_state(&self, voice: VoiceHandle) -> Result<PlaybackState, AudioError> {
        let entry = self
            .voices
            .get(voice)
            .ok_or(AudioError::InvalidVoiceHandle)?;
        Ok(entry.handle.state().into())
    }

    /// Sets the linear volume gain of a mixer bus over `fade`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidParameter`] if `volume` is negative or non-finite.
    pub fn set_bus_volume(
        &mut self,
        bus: AudioBus,
        volume: f32,
        fade: Duration,
    ) -> Result<(), AudioError> {
        validate_gain(volume)?;
        let state = &mut self.bus_states[bus.index()];
        state.volume = volume;
        if !state.muted {
            self.apply_bus_gain(bus, linear_to_decibels(volume), fade);
        }
        Ok(())
    }

    /// Returns the configured linear volume gain of a mixer bus (independent of mute state).
    #[inline]
    #[must_use]
    pub fn bus_volume(&self, bus: AudioBus) -> f32 {
        self.bus_states[bus.index()].volume
    }

    /// Mutes or unmutes a mixer bus with a smooth fade.
    pub fn set_bus_muted(&mut self, bus: AudioBus, muted: bool, fade: Duration) {
        let state = &mut self.bus_states[bus.index()];
        state.muted = muted;
        let db = if muted {
            Decibels::SILENCE
        } else {
            linear_to_decibels(state.volume)
        };
        self.apply_bus_gain(bus, db, fade);
    }

    #[inline]
    #[must_use]
    pub fn is_bus_muted(&self, bus: AudioBus) -> bool {
        self.bus_states[bus.index()].muted
    }

    /// Pauses all voices playing on a sub-bus (`Sfx`, `Music`, or `Ui`).
    pub fn pause_bus(&mut self, bus: AudioBus, fade: Duration) {
        let tween = linear_tween(fade);
        match bus {
            AudioBus::Master => {
                self.sfx_track.pause(tween);
                self.music_track.pause(tween);
                self.ui_track.pause(tween);
            }
            AudioBus::Sfx => self.sfx_track.pause(tween),
            AudioBus::Music => self.music_track.pause(tween),
            AudioBus::Ui => self.ui_track.pause(tween),
        }
    }

    /// Resumes all voices playing on a sub-bus (`Sfx`, `Music`, or `Ui`).
    pub fn resume_bus(&mut self, bus: AudioBus, fade: Duration) {
        let tween = linear_tween(fade);
        match bus {
            AudioBus::Master => {
                self.sfx_track.resume(tween);
                self.music_track.resume(tween);
                self.ui_track.resume(tween);
            }
            AudioBus::Sfx => self.sfx_track.resume(tween),
            AudioBus::Music => self.music_track.resume(tween),
            AudioBus::Ui => self.ui_track.resume(tween),
        }
    }

    /// Updates the 3D spatial listener pose over `fade`.
    pub fn set_listener_transform(&mut self, position: Vec3, rotation: Quat, fade: Duration) {
        let tween = linear_tween(fade);
        let safe_rot = if rotation.length_squared() > 1e-10 {
            rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        self.listener.set_position(position.to_array(), tween);
        self.listener.set_orientation(safe_rot.to_array(), tween);
    }

    /// Creates a rhythm clock ticking at `bpm` beats per minute.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidParameter`] if `bpm` is not finite or `<= 0.0`, or
    /// [`AudioError::ResourceLimit`] if the clock limit is reached.
    pub fn create_clock(&mut self, bpm: f64) -> Result<AudioClock, AudioError> {
        if !bpm.is_finite() || bpm <= 0.0 {
            return Err(AudioError::InvalidParameter {
                name: "bpm",
                value: bpm,
            });
        }
        let handle = self.manager.add_clock(ClockSpeed::TicksPerMinute(bpm))?;
        Ok(AudioClock::new(handle, bpm))
    }

    fn prepare_sound_data(
        &self,
        sound: SoundHandle,
        options: PlayOptions,
        start_time: StartTime,
    ) -> Result<StaticSoundData, AudioError> {
        validate_gain(options.volume)?;
        if !options.playback_rate.is_finite() || options.playback_rate <= 0.0 {
            return Err(AudioError::InvalidParameter {
                name: "playback_rate",
                value: options.playback_rate,
            });
        }
        if !options.start_position_seconds.is_finite() || options.start_position_seconds < 0.0 {
            return Err(AudioError::InvalidParameter {
                name: "start_position_seconds",
                value: options.start_position_seconds,
            });
        }

        let entry = self
            .sounds
            .get(sound)
            .ok_or(AudioError::InvalidSoundHandle)?;
        let mut data = entry
            .data
            .start_time(start_time)
            .start_position(options.start_position_seconds)
            .volume(linear_to_decibels(options.volume))
            .playback_rate(options.playback_rate)
            .panning(options.panning.clamp(-1.0, 1.0));

        if options.looping {
            data = data.loop_region(..);
        }
        if !options.fade_in.is_zero() {
            data = data.fade_in_tween(linear_tween(options.fade_in));
        }

        Ok(data)
    }

    fn play_on_bus(
        &mut self,
        bus: AudioBus,
        data: StaticSoundData,
    ) -> Result<StaticSoundHandle, AudioError> {
        let result = match bus {
            AudioBus::Master => self.manager.main_track().play(data),
            AudioBus::Sfx => self.sfx_track.play(data),
            AudioBus::Music => self.music_track.play(data),
            AudioBus::Ui => self.ui_track.play(data),
        };
        result.map_err(|err| AudioError::PlaybackFailed(err.to_string()))
    }

    fn apply_bus_gain(&mut self, bus: AudioBus, db: Decibels, fade: Duration) {
        let tween = linear_tween(fade);
        match bus {
            AudioBus::Master => self.manager.main_track().set_volume(db, tween),
            AudioBus::Sfx => self.sfx_track.set_volume(db, tween),
            AudioBus::Music => self.music_track.set_volume(db, tween),
            AudioBus::Ui => self.ui_track.set_volume(db, tween),
        }
    }
}

fn validate_gain(volume: f32) -> Result<(), AudioError> {
    if !volume.is_finite() || volume < 0.0 {
        return Err(AudioError::InvalidParameter {
            name: "volume",
            value: f64::from(volume),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_wav_bytes(sample_rate: u32, frame_count: u32) -> Vec<u8> {
        let channels: u16 = 1;
        let bits_per_sample: u16 = 16;
        let byte_rate = sample_rate * u32::from(channels) * u32::from(bits_per_sample / 8);
        let block_align = channels * (bits_per_sample / 8);
        let data_size = frame_count * u32::from(block_align);
        let riff_size = 36 + data_size;

        let mut buf = Vec::with_capacity(44 + data_size as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_size.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&bits_per_sample.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_size.to_le_bytes());
        for _ in 0..frame_count {
            buf.extend_from_slice(&0i16.to_le_bytes());
        }
        buf
    }

    #[test]
    fn headless_init_and_bus_volume_and_mute_state() {
        let mut engine = AudioEngine::new_headless(Some(48_000)).unwrap();
        assert_eq!(engine.sample_rate(), Some(48_000));
        assert!((engine.bus_volume(AudioBus::Sfx) - 1.0).abs() < 1e-6);
        assert!(!engine.is_bus_muted(AudioBus::Sfx));

        engine
            .set_bus_volume(AudioBus::Music, 0.35, Duration::from_millis(50))
            .unwrap();
        assert!((engine.bus_volume(AudioBus::Music) - 0.35).abs() < 1e-6);

        engine.set_bus_muted(AudioBus::Music, true, Duration::ZERO);
        assert!(engine.is_bus_muted(AudioBus::Music));
        assert!((engine.bus_volume(AudioBus::Music) - 0.35).abs() < 1e-6);

        assert!(matches!(
            engine.set_bus_volume(AudioBus::Ui, -0.5, Duration::ZERO),
            Err(AudioError::InvalidParameter { name: "volume", .. })
        ));
    }

    #[test]
    fn stale_sound_and_voice_handles_are_rejected() {
        let mut engine = AudioEngine::new_headless(Some(1_000)).unwrap();
        let wav = tiny_wav_bytes(1_000, 16);
        let sound = engine.load_sound_from_bytes(&wav).unwrap();
        assert_eq!(engine.sound_count(), 1);

        let voice = engine.play(sound, PlayOptions::default()).unwrap();
        engine.unload_sound(sound).unwrap();
        assert_eq!(engine.sound_count(), 0);
        assert!(matches!(
            engine.play(sound, PlayOptions::default()),
            Err(AudioError::InvalidSoundHandle)
        ));

        engine.stop_voice(voice, Duration::ZERO).unwrap();
        for _ in 0..4 {
            engine.process_headless();
        }
        engine.update();
        assert_eq!(engine.active_voice_count(), 0);
        assert!(matches!(
            engine.voice_state(voice),
            Err(AudioError::InvalidVoiceHandle)
        ));
    }

    #[test]
    fn finished_one_shot_and_spatial_voices_are_reaped_on_update() {
        let mut engine = AudioEngine::new_headless(Some(1_000)).unwrap();
        let frames = [[0.25f32, 0.25f32]; 8];
        let sound = engine.load_sound_from_pcm(1_000, &frames).unwrap();

        let _v1 = engine.play(sound, PlayOptions::default()).unwrap();
        let _v2 = engine
            .play_spatial(
                sound,
                SpatialOptions {
                    position: Vec3::new(3.0, 0.0, -2.0),
                    ..SpatialOptions::default()
                },
            )
            .unwrap();
        assert_eq!(engine.active_voice_count(), 2);

        // Process enough mock buffers for an 8-frame sound at 1 kHz to finish.
        for _ in 0..8 {
            engine.process_headless();
        }
        engine.update();
        assert_eq!(engine.active_voice_count(), 0);
    }

    #[test]
    fn audio_clock_ticks_and_schedules_synced_playback() {
        let mut engine = AudioEngine::new_headless(Some(1_000)).unwrap();
        let mut clock = engine.create_clock(120.0).unwrap();
        assert!((clock.bpm() - 120.0).abs() < 1e-6);

        let frames = [[0.1f32, 0.1f32]; 16];
        let sound = engine.load_sound_from_pcm(1_000, &frames).unwrap();
        let voice = engine
            .play_synced(sound, PlayOptions::default(), &clock, 1)
            .unwrap();

        clock.start();
        for _ in 0..8 {
            engine.process_headless();
        }
        assert!(clock.is_ticking());
        assert!(engine.voice_state(voice).is_ok());

        clock.stop();
        assert_eq!(clock.ticks(), 0);
    }
}
