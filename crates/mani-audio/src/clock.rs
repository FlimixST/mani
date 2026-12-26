use std::time::Duration;

use kira::clock::{ClockHandle, ClockSpeed, ClockTime};

use crate::error::AudioError;
use crate::types::linear_tween;

/// Musical or rhythmic clock for sample-accurate synced playback.
#[derive(Debug)]
pub struct AudioClock {
    handle: ClockHandle,
    bpm: f64,
}

impl AudioClock {
    pub(crate) fn new(handle: ClockHandle, bpm: f64) -> Self {
        Self { handle, bpm }
    }

    #[inline]
    #[must_use]
    pub fn bpm(&self) -> f64 {
        self.bpm
    }

    /// Updates the clock tempo in beats per minute with an optional transition fade.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidParameter`] when `bpm` is not finite or `<= 0.0`.
    pub fn set_bpm(&mut self, bpm: f64, fade: Duration) -> Result<(), AudioError> {
        if !bpm.is_finite() || bpm <= 0.0 {
            return Err(AudioError::InvalidParameter {
                name: "bpm",
                value: bpm,
            });
        }
        self.bpm = bpm;
        self.handle
            .set_speed(ClockSpeed::TicksPerMinute(bpm), linear_tween(fade));
        Ok(())
    }

    /// Starts or resumes ticking.
    pub fn start(&mut self) {
        self.handle.start();
    }

    /// Pauses ticking at the current beat position.
    pub fn pause(&mut self) {
        self.handle.pause();
    }

    /// Stops ticking and resets the beat counter to zero.
    pub fn stop(&mut self) {
        self.handle.stop();
    }

    #[inline]
    #[must_use]
    pub fn is_ticking(&self) -> bool {
        self.handle.ticking()
    }

    /// Whole beat ticks elapsed since the clock was started or reset.
    #[inline]
    #[must_use]
    pub fn ticks(&self) -> u64 {
        self.handle.time().ticks
    }

    /// Fractional progress within the current beat (`0.0..1.0`).
    #[inline]
    #[must_use]
    pub fn fraction(&self) -> f64 {
        self.handle.time().fraction
    }

    #[inline]
    pub(crate) fn clock_time(&self) -> ClockTime {
        self.handle.time()
    }
}
