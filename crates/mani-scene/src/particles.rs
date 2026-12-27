use std::f32::consts::{PI, TAU};
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use mani_core::LinearColor;

const DEFAULT_SEED: NonZeroU64 = match NonZeroU64::new(0x9E37_79B9_7F4A_7C15) {
    Some(seed) => seed,
    None => NonZeroU64::MIN,
};
const F32_UNIT_SCALE: f32 = 1.0 / 16_777_216.0;

/// Deterministic xorshift64* PRNG with a non-zero state invariant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rng {
    state: NonZeroU64,
}

impl Default for Rng {
    fn default() -> Self {
        Self {
            state: DEFAULT_SEED,
        }
    }
}

impl Rng {
    /// Creates an RNG from `seed`, substituting a non-zero default when `seed == 0`.
    pub const fn new(seed: u64) -> Self {
        let state = match NonZeroU64::new(seed) {
            Some(nz) => nz,
            None => DEFAULT_SEED,
        };
        Self { state }
    }

    #[inline]
    pub const fn state(&self) -> u64 {
        self.state.get()
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state.get();
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        // Xorshift64 is a bijection on non-zero u64; fallback keeps the type invariant without unwrap.
        self.state = NonZeroU64::new(x).unwrap_or(DEFAULT_SEED);
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Returns a uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let top24 = u32::try_from(self.next_u64() >> 40).unwrap_or(0);
        (top24 as f32) * F32_UNIT_SCALE
    }

    #[inline]
    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }

    /// Samples a uniform unit vector on the sphere in constant time.
    pub fn unit_sphere(&mut self) -> Vec3 {
        let z = self.range_f32(-1.0, 1.0);
        let theta = self.range_f32(0.0, TAU);
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * theta.cos(), r * theta.sin(), z)
    }
}

/// GPU-ready particle instance matching std430 / vertex-instance layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuParticle {
    pub position: [f32; 3],
    pub size: f32,
    pub color: LinearColor,
}

const _: () = assert!(size_of::<GpuParticle>() == 32);

#[derive(Debug, Clone, Copy)]
struct Particle {
    position: Vec3,
    velocity: Vec3,
    age: f32,
    inv_lifetime: f32,
}

const _: () = assert!(size_of::<Particle>() == 32);

/// Emitter configuration for a [`ParticleSystem`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParticleConfig {
    pub origin: Vec3,
    pub emit_rate: f32,
    pub lifetime_min: f32,
    pub lifetime_max: f32,
    pub speed_min: f32,
    pub speed_max: f32,
    pub size_start: f32,
    pub size_end: f32,
    pub color_start: LinearColor,
    pub color_end: LinearColor,
    pub gravity: Vec3,
    /// Per-second exponential drag coefficient (`>= 0.0`).
    pub drag: f32,
    pub spread_direction: Vec3,
    /// Half-angle of emission cone in radians (`PI` emits over the full sphere).
    pub spread_angle_radians: f32,
}

impl Default for ParticleConfig {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            emit_rate: 32.0,
            lifetime_min: 0.5,
            lifetime_max: 1.5,
            speed_min: 1.0,
            speed_max: 3.0,
            size_start: 0.2,
            size_end: 0.0,
            color_start: LinearColor::WHITE,
            color_end: LinearColor::TRANSPARENT,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            drag: 0.0,
            spread_direction: Vec3::Y,
            spread_angle_radians: PI,
        }
    }
}

/// Pre-allocated particle storage and GPU instance scratch buffer.
#[derive(Debug)]
pub struct ParticlePool {
    particles: Vec<Particle>,
    gpu_buffer: Vec<GpuParticle>,
    capacity: usize,
}

impl ParticlePool {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            particles: Vec::with_capacity(capacity),
            gpu_buffer: Vec::with_capacity(capacity),
            capacity,
        }
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.particles.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.particles.is_empty()
    }

    #[inline]
    pub fn gpu_particles(&self) -> &[GpuParticle] {
        &self.gpu_buffer
    }

    pub fn clear(&mut self) {
        self.particles.clear();
        self.gpu_buffer.clear();
    }

    fn push(&mut self, particle: Particle, gpu_particle: GpuParticle) -> bool {
        if self.particles.len() >= self.capacity {
            return false;
        }
        self.particles.push(particle);
        self.gpu_buffer.push(gpu_particle);
        true
    }
}

/// CPU-simulated particle system with internal emission accumulator and exponential drag.
#[derive(Debug)]
pub struct ParticleSystem {
    pub config: ParticleConfig,
    pool: ParticlePool,
    rng: Rng,
    emit_accumulator: f32,
    emitting: bool,
}

impl ParticleSystem {
    pub fn new(capacity: usize, config: ParticleConfig, seed: u64) -> Self {
        Self {
            config,
            pool: ParticlePool::with_capacity(capacity),
            rng: Rng::new(seed),
            emit_accumulator: 0.0,
            emitting: true,
        }
    }

    #[inline]
    pub const fn is_emitting(&self) -> bool {
        self.emitting
    }

    #[inline]
    pub fn set_emitting(&mut self, emitting: bool) {
        self.emitting = emitting;
    }

    #[inline]
    pub const fn pool(&self) -> &ParticlePool {
        &self.pool
    }

    #[inline]
    pub fn gpu_particles(&self) -> &[GpuParticle] {
        self.pool.gpu_particles()
    }

    #[inline]
    pub fn alive_count(&self) -> usize {
        self.pool.len()
    }

    pub fn clear(&mut self) {
        self.pool.clear();
        self.emit_accumulator = 0.0;
    }

    /// Immediately emits up to `count` particles without waiting for the emission accumulator.
    pub fn burst(&mut self, count: usize) {
        let remaining = self.pool.capacity().saturating_sub(self.pool.len());
        let to_spawn = count.min(remaining);
        let size_start = self.config.size_start;
        let color_start = self.config.color_start;
        for _ in 0..to_spawn {
            let particle = self.sample_particle();
            let gpu_particle = GpuParticle {
                position: particle.position.to_array(),
                size: size_start,
                color: color_start,
            };
            self.pool.push(particle, gpu_particle);
        }
    }

    /// Advances simulation by `dt` seconds using frame-rate-independent exponential drag.
    pub fn update(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }

        let drag = self.config.drag.max(0.0);
        let damping = (-drag * dt).exp();
        let gravity_delta = self.config.gravity * dt;
        let size_start = self.config.size_start;
        let size_delta = self.config.size_end - size_start;
        let color_start = self.config.color_start;
        let color_end = self.config.color_end;

        self.pool.gpu_buffer.clear();
        let mut i = 0;
        while i < self.pool.particles.len() {
            let p = &mut self.pool.particles[i];
            p.age += dt;
            let t = p.age * p.inv_lifetime;
            if t >= 1.0 {
                self.pool.particles.swap_remove(i);
            } else {
                p.velocity += gravity_delta;
                p.velocity *= damping;
                p.position += p.velocity * dt;
                self.pool.gpu_buffer.push(GpuParticle {
                    position: p.position.to_array(),
                    size: size_start + size_delta * t,
                    color: color_start.lerp(color_end, t),
                });
                i += 1;
            }
        }

        if self.emitting && self.config.emit_rate > 0.0 {
            self.emit_accumulator += self.config.emit_rate * dt;
            let remaining = self.pool.capacity().saturating_sub(self.pool.len());
            let mut spawned = 0;
            while self.emit_accumulator >= 1.0 && spawned < remaining {
                self.emit_accumulator -= 1.0;
                let particle = self.sample_particle();
                let gpu_particle = GpuParticle {
                    position: particle.position.to_array(),
                    size: size_start,
                    color: color_start,
                };
                self.pool.push(particle, gpu_particle);
                spawned += 1;
            }
            if self.pool.len() >= self.pool.capacity() {
                self.emit_accumulator = self.emit_accumulator.fract();
            }
        }
    }

    fn sample_particle(&mut self) -> Particle {
        let life_min = self.config.lifetime_min.max(1e-4);
        let life_max = self.config.lifetime_max.max(life_min);
        let lifetime = self.rng.range_f32(life_min, life_max);

        let speed_min = self.config.speed_min.max(0.0);
        let speed_max = self.config.speed_max.max(speed_min);
        let speed = self.rng.range_f32(speed_min, speed_max);

        let direction = self.sample_direction();
        Particle {
            position: self.config.origin,
            velocity: direction * speed,
            age: 0.0,
            inv_lifetime: 1.0 / lifetime,
        }
    }

    fn sample_direction(&mut self) -> Vec3 {
        let angle = self.config.spread_angle_radians.clamp(0.0, PI);
        if angle >= PI - 1e-4 {
            return self.rng.unit_sphere();
        }

        let axis = if self.config.spread_direction.length_squared() > 1e-10 {
            self.config.spread_direction.normalize()
        } else {
            Vec3::Y
        };
        if angle <= 1e-4 {
            return axis;
        }

        let cos_max = angle.cos();
        let cos_theta = self.rng.range_f32(cos_max, 1.0);
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let phi = self.rng.range_f32(0.0, TAU);

        let helper = if axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let tangent = axis.cross(helper).normalize();
        let bitangent = axis.cross(tangent);

        (tangent * (sin_theta * phi.cos()) + bitangent * (sin_theta * phi.sin()) + axis * cos_theta)
            .normalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_never_traps_at_zero_seed_or_state() {
        let mut rng = Rng::new(0);
        assert_ne!(rng.state(), 0);

        let mut prev = rng.next_u64();
        let mut changed = false;
        for _ in 0..128 {
            assert_ne!(rng.state(), 0);
            let next = rng.next_u64();
            if next != prev {
                changed = true;
            }
            prev = next;

            let f = rng.next_f32();
            assert!((0.0..1.0).contains(&f));
        }
        assert!(changed);
    }

    #[test]
    fn exponential_drag_is_frame_rate_independent() {
        let config = ParticleConfig {
            emit_rate: 0.0,
            lifetime_min: 10.0,
            lifetime_max: 10.0,
            speed_min: 10.0,
            speed_max: 10.0,
            gravity: Vec3::ZERO,
            drag: 2.0,
            spread_direction: Vec3::X,
            spread_angle_radians: 0.0,
            ..ParticleConfig::default()
        };

        let mut single_step = ParticleSystem::new(4, config, 42);
        let mut multi_step = ParticleSystem::new(4, config, 42);
        single_step.burst(1);
        multi_step.burst(1);

        single_step.update(1.0);
        for _ in 0..10 {
            multi_step.update(0.1);
        }

        let v_single = single_step.pool.particles[0].velocity.x;
        let v_multi = multi_step.pool.particles[0].velocity.x;
        let expected = 10.0 * (-2.0_f32).exp();
        assert!((v_single - expected).abs() < 1e-4);
        assert!((v_multi - expected).abs() < 1e-4);
    }

    #[test]
    fn internal_accumulator_emits_across_small_steps_and_respects_capacity() {
        let config = ParticleConfig {
            emit_rate: 10.0,
            lifetime_min: 5.0,
            lifetime_max: 5.0,
            ..ParticleConfig::default()
        };
        let mut system = ParticleSystem::new(3, config, 7);

        // 0.05s * 10/s = 0.5 per step -> 1 particle every 2 steps.
        system.update(0.05);
        assert_eq!(system.alive_count(), 0);
        system.update(0.05);
        assert_eq!(system.alive_count(), 1);

        for _ in 0..20 {
            system.update(0.05);
        }
        assert_eq!(system.alive_count(), 3);
        assert_eq!(system.gpu_particles().len(), 3);
    }
}
