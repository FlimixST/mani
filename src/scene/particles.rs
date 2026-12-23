use bytemuck::{Pod, Zeroable};

use crate::core::handle::{Handle, Pool};

pub const MAX_PARTICLES_LIMIT: u32 = 16384;

pub struct ParticleSystemTag;
pub type ParticleSystemId = Handle<ParticleSystemTag>;

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ParticleShape {
    #[default]
    Circle = 0,
    Star = 1,
    Petal = 2,
    Ring = 3,
    Smoke = 4,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuParticle {
    pub pos_size: [f32; 4],
    pub color: [f32; 4],
    /// x = rotation_rad, y = shape, z = softness, w = unused
    pub params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuParticle>() == 48);

#[derive(Copy, Clone, Debug)]
pub struct EmitterConfig {
    pub position: [f32; 3],
    pub spread: [f32; 3],
    pub velocity_min: [f32; 3],
    pub velocity_max: [f32; 3],
    pub gravity: [f32; 3],
    pub drag: f32,
    pub size_start: f32,
    pub size_end: f32,
    pub color_start: [f32; 4],
    pub color_end: [f32; 4],
    pub life_min: f32,
    pub life_max: f32,
    pub shape: ParticleShape,
    pub rotation_min: f32,
    pub rotation_max: f32,
    pub spin_min: f32,
    pub spin_max: f32,
}

impl Default for EmitterConfig {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            spread: [0.1, 0.1, 0.1],
            velocity_min: [-0.5, 1.0, -0.5],
            velocity_max: [0.5, 2.5, 0.5],
            gravity: [0.0, -4.0, 0.0],
            drag: 0.2,
            size_start: 0.18,
            size_end: 0.02,
            color_start: [1.2, 0.85, 0.35, 1.0],
            color_end: [1.0, 0.2, 0.05, 0.0],
            life_min: 0.4,
            life_max: 1.2,
            shape: ParticleShape::Circle,
            rotation_min: 0.0,
            rotation_max: 0.0,
            spin_min: 0.0,
            spin_max: 0.0,
        }
    }
}

#[derive(Copy, Clone)]
struct Particle {
    position: [f32; 3],
    velocity: [f32; 3],
    gravity: [f32; 3],
    drag: f32,
    age: f32,
    lifetime: f32,
    size_start: f32,
    size_end: f32,
    color_start: [f32; 4],
    color_end: [f32; 4],
    rotation: f32,
    spin: f32,
    shape: ParticleShape,
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

/// Fixed-capacity CPU particle emitter packing 48-byte GPU instances via swap-remove.
pub struct ParticleSystem {
    particles: Vec<Particle>,
    gpu_data: Vec<GpuParticle>,
    capacity: u32,
    pub additive: bool,
    pub visible: bool,
    rng: Rng,
}

impl ParticleSystem {
    pub fn new(capacity: u32, seed: u64) -> Self {
        let clamped = capacity.clamp(1, MAX_PARTICLES_LIMIT);
        Self {
            particles: Vec::with_capacity(clamped as usize),
            gpu_data: Vec::with_capacity(clamped as usize),
            capacity: clamped,
            additive: true,
            visible: true,
            rng: Rng::new(seed),
        }
    }

    pub fn clear(&mut self) {
        self.particles.clear();
        self.gpu_data.clear();
    }

    pub fn count(&self) -> u32 {
        self.particles.len() as u32
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn slice(&self) -> &[GpuParticle] {
        &self.gpu_data
    }

    pub fn burst(&mut self, spawn_count: u32, cfg: EmitterConfig) {
        let available = self.capacity.saturating_sub(self.count());
        let to_spawn = spawn_count.min(available);
        for _ in 0..to_spawn {
            let p = Particle {
                position: [
                    cfg.position[0] + (self.rng.next_f32() * 2.0 - 1.0) * cfg.spread[0],
                    cfg.position[1] + (self.rng.next_f32() * 2.0 - 1.0) * cfg.spread[1],
                    cfg.position[2] + (self.rng.next_f32() * 2.0 - 1.0) * cfg.spread[2],
                ],
                velocity: [
                    lerp(cfg.velocity_min[0], cfg.velocity_max[0], self.rng.next_f32()),
                    lerp(cfg.velocity_min[1], cfg.velocity_max[1], self.rng.next_f32()),
                    lerp(cfg.velocity_min[2], cfg.velocity_max[2], self.rng.next_f32()),
                ],
                gravity: cfg.gravity,
                drag: cfg.drag.max(0.0),
                age: 0.0,
                lifetime: lerp(cfg.life_min, cfg.life_max, self.rng.next_f32()).max(0.01),
                size_start: cfg.size_start.max(0.001),
                size_end: cfg.size_end.max(0.0),
                color_start: cfg.color_start,
                color_end: cfg.color_end,
                rotation: lerp(cfg.rotation_min, cfg.rotation_max, self.rng.next_f32()),
                spin: lerp(cfg.spin_min, cfg.spin_max, self.rng.next_f32()),
                shape: cfg.shape,
            };
            self.gpu_data.push(pack_particle(p));
            self.particles.push(p);
        }
    }

    pub fn emit_rate(
        &mut self,
        dt_seconds: f32,
        rate_per_sec: f32,
        accumulator: &mut f32,
        cfg: EmitterConfig,
    ) {
        if dt_seconds <= 0.0 || rate_per_sec <= 0.0 {
            return;
        }
        *accumulator += dt_seconds * rate_per_sec;
        let whole = (*accumulator).min(self.capacity as f32) as u32;
        if whole > 0 {
            *accumulator -= whole as f32;
            self.burst(whole, cfg);
        }
    }

    pub fn step(&mut self, dt_seconds: f32) {
        if dt_seconds <= 0.0 || self.particles.is_empty() {
            return;
        }
        let dt = dt_seconds.min(0.1);
        let mut i = 0;
        while i < self.particles.len() {
            let p = &mut self.particles[i];
            p.age += dt;
            if p.age >= p.lifetime {
                self.particles.swap_remove(i);
                self.gpu_data.swap_remove(i);
                continue;
            }
            // Exponential damping keeps drag frame-rate independent.
            let damp = (-p.drag * dt).exp();
            for axis in 0..3 {
                p.velocity[axis] = (p.velocity[axis] + p.gravity[axis] * dt) * damp;
                p.position[axis] += p.velocity[axis] * dt;
            }
            p.rotation += p.spin * dt;
            self.gpu_data[i] = pack_particle(*p);
            i += 1;
        }
    }
}

/// Generational pool managing multiple independent ParticleSystems.
#[derive(Default)]
pub struct ParticlePool {
    pool: Pool<ParticleSystem, ParticleSystemTag>,
}

impl ParticlePool {
    pub fn new() -> Self {
        Self { pool: Pool::new() }
    }

    pub fn create(&mut self, capacity: u32, seed: u64, additive: bool) -> ParticleSystemId {
        let mut sys = ParticleSystem::new(capacity, seed);
        sys.additive = additive;
        self.pool.insert(sys)
    }

    pub fn destroy(&mut self, id: ParticleSystemId) -> bool {
        self.pool.remove(id).is_some()
    }

    pub fn get(&self, id: ParticleSystemId) -> Option<&ParticleSystem> {
        self.pool.get(id)
    }

    pub fn get_mut(&mut self, id: ParticleSystemId) -> Option<&mut ParticleSystem> {
        self.pool.get_mut(id)
    }

    pub fn step_all(&mut self, dt_seconds: f32) {
        for (_, sys) in self.pool.iter_mut() {
            sys.step(dt_seconds);
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (ParticleSystemId, &ParticleSystem)> {
        self.pool.iter()
    }

    pub fn count(&self) -> u32 {
        self.pool.len()
    }
}

fn pack_particle(p: Particle) -> GpuParticle {
    let t = (p.age / p.lifetime).clamp(0.0, 1.0);
    GpuParticle {
        pos_size: [
            p.position[0],
            p.position[1],
            p.position[2],
            lerp(p.size_start, p.size_end, t),
        ],
        color: [
            lerp(p.color_start[0], p.color_end[0], t),
            lerp(p.color_start[1], p.color_end[1], t),
            lerp(p.color_start[2], p.color_end[2], t),
            lerp(p.color_start[3], p.color_end[3], t),
        ],
        params: [p.rotation, f32::from(p.shape as u8), 0.0, 0.0],
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particle_system_burst_integration_and_expiration() {
        let mut ps = ParticleSystem::new(16, 12345);
        ps.burst(
            10,
            EmitterConfig {
                position: [0.0, 1.0, 0.0],
                spread: [0.0, 0.0, 0.0],
                velocity_min: [0.0, 0.0, 0.0],
                velocity_max: [0.0, 0.0, 0.0],
                gravity: [0.0, -10.0, 0.0],
                drag: 0.0,
                life_min: 0.5,
                life_max: 0.5,
                ..Default::default()
            },
        );
        assert_eq!(ps.count(), 10);

        ps.burst(
            100,
            EmitterConfig {
                life_min: 0.5,
                life_max: 0.5,
                ..Default::default()
            },
        );
        assert_eq!(ps.count(), 16);

        ps.step(0.1);
        assert!(ps.slice()[0].pos_size[1] < 1.0);

        for _ in 0..6 {
            ps.step(0.1);
        }
        assert_eq!(ps.count(), 0);
    }

    #[test]
    fn particle_drag_is_frame_rate_independent() {
        let mut coarse = ParticleSystem::new(4, 1);
        let mut fine = ParticleSystem::new(4, 1);
        let cfg = EmitterConfig {
            position: [0.0; 3],
            spread: [0.0; 3],
            velocity_min: [10.0, 0.0, 0.0],
            velocity_max: [10.0, 0.0, 0.0],
            gravity: [0.0; 3],
            drag: 2.0,
            life_min: 2.0,
            life_max: 2.0,
            ..Default::default()
        };
        coarse.burst(1, cfg);
        fine.burst(1, cfg);

        coarse.step(0.1);
        for _ in 0..10 {
            fine.step(0.01);
        }
        assert!((coarse.particles[0].velocity[0] - fine.particles[0].velocity[0]).abs() < 1e-4);
    }

    #[test]
    fn particle_pool_manages_multiple_systems() {
        let mut pool = ParticlePool::new();
        let sparks = pool.create(32, 10, true);
        let smoke = pool.create(32, 20, false);
        assert_eq!(pool.count(), 2);

        pool.get_mut(sparks).unwrap().burst(
            4,
            EmitterConfig {
                shape: ParticleShape::Star,
                life_min: 0.5,
                life_max: 0.5,
                ..Default::default()
            },
        );
        pool.get_mut(smoke).unwrap().burst(
            6,
            EmitterConfig {
                shape: ParticleShape::Smoke,
                life_min: 1.0,
                life_max: 1.0,
                ..Default::default()
            },
        );

        pool.step_all(0.1);
        assert_eq!(pool.get(sparks).unwrap().count(), 4);
        assert_eq!(pool.get(smoke).unwrap().count(), 6);
        assert!(pool.get(sparks).unwrap().additive);
        assert!(!pool.get(smoke).unwrap().additive);

        assert!(pool.destroy(sparks));
        assert!(pool.get(sparks).is_none());
        assert_eq!(pool.count(), 1);
    }
}
