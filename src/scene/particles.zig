const std = @import("std");
const handle_mod = @import("../core/handle.zig");

pub const max_particles_limit: u32 = 16384;

pub const ParticleSystemTag = struct {};
pub const ParticleSystemId = handle_mod.Handle(ParticleSystemTag);

pub const ParticleShape = enum(u8) {
    circle = 0,
    star = 1,
    petal = 2,
    ring = 3,
    smoke = 4,
};

pub const GpuParticle = extern struct {
    pos_size: [4]f32,
    color: [4]f32,
    params: [4]f32, // x = rotation_rad, y = shape, z = softness, w = unused
};

comptime {
    std.debug.assert(@sizeOf(GpuParticle) == 48);
}

pub const EmitterConfig = struct {
    position: [3]f32 = .{ 0.0, 0.0, 0.0 },
    spread: [3]f32 = .{ 0.1, 0.1, 0.1 },
    velocity_min: [3]f32 = .{ -0.5, 1.0, -0.5 },
    velocity_max: [3]f32 = .{ 0.5, 2.5, 0.5 },
    gravity: [3]f32 = .{ 0.0, -4.0, 0.0 },
    drag: f32 = 0.2,
    size_start: f32 = 0.18,
    size_end: f32 = 0.02,
    color_start: [4]f32 = .{ 1.2, 0.85, 0.35, 1.0 },
    color_end: [4]f32 = .{ 1.0, 0.2, 0.05, 0.0 },
    life_min: f32 = 0.4,
    life_max: f32 = 1.2,
    shape: ParticleShape = .circle,
    rotation_min: f32 = 0.0,
    rotation_max: f32 = 0.0,
    spin_min: f32 = 0.0,
    spin_max: f32 = 0.0,
};

const Particle = struct {
    position: [3]f32,
    velocity: [3]f32,
    gravity: [3]f32,
    drag: f32,
    age: f32,
    lifetime: f32,
    size_start: f32,
    size_end: f32,
    color_start: [4]f32,
    color_end: [4]f32,
    rotation: f32,
    spin: f32,
    shape: ParticleShape,
};

/// Fixed-capacity CPU particle emitter packing 48-byte GPU instances via swap-remove.
pub const ParticleSystem = struct {
    gpa: std.mem.Allocator,
    particles: []Particle,
    gpu_data: []GpuParticle,
    count: u32 = 0,
    capacity: u32,
    additive: bool = true,
    visible: bool = true,
    rng: std.Random.DefaultPrng,

    pub fn init(gpa: std.mem.Allocator, capacity: u32, seed: u64) !ParticleSystem {
        const clamped = @min(@max(capacity, 1), max_particles_limit);
        const particles = try gpa.alloc(Particle, clamped);
        errdefer gpa.free(particles);
        const gpu_data = try gpa.alloc(GpuParticle, clamped);
        return .{
            .gpa = gpa,
            .particles = particles,
            .gpu_data = gpu_data,
            .capacity = clamped,
            .rng = std.Random.DefaultPrng.init(seed),
        };
    }

    pub fn deinit(self: *ParticleSystem) void {
        self.gpa.free(self.gpu_data);
        self.gpa.free(self.particles);
        self.* = undefined;
    }

    pub fn clear(self: *ParticleSystem) void {
        self.count = 0;
    }

    pub fn slice(self: *const ParticleSystem) []const GpuParticle {
        return self.gpu_data[0..self.count];
    }

    pub fn burst(self: *ParticleSystem, spawn_count: u32, cfg: EmitterConfig) void {
        const rand = self.rng.random();
        const available = self.capacity - self.count;
        const to_spawn = @min(spawn_count, available);
        for (0..to_spawn) |_| {
            const p: Particle = .{
                .position = .{
                    cfg.position[0] + (rand.float(f32) * 2.0 - 1.0) * cfg.spread[0],
                    cfg.position[1] + (rand.float(f32) * 2.0 - 1.0) * cfg.spread[1],
                    cfg.position[2] + (rand.float(f32) * 2.0 - 1.0) * cfg.spread[2],
                },
                .velocity = .{
                    lerp(cfg.velocity_min[0], cfg.velocity_max[0], rand.float(f32)),
                    lerp(cfg.velocity_min[1], cfg.velocity_max[1], rand.float(f32)),
                    lerp(cfg.velocity_min[2], cfg.velocity_max[2], rand.float(f32)),
                },
                .gravity = cfg.gravity,
                .drag = @max(cfg.drag, 0.0),
                .age = 0.0,
                .lifetime = @max(lerp(cfg.life_min, cfg.life_max, rand.float(f32)), 0.01),
                .size_start = @max(cfg.size_start, 0.001),
                .size_end = @max(cfg.size_end, 0.0),
                .color_start = cfg.color_start,
                .color_end = cfg.color_end,
                .rotation = lerp(cfg.rotation_min, cfg.rotation_max, rand.float(f32)),
                .spin = lerp(cfg.spin_min, cfg.spin_max, rand.float(f32)),
                .shape = cfg.shape,
            };
            self.particles[self.count] = p;
            self.gpu_data[self.count] = packParticle(p);
            self.count += 1;
        }
    }

    pub fn emitRate(
        self: *ParticleSystem,
        dt_seconds: f32,
        rate_per_sec: f32,
        accumulator: *f32,
        cfg: EmitterConfig,
    ) void {
        if (dt_seconds <= 0.0 or rate_per_sec <= 0.0) return;
        accumulator.* += dt_seconds * rate_per_sec;
        const max_cap: f32 = @floatFromInt(self.capacity);
        const whole: u32 = @intFromFloat(@min(accumulator.*, max_cap));
        if (whole > 0) {
            accumulator.* -= @as(f32, @floatFromInt(whole));
            self.burst(whole, cfg);
        }
    }

    pub fn step(self: *ParticleSystem, dt_seconds: f32) void {
        if (dt_seconds <= 0.0 or self.count == 0) return;
        const dt = @min(dt_seconds, 0.1);
        var i: u32 = 0;
        while (i < self.count) {
            const p = &self.particles[i];
            p.age += dt;
            if (p.age >= p.lifetime) {
                self.count -= 1;
                if (i < self.count) {
                    self.particles[i] = self.particles[self.count];
                }
                continue;
            }
            // Exponential damping keeps drag frame-rate independent.
            const damp = @exp(-p.drag * dt);
            for (0..3) |axis| {
                p.velocity[axis] = (p.velocity[axis] + p.gravity[axis] * dt) * damp;
                p.position[axis] += p.velocity[axis] * dt;
            }
            p.rotation += p.spin * dt;
            self.gpu_data[i] = packParticle(p.*);
            i += 1;
        }
    }
};

/// Generational pool managing multiple independent ParticleSystems.
pub const ParticlePool = struct {
    gpa: std.mem.Allocator,
    pool: handle_mod.Pool(ParticleSystem, ParticleSystemTag) = .empty,

    pub fn init(gpa: std.mem.Allocator) ParticlePool {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *ParticlePool) void {
        var it = self.pool.iterator();
        while (it.next()) |entry| {
            entry.value.deinit();
        }
        self.pool.deinit(self.gpa);
        self.* = undefined;
    }

    pub fn create(
        self: *ParticlePool,
        capacity: u32,
        seed: u64,
        additive: bool,
    ) !ParticleSystemId {
        var sys = try ParticleSystem.init(self.gpa, capacity, seed);
        errdefer sys.deinit();
        sys.additive = additive;
        return try self.pool.insert(self.gpa, sys);
    }

    pub fn destroy(self: *ParticlePool, id: ParticleSystemId) bool {
        var removed = self.pool.remove(self.gpa, id) orelse return false;
        removed.deinit();
        return true;
    }

    pub fn get(self: *ParticlePool, id: ParticleSystemId) ?*ParticleSystem {
        return self.pool.get(id);
    }

    pub fn getConst(self: *const ParticlePool, id: ParticleSystemId) ?*const ParticleSystem {
        return self.pool.getConst(id);
    }

    pub fn stepAll(self: *ParticlePool, dt_seconds: f32) void {
        var it = self.pool.iterator();
        while (it.next()) |entry| {
            entry.value.step(dt_seconds);
        }
    }

    pub fn count(self: *const ParticlePool) u32 {
        return self.pool.count();
    }
};

fn packParticle(p: Particle) GpuParticle {
    const t = std.math.clamp(p.age / p.lifetime, 0.0, 1.0);
    return .{
        .pos_size = .{
            p.position[0],
            p.position[1],
            p.position[2],
            lerp(p.size_start, p.size_end, t),
        },
        .color = .{
            lerp(p.color_start[0], p.color_end[0], t),
            lerp(p.color_start[1], p.color_end[1], t),
            lerp(p.color_start[2], p.color_end[2], t),
            lerp(p.color_start[3], p.color_end[3], t),
        },
        .params = .{
            p.rotation,
            @floatFromInt(@backingInt(p.shape)),
            0.0,
            0.0,
        },
    };
}

fn lerp(a: f32, b: f32, t: f32) f32 {
    return a + (b - a) * t;
}

test "particle system burst, integration, and swap-remove expiration" {
    var ps = try ParticleSystem.init(std.testing.allocator, 16, 12345);
    defer ps.deinit();

    ps.burst(10, .{
        .position = .{ 0.0, 1.0, 0.0 },
        .spread = .{ 0.0, 0.0, 0.0 },
        .velocity_min = .{ 0.0, 0.0, 0.0 },
        .velocity_max = .{ 0.0, 0.0, 0.0 },
        .gravity = .{ 0.0, -10.0, 0.0 },
        .drag = 0.0,
        .life_min = 0.5,
        .life_max = 0.5,
    });
    try std.testing.expectEqual(@as(u32, 10), ps.count);

    // Capacity upper bound is respected.
    ps.burst(100, .{ .life_min = 0.5, .life_max = 0.5 });
    try std.testing.expectEqual(@as(u32, 16), ps.count);

    ps.step(0.1);
    try std.testing.expect(ps.slice()[0].pos_size[1] < 1.0);

    for (0..6) |_| {
        ps.step(0.1);
    }
    try std.testing.expectEqual(@as(u32, 0), ps.count);
}

test "particle drag is frame-rate independent" {
    var coarse = try ParticleSystem.init(std.testing.allocator, 4, 1);
    defer coarse.deinit();
    var fine = try ParticleSystem.init(std.testing.allocator, 4, 1);
    defer fine.deinit();

    const cfg: EmitterConfig = .{
        .position = .{ 0.0, 0.0, 0.0 },
        .spread = .{ 0.0, 0.0, 0.0 },
        .velocity_min = .{ 10.0, 0.0, 0.0 },
        .velocity_max = .{ 10.0, 0.0, 0.0 },
        .gravity = .{ 0.0, 0.0, 0.0 },
        .drag = 2.0,
        .life_min = 2.0,
        .life_max = 2.0,
    };
    coarse.burst(1, cfg);
    fine.burst(1, cfg);

    coarse.step(0.1);
    for (0..10) |_| {
        fine.step(0.01);
    }

    try std.testing.expectApproxEqAbs(
        coarse.particles[0].velocity[0],
        fine.particles[0].velocity[0],
        1e-4,
    );
}

test "particle pool manages multiple independent systems" {
    var pool = ParticlePool.init(std.testing.allocator);
    defer pool.deinit();

    const sparks = try pool.create(32, 10, true);
    const smoke = try pool.create(32, 20, false);
    try std.testing.expectEqual(@as(u32, 2), pool.count());

    pool.get(sparks).?.burst(4, .{ .shape = .star, .life_min = 0.5, .life_max = 0.5 });
    pool.get(smoke).?.burst(6, .{ .shape = .smoke, .life_min = 1.0, .life_max = 1.0 });

    pool.stepAll(0.1);
    try std.testing.expectEqual(@as(u32, 4), pool.getConst(sparks).?.count);
    try std.testing.expectEqual(@as(u32, 6), pool.getConst(smoke).?.count);
    try std.testing.expect(pool.getConst(sparks).?.additive);
    try std.testing.expect(!pool.getConst(smoke).?.additive);

    try std.testing.expect(pool.destroy(sparks));
    try std.testing.expectEqual(@as(?*const ParticleSystem, null), pool.getConst(sparks));
    try std.testing.expectEqual(@as(u32, 1), pool.count());
}
