const std = @import("std");
const zmath = @import("zmath");
const zbullet = @import("zbullet");
const zmmd = @import("zmmd");
const pmx = zmmd.pmx;
const Skeleton = @import("../anim/skeleton.zig").Skeleton;

// Bullet runs in raw left-handed PMX units (scale 1.0, gravity -98, 120 Hz);
// invZ converts only at the right-handed skeleton boundary.
const meters_to_mmd: f32 = 1.0 / zmmd.mmd_to_meters;
const mmd_to_meters: f32 = zmmd.mmd_to_meters;
const max_step_dt_seconds: f32 = 1.0 / 30.0;
const fixed_step_seconds: f32 = 1.0 / 120.0;
const invalid_body_index: u32 = std.math.maxInt(u32);

pub const Options = struct {
    enable_ground: bool = true,
};

pub const BodyEntry = struct {
    bone_index: i32,
    mode: pmx.RigidBodyMode,
    bone_to_body_rh: zmath.Mat,
    body_to_bone_rh: zmath.Mat,
    shape: zbullet.Shape,
    body: zbullet.Body,
};

pub const MmdPhysicsWorld = struct {
    gpa: std.mem.Allocator,
    world: ?zbullet.World = null,
    has_ground: bool = false,
    bodies: []BodyEntry = &.{},
    springs: []?*anyopaque = &.{},
    bone_parents: []i32 = &.{},
    bone_topo_order: []usize = &.{},
    bone_body_index: []u32 = &.{},
    driven: []bool = &.{},
    dirty: []bool = &.{},
    pre_world: []zmath.Mat = &.{},
    physics_mats: []zmath.Mat = &.{},
    initialized_pose: bool = false,

    pub fn initFromPmx(
        gpa: std.mem.Allocator,
        model: *const pmx.PmxModel,
        options: Options,
    ) !MmdPhysicsWorld {
        if (model.rigid_bodies.len == 0) {
            return .{ .gpa = gpa };
        }

        const world = zbullet.initWorld();
        var has_ground = false;
        errdefer {
            if (has_ground) world.removeMmdGround();
            world.deinit();
        }
        world.setGravity(&.{ 0.0, -98.0, 0.0 });
        if (options.enable_ground) {
            world.addMmdGround();
            has_ground = true;
        }

        const bodies = try gpa.alloc(BodyEntry, model.rigid_bodies.len);
        var created_bodies: usize = 0;
        errdefer {
            for (bodies[0..created_bodies]) |entry| {
                world.removeBody(entry.body);
                entry.body.deinit();
                entry.shape.deinit();
            }
            gpa.free(bodies);
        }

        const bone_count = model.bones.len;
        const bone_parents = try gpa.alloc(i32, bone_count);
        errdefer gpa.free(bone_parents);
        for (model.bones, 0..) |bone, i| {
            bone_parents[i] = bone.parent_index;
        }

        const bone_topo_order = try buildTopoOrder(gpa, bone_parents);
        errdefer gpa.free(bone_topo_order);

        const bone_body_index = try gpa.alloc(u32, bone_count);
        errdefer gpa.free(bone_body_index);
        @memset(bone_body_index, invalid_body_index);

        const driven = try gpa.alloc(bool, bone_count);
        errdefer gpa.free(driven);
        @memset(driven, false);

        const dirty = try gpa.alloc(bool, bone_count);
        errdefer gpa.free(dirty);
        @memset(dirty, false);

        const pre_world = try gpa.alloc(zmath.Mat, bone_count);
        errdefer gpa.free(pre_world);

        const physics_mats = try gpa.alloc(zmath.Mat, bone_count);
        errdefer gpa.free(physics_mats);

        for (model.rigid_bodies, 0..) |rb, i| {
            const shape: zbullet.Shape = switch (rb.shape) {
                .sphere => zbullet.initSphereShape(@max(rb.size[0], 1e-4)).asShape(),
                .box => zbullet.initBoxShape(&.{
                    @max(rb.size[0], 1e-4),
                    @max(rb.size[1], 1e-4),
                    @max(rb.size[2], 1e-4),
                }).asShape(),
                .capsule => zbullet.initCapsuleShape(
                    @max(rb.size[0], 1e-4),
                    @max(rb.size[1], 1e-4),
                    .y,
                ).asShape(),
            };

            const rb_pmx = pmxTransform(rb.position, rb.rotation_rad);
            const rb_rh = invZ(rb_pmx);

            const has_valid_bone = rb.bone_index >= 0 and
                @as(usize, @intCast(rb.bone_index)) < bone_count;

            // Unattached bodies (bone_index == -1) stay relative to model origin, not bone 0.
            const bone_rh = if (has_valid_bone) blk: {
                const bp = model.bones[@intCast(rb.bone_index)].position;
                break :blk zmath.translation(bp[0], bp[1], -bp[2]);
            } else zmath.identity();

            const bone_to_body_rh = zmath.mul(rb_rh, zmath.inverse(bone_rh));
            const body_to_bone_rh = zmath.inverse(bone_to_body_rh);

            const is_kinematic = rb.mode == .kinematic;
            const mass: f32 = if (is_kinematic) 0.0 else @max(rb.mass, 0.01);
            var bt_xform = matToBtTransform(rb_pmx);
            const body = zbullet.initBody(mass, &bt_xform, shape);

            if (is_kinematic) {
                body.setCollisionFlags(.{ .kinematic_object = true });
            } else {
                body.setDamping(
                    std.math.clamp(rb.linear_damping, 0.0, 1.0),
                    std.math.clamp(rb.angular_damping, 0.0, 1.0),
                );
            }
            body.setRestitution(rb.restitution);
            body.setFriction(rb.friction);
            body.setSleepingThresholds(0.01, std.math.degreesToRadians(0.1));
            body.setActivationState(.deactivation_disabled);

            const group: c_int = @as(c_int, 1) << @as(u5, @min(rb.group_index, 15));
            const mask: c_int = @as(c_int, rb.collision_mask);
            world.addBodyWithFilter(body, group, mask);

            const resolved_bone_index: i32 = if (has_valid_bone) rb.bone_index else -1;
            if (has_valid_bone and !is_kinematic) {
                const bone_idx: usize = @intCast(rb.bone_index);
                if (bone_body_index[bone_idx] == invalid_body_index) {
                    bone_body_index[bone_idx] = @intCast(i);
                }
            }

            bodies[i] = .{
                .bone_index = resolved_bone_index,
                .mode = rb.mode,
                .bone_to_body_rh = bone_to_body_rh,
                .body_to_bone_rh = body_to_bone_rh,
                .shape = shape,
                .body = body,
            };
            created_bodies = i + 1;
        }

        var springs: std.ArrayList(?*anyopaque) = .empty;
        errdefer {
            for (springs.items) |sp| world.destroyMmdSpring(sp);
            springs.deinit(gpa);
        }

        for (model.joints) |j| {
            if (j.body_a < 0 or j.body_b < 0) continue;
            const idx_a: usize = @intCast(j.body_a);
            const idx_b: usize = @intCast(j.body_b);
            if (idx_a >= bodies.len or idx_b >= bodies.len or idx_a == idx_b) continue;
            if (bodies[idx_a].mode == .kinematic and bodies[idx_b].mode == .kinematic) continue;

            const spring = world.addMmdSpring(
                bodies[idx_a].body,
                bodies[idx_b].body,
                &j.position,
                &j.rotation_rad,
                &j.position_min,
                &j.position_max,
                &j.rotation_min_rad,
                &j.rotation_max_rad,
                &j.spring_position,
                &j.spring_rotation,
            );
            try springs.append(gpa, spring);
        }

        return .{
            .gpa = gpa,
            .world = world,
            .has_ground = has_ground,
            .bodies = bodies,
            .springs = try springs.toOwnedSlice(gpa),
            .bone_parents = bone_parents,
            .bone_topo_order = bone_topo_order,
            .bone_body_index = bone_body_index,
            .driven = driven,
            .dirty = dirty,
            .pre_world = pre_world,
            .physics_mats = physics_mats,
        };
    }

    pub fn deinit(self: *MmdPhysicsWorld) void {
        if (self.world) |world| {
            for (self.springs) |sp| world.destroyMmdSpring(sp);
            if (self.springs.len > 0) self.gpa.free(self.springs);
            for (self.bodies) |entry| {
                world.removeBody(entry.body);
                entry.body.deinit();
                entry.shape.deinit();
            }
            if (self.has_ground) world.removeMmdGround();
            world.deinit();
        }
        if (self.physics_mats.len > 0) self.gpa.free(self.physics_mats);
        if (self.pre_world.len > 0) self.gpa.free(self.pre_world);
        if (self.dirty.len > 0) self.gpa.free(self.dirty);
        if (self.driven.len > 0) self.gpa.free(self.driven);
        if (self.bone_body_index.len > 0) self.gpa.free(self.bone_body_index);
        if (self.bone_topo_order.len > 0) self.gpa.free(self.bone_topo_order);
        if (self.bone_parents.len > 0) self.gpa.free(self.bone_parents);
        if (self.bodies.len > 0) self.gpa.free(self.bodies);
        self.* = undefined;
    }

    pub fn resetToSkeleton(self: *MmdPhysicsWorld, skel: *const Skeleton) void {
        self.resetToSkeletonWithRoot(skel, null);
    }

    pub fn resetToSkeletonWithRoot(
        self: *MmdPhysicsWorld,
        skel: *const Skeleton,
        model_root_rh: ?zmath.Mat,
    ) void {
        const world = self.world orelse return;
        const root_mmd = if (model_root_rh) |m| metersMatToMmd(m) else zmath.identity();

        for (self.bodies) |entry| {
            const ref_rh = if (entry.bone_index >= 0 and
                @as(usize, @intCast(entry.bone_index)) < skel.world_matrices.len)
                metersMatToMmd(skel.world_matrices[@intCast(entry.bone_index)])
            else
                root_mmd;

            const body_pmx = invZ(zmath.mul(entry.bone_to_body_rh, ref_rh));
            var bt_xform = matToBtTransform(body_pmx);
            entry.body.setCenterOfMassTransform(&bt_xform);
            world.resetBodyDynamics(entry.body);
        }
        self.initialized_pose = true;
    }

    pub fn step(self: *MmdPhysicsWorld, skel: *Skeleton, dt_seconds: f32) void {
        self.stepWithModelRoot(skel, dt_seconds, null);
    }

    pub fn stepWithModelRoot(
        self: *MmdPhysicsWorld,
        skel: *Skeleton,
        dt_seconds: f32,
        model_root_rh: ?zmath.Mat,
    ) void {
        const world = self.world orelse return;
        if (self.bodies.len == 0) return;
        if (!self.initialized_pose) {
            self.resetToSkeletonWithRoot(skel, model_root_rh);
            return;
        }
        const dt = std.math.clamp(dt_seconds, 0.0, max_step_dt_seconds);
        if (dt <= 0.0) return;

        const root_mmd = if (model_root_rh) |m| metersMatToMmd(m) else null;

        for (self.bodies) |entry| {
            if (entry.mode != .kinematic) continue;
            const ref_rh = if (entry.bone_index >= 0 and
                @as(usize, @intCast(entry.bone_index)) < skel.world_matrices.len)
                metersMatToMmd(skel.world_matrices[@intCast(entry.bone_index)])
            else if (root_mmd) |rm|
                rm
            else
                continue;

            const body_pmx = invZ(zmath.mul(entry.bone_to_body_rh, ref_rh));
            var bt_xform = matToBtTransform(body_pmx);
            entry.body.setMotionStateTransform(&bt_xform);
        }

        _ = world.stepSimulation(dt, .{
            .max_sub_steps = 10,
            .fixed_time_step = fixed_step_seconds,
        });

        const bone_count = @min(self.driven.len, skel.world_matrices.len);
        @memcpy(self.pre_world[0..bone_count], skel.world_matrices[0..bone_count]);
        @memset(self.driven[0..bone_count], false);
        @memset(self.dirty[0..bone_count], false);

        // Pass 1: collect all simulated body transforms and apply pure dynamic bones first.
        for (self.bodies) |entry| {
            if (entry.mode == .kinematic) continue;
            if (entry.bone_index < 0) continue;
            const idx: usize = @intCast(entry.bone_index);
            if (idx >= bone_count) continue;

            var bt_xform: [12]f32 = undefined;
            entry.body.getCenterOfMassTransform(&bt_xform);
            const body_rh = invZ(btTransformToMat(bt_xform));
            const bone_meters = mmdMatToMeters(zmath.mul(entry.body_to_bone_rh, body_rh));
            self.physics_mats[idx] = bone_meters;

            if (entry.mode == .dynamic) {
                skel.setBoneWorldMatrix(idx, bone_meters);
                self.driven[idx] = true;
                self.dirty[idx] = true;
            }
        }

        // Pass 2: walk bones in parent-before-child order so dynamic_aligned and non-physics
        // descendants always read already-updated parent transforms regardless of PMX body order.
        for (self.bone_topo_order) |idx| {
            if (idx >= bone_count) continue;
            const body_idx = self.bone_body_index[idx];
            const parent = self.bone_parents[idx];
            const has_dirty_parent = parent >= 0 and
                @as(usize, @intCast(parent)) < bone_count and
                self.dirty[@intCast(parent)];

            if (body_idx != invalid_body_index) {
                const entry = self.bodies[body_idx];
                if (entry.mode == .dynamic_aligned) {
                    var bone_meters = self.physics_mats[idx];
                    if (has_dirty_parent) {
                        const p: usize = @intCast(parent);
                        const local_rel = zmath.mul(
                            self.pre_world[idx],
                            zmath.inverse(self.pre_world[p]),
                        );
                        const aligned = zmath.mul(local_rel, skel.world_matrices[p]);
                        bone_meters[3] = aligned[3];
                    } else {
                        bone_meters[3] = self.pre_world[idx][3];
                    }
                    skel.setBoneWorldMatrix(idx, bone_meters);
                    self.driven[idx] = true;
                    self.dirty[idx] = true;
                }
            } else if (has_dirty_parent) {
                const p: usize = @intCast(parent);
                const local_rel = zmath.mul(
                    self.pre_world[idx],
                    zmath.inverse(self.pre_world[p]),
                );
                const propagated = zmath.mul(local_rel, skel.world_matrices[p]);
                skel.setBoneWorldMatrix(idx, propagated);
                self.dirty[idx] = true;
            }
        }
    }
};

fn buildTopoOrder(gpa: std.mem.Allocator, parents: []const i32) ![]usize {
    const count = parents.len;
    const order = try gpa.alloc(usize, count);
    errdefer gpa.free(order);
    const depths = try gpa.alloc(u32, count);
    defer gpa.free(depths);

    for (0..count) |i| {
        order[i] = i;
        var depth: u32 = 0;
        var cur = parents[i];
        var steps: usize = 0;
        while (cur >= 0 and @as(usize, @intCast(cur)) < count and steps < count) : (steps += 1) {
            depth += 1;
            cur = parents[@intCast(cur)];
        }
        depths[i] = depth;
    }

    const SortCtx = struct {
        depths: []const u32,
        fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            if (ctx.depths[a] != ctx.depths[b]) {
                return ctx.depths[a] < ctx.depths[b];
            }
            return a < b;
        }
    };
    std.mem.sort(usize, order, SortCtx{ .depths = depths }, SortCtx.lessThan);
    return order;
}

/// Conjugates a matrix by diag(1, 1, -1, 1) to mirror between LH PMX and RH space.
pub fn invZ(m: zmath.Mat) zmath.Mat {
    return .{
        zmath.f32x4(m[0][0], m[0][1], -m[0][2], m[0][3]),
        zmath.f32x4(m[1][0], m[1][1], -m[1][2], m[1][3]),
        zmath.f32x4(-m[2][0], -m[2][1], m[2][2], -m[2][3]),
        zmath.f32x4(m[3][0], m[3][1], -m[3][2], m[3][3]),
    };
}

fn pmxTransform(pos: [3]f32, rot_rad: [3]f32) zmath.Mat {
    // Row-major Rz * Rx * Ry * T equals column-major T * Ry * Rx * Rz.
    const rx = zmath.rotationX(rot_rad[0]);
    const ry = zmath.rotationY(rot_rad[1]);
    const rz = zmath.rotationZ(rot_rad[2]);
    const rot = zmath.mul(zmath.mul(rz, rx), ry);
    return zmath.mul(rot, zmath.translation(pos[0], pos[1], pos[2]));
}

fn metersMatToMmd(m: zmath.Mat) zmath.Mat {
    var out = m;
    out[3] = zmath.f32x4(
        m[3][0] * meters_to_mmd,
        m[3][1] * meters_to_mmd,
        m[3][2] * meters_to_mmd,
        1.0,
    );
    return out;
}

fn mmdMatToMeters(m: zmath.Mat) zmath.Mat {
    var out = m;
    out[3] = zmath.f32x4(
        m[3][0] * mmd_to_meters,
        m[3][1] * mmd_to_meters,
        m[3][2] * mmd_to_meters,
        1.0,
    );
    return out;
}

fn matToBtTransform(m: zmath.Mat) [12]f32 {
    return .{
        m[0][0], m[0][1], m[0][2],
        m[1][0], m[1][1], m[1][2],
        m[2][0], m[2][1], m[2][2],
        m[3][0], m[3][1], m[3][2],
    };
}

fn btTransformToMat(t: [12]f32) zmath.Mat {
    return .{
        zmath.f32x4(t[0], t[1], t[2], 0.0),
        zmath.f32x4(t[3], t[4], t[5], 0.0),
        zmath.f32x4(t[6], t[7], t[8], 0.0),
        zmath.f32x4(t[9], t[10], t[11], 1.0),
    };
}

fn makeTestBone(name: []const u8, pos: [3]f32, parent: i32) pmx.Bone {
    return .{
        .name_jp = name,
        .name_en = name,
        .position = pos,
        .parent_index = parent,
        .layer = 0,
        .flags = .{},
        .tail_bone_index = -1,
        .tail_offset = .{ 0, 0, 0 },
        .inherit_parent_index = -1,
        .inherit_weight = 0,
        .fixed_axis = .{ 0, 0, 0 },
        .local_axis_x = .{ 1, 0, 0 },
        .local_axis_z = .{ 0, 0, 1 },
        .external_parent_key = 0,
        .ik = null,
    };
}

fn makeEmptyPmxModel(gpa: std.mem.Allocator) pmx.PmxModel {
    return .{
        .arena = std.heap.ArenaAllocator.init(gpa),
        .version = 2.0,
        .name_jp = "",
        .name_en = "",
        .comment_jp = "",
        .comment_en = "",
        .additional_uv_count = 0,
        .vertices = &.{},
        .indices = &.{},
        .textures = &.{},
        .materials = &.{},
        .bones = &.{},
        .morphs = &.{},
        .rigid_bodies = &.{},
        .joints = &.{},
    };
}

test "invZ is its own inverse and flips Z translation" {
    const m = pmxTransform(.{ 1.5, 2.5, 3.5 }, .{ 0.3, -0.5, 0.7 });
    const rh = invZ(m);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), rh[3][0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), rh[3][1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -3.5), rh[3][2], 1e-5);

    const roundtrip = invZ(rh);
    inline for (0..4) |row| {
        inline for (0..4) |col| {
            try std.testing.expectApproxEqAbs(m[row][col], roundtrip[row][col], 1e-5);
        }
    }
}

test "dynamic_aligned writeback is independent of PMX rigid body order" {
    zbullet.init(std.testing.allocator);
    defer zbullet.deinit();

    var model = makeEmptyPmxModel(std.testing.allocator);
    defer model.deinit();

    var bones_arr = [_]pmx.Bone{
        makeTestBone("root", .{ 0, 15, 0 }, -1),
        makeTestBone("seg0", .{ 0, 14, 0 }, 0),
        makeTestBone("seg1", .{ 0, 12, 0 }, 1),
    };
    // Intentionally place child seg1_rb BEFORE parent seg0_rb in PMX rigid body order.
    var bodies_arr = [_]pmx.RigidBody{
        .{
            .name_jp = "seg1_rb",
            .name_en = "",
            .bone_index = 2,
            .group_index = 1,
            .collision_mask = 0xFFFD,
            .shape = .sphere,
            .size = .{ 0.4, 0, 0 },
            .position = .{ 0, 11, 0 },
            .rotation_rad = .{ 0, 0, 0 },
            .mass = 1.0,
            .linear_damping = 0.1,
            .angular_damping = 0.1,
            .restitution = 0,
            .friction = 0.5,
            .mode = .dynamic_aligned,
        },
        .{
            .name_jp = "seg0_rb",
            .name_en = "",
            .bone_index = 1,
            .group_index = 1,
            .collision_mask = 0xFFFD,
            .shape = .sphere,
            .size = .{ 0.4, 0, 0 },
            .position = .{ 0, 13, 0 },
            .rotation_rad = .{ 0, 0, 0 },
            .mass = 1.0,
            .linear_damping = 0.1,
            .angular_damping = 0.1,
            .restitution = 0,
            .friction = 0.5,
            .mode = .dynamic_aligned,
        },
        .{
            .name_jp = "root_rb",
            .name_en = "",
            .bone_index = 0,
            .group_index = 0,
            .collision_mask = 0xFFFF,
            .shape = .sphere,
            .size = .{ 0.5, 0, 0 },
            .position = .{ 0, 15, 0 },
            .rotation_rad = .{ 0, 0, 0 },
            .mass = 0,
            .linear_damping = 0,
            .angular_damping = 0,
            .restitution = 0,
            .friction = 0.5,
            .mode = .kinematic,
        },
    };
    var joints_arr = [_]pmx.Joint{
        .{
            .name_jp = "j0",
            .name_en = "",
            .kind = 0,
            .body_a = 2,
            .body_b = 1,
            .position = .{ 0, 14, 0 },
            .rotation_rad = .{ 0, 0, 0 },
            .position_min = .{ 0, 0, 0 },
            .position_max = .{ 0, 0, 0 },
            .rotation_min_rad = .{ -1.0, -1.0, -1.0 },
            .rotation_max_rad = .{ 1.0, 1.0, 1.0 },
            .spring_position = .{ 0, 0, 0 },
            .spring_rotation = .{ 0, 0, 0 },
        },
        .{
            .name_jp = "j1",
            .name_en = "",
            .kind = 0,
            .body_a = 1,
            .body_b = 0,
            .position = .{ 0, 12, 0 },
            .rotation_rad = .{ 0, 0, 0 },
            .position_min = .{ 0, 0, 0 },
            .position_max = .{ 0, 0, 0 },
            .rotation_min_rad = .{ -1.0, -1.0, -1.0 },
            .rotation_max_rad = .{ 1.0, 1.0, 1.0 },
            .spring_position = .{ 0, 0, 0 },
            .spring_rotation = .{ 0, 0, 0 },
        },
    };
    model.bones = &bones_arr;
    model.rigid_bodies = &bodies_arr;
    model.joints = &joints_arr;

    var skel = try Skeleton.initFromPmx(std.testing.allocator, &model);
    defer skel.deinit();

    var phys = try MmdPhysicsWorld.initFromPmx(
        std.testing.allocator,
        &model,
        .{ .enable_ground = true },
    );
    defer phys.deinit();

    skel.solveBeforePhysics();
    phys.step(&skel, 1.0 / 60.0);
    skel.solveAfterPhysics();
    for (0..12) |step_i| {
        const dx = @as(f32, @floatFromInt(step_i + 1)) * 0.05;
        skel.bones[0].local_pos = zmath.f32x4(dx, 0.0, 0.0, 0.0);
        skel.solveBeforePhysics();
        phys.step(&skel, 1.0 / 60.0);
        skel.solveAfterPhysics();
    }

    const seg0_pos = skel.world_matrices[1][3];
    const seg1_pos = skel.world_matrices[2][3];
    const dist = zmath.length3(seg1_pos - seg0_pos)[0];
    const rest_dist = 2.0 * mmd_to_meters;
    try std.testing.expectApproxEqAbs(rest_dist, dist, 1e-4);
    try std.testing.expect(@abs(seg1_pos[0] - seg0_pos[0]) > 1e-3);
}

test "unattached collider does not bind to bone 0 and ground is optional" {
    zbullet.init(std.testing.allocator);
    defer zbullet.deinit();

    var model = makeEmptyPmxModel(std.testing.allocator);
    defer model.deinit();

    var bones_arr = [_]pmx.Bone{
        makeTestBone("root", .{ 0, 10, 0 }, -1),
        makeTestBone("ball", .{ 0, 5, 0 }, -1),
    };
    var bodies_arr = [_]pmx.RigidBody{
        .{
            .name_jp = "unattached_rb",
            .name_en = "",
            .bone_index = -1,
            .group_index = 0,
            .collision_mask = 0xFFFF,
            .shape = .sphere,
            .size = .{ 1.0, 0, 0 },
            .position = .{ 0, 2, 0 },
            .rotation_rad = .{ 0, 0, 0 },
            .mass = 0,
            .linear_damping = 0,
            .angular_damping = 0,
            .restitution = 0,
            .friction = 0.5,
            .mode = .kinematic,
        },
        .{
            .name_jp = "falling_rb",
            .name_en = "",
            .bone_index = 1,
            .group_index = 1,
            .collision_mask = 0x0000,
            .shape = .sphere,
            .size = .{ 1.0, 0, 0 },
            .position = .{ 0, 5, 0 },
            .rotation_rad = .{ 0, 0, 0 },
            .mass = 1.0,
            .linear_damping = 0.0,
            .angular_damping = 0.0,
            .restitution = 0,
            .friction = 0.5,
            .mode = .dynamic,
        },
    };
    model.bones = &bones_arr;
    model.rigid_bodies = &bodies_arr;

    var skel = try Skeleton.initFromPmx(std.testing.allocator, &model);
    defer skel.deinit();

    var phys = try MmdPhysicsWorld.initFromPmx(
        std.testing.allocator,
        &model,
        .{ .enable_ground = false },
    );
    defer phys.deinit();

    try std.testing.expectEqual(@as(i32, -1), phys.bodies[0].bone_index);
    try std.testing.expect(!phys.has_ground);

    // Move bone 0 far away; unattached collider must remain at its initial Y = 2.
    skel.bones[0].local_pos = zmath.f32x4(5.0, 10.0, 0.0, 0.0);
    skel.solveBeforePhysics();
    phys.step(&skel, 1.0 / 60.0);
    skel.solveAfterPhysics();
    for (0..60) |_| {
        skel.solveBeforePhysics();
        phys.step(&skel, 1.0 / 60.0);
        skel.solveAfterPhysics();
    }

    var unattached_xform: [12]f32 = undefined;
    phys.bodies[0].body.getCenterOfMassTransform(&unattached_xform);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), unattached_xform[9], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), unattached_xform[10], 1e-4);

    // Without ground plane, falling dynamic body drops well below Y = 0.
    const fallen_y_mmd = skel.world_matrices[1][3][1] * meters_to_mmd;
    try std.testing.expect(fallen_y_mmd < -5.0);
}
