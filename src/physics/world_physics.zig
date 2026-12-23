const std = @import("std");
const zmath = @import("zmath");
const zbullet = @import("zbullet");
const handle = @import("../core/handle.zig");
const transform_mod = @import("../core/transform.zig");
const asset = @import("../core/asset.zig");

pub const Transform = transform_mod.Transform;
pub const BodyTag = struct {};
pub const BodyId = handle.Handle(BodyTag);

pub const all_groups: u16 = 0xFFFF;
pub const default_group: u16 = 0x0001;

const min_dimension: f32 = 0.01;
const min_dynamic_mass: f32 = 0.01;
const max_step_dt_seconds: f32 = 1.0 / 20.0;
const fixed_step_seconds: f32 = 1.0 / 60.0;

pub const MotionType = enum(u8) {
    static = 0,
    kinematic = 1,
    dynamic = 2,
};

pub const ShapeDesc = union(enum) {
    sphere: struct {
        radius: f32 = 0.5,
    },
    box: struct {
        half_extents: [3]f32 = .{ 0.5, 0.5, 0.5 },
    },
    capsule: struct {
        radius: f32 = 0.25,
        height: f32 = 1.0,
        axis: zbullet.Axis = .y,
    },
    cylinder: struct {
        half_extents: [3]f32 = .{ 0.5, 0.5, 0.5 },
        axis: zbullet.Axis = .y,
    },
};

pub const BodyDesc = struct {
    user_id: i32 = 0,
    shape: ShapeDesc = .{ .capsule = .{} },
    transform: Transform = .identity,
    motion: MotionType = .dynamic,
    mass: f32 = 1.0,
    friction: f32 = 0.6,
    restitution: f32 = 0.2,
    linear_damping: f32 = 0.0,
    angular_damping: f32 = 0.0,
    lock_tilt: bool = false,
    collision_group: u16 = default_group,
    collision_mask: u16 = all_groups,
};

pub const MeshColliderDesc = struct {
    user_id: i32 = 0,
    transform: Transform = .identity,
    friction: f32 = 0.6,
    restitution: f32 = 0.2,
    collision_group: u16 = default_group,
    collision_mask: u16 = all_groups,
};

pub const RayHit = struct {
    body_id: BodyId,
    user_id: i32,
    point: [3]f32,
    normal: [3]f32,
    fraction: f32,
};

const SceneBody = struct {
    user_id: i32,
    motion: MotionType,
    shape: zbullet.Shape,
    body: zbullet.Body,
};

pub const WorldPhysics = struct {
    gpa: std.mem.Allocator,
    world: zbullet.World,
    bodies: handle.Pool(SceneBody, BodyTag) = .empty,

    pub fn init(gpa: std.mem.Allocator, gravity: [3]f32) WorldPhysics {
        const world = zbullet.initWorld();
        world.setGravity(&gravity);
        return .{
            .gpa = gpa,
            .world = world,
        };
    }

    pub fn deinit(self: *WorldPhysics) void {
        var it = self.bodies.iterator();
        while (it.next()) |entry| {
            self.world.removeBody(entry.value.body);
            entry.value.body.deinit();
            entry.value.shape.deinit();
        }
        self.bodies.deinit(self.gpa);
        self.world.deinit();
        self.* = undefined;
    }

    pub fn setGravity(self: *WorldPhysics, gravity: [3]f32) void {
        self.world.setGravity(&gravity);
    }

    pub fn getGravity(self: *const WorldPhysics) [3]f32 {
        var out: [3]f32 = undefined;
        self.world.getGravity(&out);
        return out;
    }

    pub fn bodyCount(self: *const WorldPhysics) u32 {
        return self.bodies.count();
    }

    pub fn contains(self: *const WorldPhysics, id: BodyId) bool {
        return self.bodies.contains(id);
    }

    pub fn addBody(self: *WorldPhysics, desc: BodyDesc) !BodyId {
        const shape = createShape(desc.shape);
        errdefer shape.deinit();

        const mass: f32 = switch (desc.motion) {
            .static, .kinematic => 0.0,
            .dynamic => @max(desc.mass, min_dynamic_mass),
        };
        const xform = transformToBt(desc.transform);
        const body = zbullet.initBody(mass, &xform, shape);
        errdefer body.deinit();

        switch (desc.motion) {
            .static => {
                body.setCollisionFlags(.{ .static_object = true });
            },
            .kinematic => {
                body.setCollisionFlags(.{ .kinematic_object = true });
                body.setActivationState(.deactivation_disabled);
            },
            .dynamic => {
                body.setDamping(
                    std.math.clamp(desc.linear_damping, 0.0, 1.0),
                    std.math.clamp(desc.angular_damping, 0.0, 1.0),
                );
                if (desc.lock_tilt) {
                    body.setAngularFactor(&.{ 0.0, 1.0, 0.0 });
                }
            },
        }
        body.setFriction(desc.friction);
        body.setRestitution(desc.restitution);

        const id = try self.bodies.insert(self.gpa, .{
            .user_id = desc.user_id,
            .motion = desc.motion,
            .shape = shape,
            .body = body,
        });
        setBodyUserData(body, desc.user_id, id);
        self.world.addBodyWithFilter(
            body,
            @as(c_int, desc.collision_group),
            @as(c_int, desc.collision_mask),
        );
        return id;
    }

    pub fn removeBody(self: *WorldPhysics, id: BodyId) bool {
        const entry = self.bodies.remove(self.gpa, id) orelse return false;
        self.world.removeBody(entry.body);
        entry.body.deinit();
        entry.shape.deinit();
        return true;
    }

    pub fn addTriangleMesh(
        self: *WorldPhysics,
        vertices: []const [3]f32,
        indices: []const u32,
        desc: MeshColliderDesc,
    ) !BodyId {
        if (vertices.len == 0 or indices.len < 3 or (indices.len % 3) != 0) {
            return error.InvalidTriangleMesh;
        }
        for (indices) |idx| {
            if (idx >= vertices.len) {
                return error.IndexOutOfBounds;
            }
        }

        const scale = desc.transform.scale;
        const needs_scale = scale[0] != 1.0 or scale[1] != 1.0 or scale[2] != 1.0;
        var scaled_buf: ?[][3]f32 = null;
        defer if (scaled_buf) |buf| self.gpa.free(buf);

        const vert_slice: []const [3]f32 = if (needs_scale) blk: {
            const buf = try self.gpa.alloc([3]f32, vertices.len);
            for (vertices, 0..) |v, i| {
                buf[i] = .{ v[0] * scale[0], v[1] * scale[1], v[2] * scale[2] };
            }
            scaled_buf = buf;
            break :blk buf;
        } else vertices;

        const trimesh = zbullet.initTriangleMeshShape();
        const num_triangles: u32 = @intCast(indices.len / 3);
        const num_vertices: u32 = @intCast(vert_slice.len);
        // cbullet copies index and vertex arrays inside addIndexVertexArray.
        trimesh.addIndexVertexArray(
            num_triangles,
            indices.ptr,
            @sizeOf(u32) * 3,
            num_vertices,
            vert_slice.ptr,
            @sizeOf([3]f32),
        );
        trimesh.finish();

        const shape = trimesh.asShape();
        errdefer shape.deinit();

        const xform = transformToBt(desc.transform);
        const body = zbullet.initBody(0.0, &xform, shape);
        errdefer body.deinit();

        body.setCollisionFlags(.{ .static_object = true });
        body.setFriction(desc.friction);
        body.setRestitution(desc.restitution);

        const id = try self.bodies.insert(self.gpa, .{
            .user_id = desc.user_id,
            .motion = .static,
            .shape = shape,
            .body = body,
        });
        setBodyUserData(body, desc.user_id, id);
        self.world.addBodyWithFilter(
            body,
            @as(c_int, desc.collision_group),
            @as(c_int, desc.collision_mask),
        );
        return id;
    }

    pub fn addAssetMesh(
        self: *WorldPhysics,
        data: *const asset.AssetData,
        desc: MeshColliderDesc,
    ) !BodyId {
        if (data.vertices.len == 0 or data.indices.len < 3 or (data.indices.len % 3) != 0) {
            return error.InvalidTriangleMesh;
        }
        const positions = try self.gpa.alloc([3]f32, data.vertices.len);
        defer self.gpa.free(positions);
        for (data.vertices, 0..) |v, i| {
            positions[i] = v.position;
        }
        return self.addTriangleMesh(positions, data.indices, desc);
    }

    pub fn getTransform(self: *const WorldPhysics, id: BodyId) ?Transform {
        const entry = self.bodies.getConst(id) orelse return null;
        var xform: [12]f32 = undefined;
        entry.body.getCenterOfMassTransform(&xform);
        return btToTransform(xform);
    }

    pub fn setTransform(self: *WorldPhysics, id: BodyId, tf: Transform) bool {
        const entry = self.bodies.get(id) orelse return false;
        const xform = transformToBt(tf);
        switch (entry.motion) {
            .kinematic => {
                entry.body.setMotionStateTransform(&xform);
                entry.body.setCenterOfMassTransform(&xform);
            },
            .dynamic => {
                entry.body.setCenterOfMassTransform(&xform);
                entry.body.setActivationState(.active);
            },
            .static => {
                entry.body.setCenterOfMassTransform(&xform);
            },
        }
        return true;
    }

    pub fn getPosition(self: *const WorldPhysics, id: BodyId) ?[3]f32 {
        const entry = self.bodies.getConst(id) orelse return null;
        var xform: [12]f32 = undefined;
        entry.body.getCenterOfMassTransform(&xform);
        return .{ xform[9], xform[10], xform[11] };
    }

    pub fn getLinearVelocity(self: *const WorldPhysics, id: BodyId) ?[3]f32 {
        const entry = self.bodies.getConst(id) orelse return null;
        var vel: [3]f32 = undefined;
        entry.body.getLinearVelocity(&vel);
        return vel;
    }

    pub fn setLinearVelocity(self: *WorldPhysics, id: BodyId, velocity: [3]f32) bool {
        const entry = self.bodies.get(id) orelse return false;
        if (entry.motion != .dynamic) return false;
        entry.body.setActivationState(.active);
        entry.body.setLinearVelocity(&velocity);
        return true;
    }

    pub fn applyImpulse(self: *WorldPhysics, id: BodyId, impulse: [3]f32) bool {
        const entry = self.bodies.get(id) orelse return false;
        if (entry.motion != .dynamic) return false;
        entry.body.setActivationState(.active);
        entry.body.applyCentralImpulse(&impulse);
        return true;
    }

    pub fn step(self: *WorldPhysics, dt_seconds: f32) void {
        if (self.bodies.count() == 0) return;
        const dt = std.math.clamp(dt_seconds, 0.0, max_step_dt_seconds);
        if (dt <= 0.0) return;
        _ = self.world.stepSimulation(dt, .{
            .max_sub_steps = 4,
            .fixed_time_step = fixed_step_seconds,
        });
    }

    pub fn raycast(
        self: *const WorldPhysics,
        from: [3]f32,
        to: [3]f32,
        group: u16,
        mask: u16,
    ) ?RayHit {
        var result: zbullet.RayCastResult = undefined;
        const hit = self.world.rayTestClosest(
            &from,
            &to,
            @as(zbullet.CollisionFilter, @bitCast(@as(u32, group))),
            @as(zbullet.CollisionFilter, @bitCast(@as(u32, mask))),
            .{},
            &result,
        );
        if (!hit) return null;
        const body = result.body orelse return null;
        const body_id = getBodyIdFromUserData(body);
        return .{
            .body_id = body_id,
            .user_id = body.getUserIndex(0),
            .point = result.hit_point_world,
            .normal = result.hit_normal_world,
            .fraction = result.hit_fraction,
        };
    }
};

fn createShape(desc: ShapeDesc) zbullet.Shape {
    return switch (desc) {
        .sphere => |s| zbullet.initSphereShape(@max(s.radius, min_dimension)).asShape(),
        .box => |b| zbullet.initBoxShape(&.{
            @max(b.half_extents[0], min_dimension),
            @max(b.half_extents[1], min_dimension),
            @max(b.half_extents[2], min_dimension),
        }).asShape(),
        .capsule => |c| zbullet.initCapsuleShape(
            @max(c.radius, min_dimension),
            @max(c.height, min_dimension),
            c.axis,
        ).asShape(),
        .cylinder => |c| zbullet.initCylinderShape(
            &.{
                @max(c.half_extents[0], min_dimension),
                @max(c.half_extents[1], min_dimension),
                @max(c.half_extents[2], min_dimension),
            },
            c.axis,
        ).asShape(),
    };
}

fn setBodyUserData(body: zbullet.Body, user_id: i32, id: BodyId) void {
    body.setUserIndex(0, user_id);
    body.setUserIndex(1, @bitCast(id.index));
    body.setUserIndex(2, @bitCast(id.generation));
}

fn getBodyIdFromUserData(body: zbullet.Body) BodyId {
    return .{
        .index = @bitCast(body.getUserIndex(1)),
        .generation = @bitCast(body.getUserIndex(2)),
    };
}

fn transformToBt(tf: Transform) [12]f32 {
    const raw_q = zmath.f32x4(
        tf.rotation[0],
        tf.rotation[1],
        tf.rotation[2],
        tf.rotation[3],
    );
    const len_sq = zmath.dot4(raw_q, raw_q)[0];
    const q = if (len_sq > 1e-12) zmath.normalize4(raw_q) else zmath.qidentity();
    const rot = zmath.matFromQuat(q);
    return .{
        rot[0][0],      rot[0][1],      rot[0][2],
        rot[1][0],      rot[1][1],      rot[1][2],
        rot[2][0],      rot[2][1],      rot[2][2],
        tf.position[0], tf.position[1], tf.position[2],
    };
}

fn btToTransform(xform: [12]f32) Transform {
    const m: zmath.Mat = .{
        zmath.f32x4(xform[0], xform[1], xform[2], 0.0),
        zmath.f32x4(xform[3], xform[4], xform[5], 0.0),
        zmath.f32x4(xform[6], xform[7], xform[8], 0.0),
        zmath.f32x4(0.0, 0.0, 0.0, 1.0),
    };
    const q = zmath.normalize4(zmath.matToQuat(m));
    return .{
        .position = .{ xform[9], xform[10], xform[11] },
        .rotation = .{ q[0], q[1], q[2], q[3] },
        .scale = .{ 1.0, 1.0, 1.0 },
    };
}

test "add and remove body rejects stale handles after slot reuse" {
    zbullet.init(std.testing.allocator);
    defer zbullet.deinit();

    var wp = WorldPhysics.init(std.testing.allocator, .{ 0.0, -9.81, 0.0 });
    defer wp.deinit();

    const first_id = try wp.addBody(.{
        .user_id = 10,
        .shape = .{ .sphere = .{ .radius = 0.5 } },
        .transform = Transform.fromPosition(1.0, 2.0, 3.0),
        .motion = .dynamic,
    });
    try std.testing.expectEqual(@as(u32, 1), wp.bodyCount());
    try std.testing.expect(wp.contains(first_id));

    try std.testing.expect(wp.removeBody(first_id));
    try std.testing.expectEqual(@as(u32, 0), wp.bodyCount());
    try std.testing.expect(!wp.contains(first_id));
    try std.testing.expect(!wp.removeBody(first_id));
    try std.testing.expectEqual(@as(?Transform, null), wp.getTransform(first_id));
    try std.testing.expect(!wp.setLinearVelocity(first_id, .{ 1.0, 0.0, 0.0 }));

    const second_id = try wp.addBody(.{
        .user_id = 20,
        .shape = .{ .cylinder = .{ .half_extents = .{ 0.5, 1.0, 0.5 } } },
        .transform = Transform.fromPosition(4.0, 5.0, 6.0),
        .motion = .dynamic,
    });
    try std.testing.expectEqual(first_id.index, second_id.index);
    try std.testing.expect(first_id.generation != second_id.generation);
    try std.testing.expectEqual(@as(?Transform, null), wp.getTransform(first_id));
    try std.testing.expect(!wp.removeBody(first_id));

    const pos = wp.getPosition(second_id) orelse return error.MissingBody;
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), pos[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), pos[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), pos[2], 1e-4);
}

test "arbitrary rectangular box half extents match raycast bounds" {
    zbullet.init(std.testing.allocator);
    defer zbullet.deinit();

    var wp = WorldPhysics.init(std.testing.allocator, .{ 0.0, 0.0, 0.0 });
    defer wp.deinit();

    const box_id = try wp.addBody(.{
        .user_id = 55,
        .shape = .{ .box = .{ .half_extents = .{ 3.0, 0.5, 0.25 } } },
        .motion = .static,
    });

    // Hit near X = 2.5 (inside X half-extent 3.0, well outside Z half-extent 0.25).
    const hit_x = wp.raycast(.{ 2.5, 0.0, 2.0 }, .{ 2.5, 0.0, -2.0 }, all_groups, all_groups);
    try std.testing.expect(hit_x != null);
    try std.testing.expect(hit_x.?.body_id.eql(box_id));
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), hit_x.?.point[2], 0.05);

    // Miss at Z = 1.0 (outside Z half-extent 0.25).
    const miss_z = wp.raycast(.{ -5.0, 0.0, 1.0 }, .{ 5.0, 0.0, 1.0 }, all_groups, all_groups);
    try std.testing.expectEqual(@as(?RayHit, null), miss_z);
}

test "getTransform and setTransform preserve rotation quaternion and velocity" {
    zbullet.init(std.testing.allocator);
    defer zbullet.deinit();

    var wp = WorldPhysics.init(std.testing.allocator, .{ 0.0, 0.0, 0.0 });
    defer wp.deinit();

    var initial = Transform.fromAxisAngle(.{ 0.0, 1.0, 0.0 }, std.math.pi * 0.5);
    initial.position = .{ 2.0, -1.0, 3.0 };

    const kin_id = try wp.addBody(.{
        .user_id = 1,
        .shape = .{ .box = .{ .half_extents = .{ 1.0, 0.5, 0.5 } } },
        .transform = initial,
        .motion = .kinematic,
    });

    const got = wp.getTransform(kin_id) orelse return error.MissingBody;
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), got.position[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), got.position[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), got.position[2], 1e-4);
    const dot_initial = @abs(
        got.rotation[0] * initial.rotation[0] +
            got.rotation[1] * initial.rotation[1] +
            got.rotation[2] * initial.rotation[2] +
            got.rotation[3] * initial.rotation[3],
    );
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), dot_initial, 1e-4);

    var updated = Transform.fromAxisAngle(.{ 1.0, 0.0, 0.0 }, std.math.pi * 0.25);
    updated.position = .{ -4.0, 7.0, 0.5 };
    try std.testing.expect(wp.setTransform(kin_id, updated));

    const got2 = wp.getTransform(kin_id) orelse return error.MissingBody;
    try std.testing.expectApproxEqAbs(@as(f32, -4.0), got2.position[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 7.0), got2.position[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), got2.position[2], 1e-4);
    const dot_updated = @abs(
        got2.rotation[0] * updated.rotation[0] +
            got2.rotation[1] * updated.rotation[1] +
            got2.rotation[2] * updated.rotation[2] +
            got2.rotation[3] * updated.rotation[3],
    );
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), dot_updated, 1e-4);

    const dyn_id = try wp.addBody(.{
        .user_id = 2,
        .shape = .{ .sphere = .{ .radius = 0.5 } },
        .motion = .dynamic,
        .mass = 2.0,
    });
    try std.testing.expect(wp.setLinearVelocity(dyn_id, .{ 3.0, 0.0, -1.0 }));
    const v1 = wp.getLinearVelocity(dyn_id) orelse return error.MissingBody;
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), v1[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), v1[2], 1e-4);

    try std.testing.expect(wp.applyImpulse(dyn_id, .{ 0.0, 4.0, 0.0 }));
    const v2 = wp.getLinearVelocity(dyn_id) orelse return error.MissingBody;
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), v2[1], 1e-4);
}

test "raycast respects collision group and mask filtering" {
    zbullet.init(std.testing.allocator);
    defer zbullet.deinit();

    var wp = WorldPhysics.init(std.testing.allocator, .{ 0.0, -9.81, 0.0 });
    defer wp.deinit();

    const layer_a: u16 = 1 << 1;
    const layer_b: u16 = 1 << 2;

    const id_a = try wp.addBody(.{
        .user_id = 101,
        .shape = .{ .sphere = .{ .radius = 0.5 } },
        .transform = Transform.fromPosition(0.0, 0.0, 1.0),
        .motion = .static,
        .collision_group = layer_a,
        .collision_mask = all_groups,
    });
    const id_b = try wp.addBody(.{
        .user_id = 202,
        .shape = .{ .sphere = .{ .radius = 0.5 } },
        .transform = Transform.fromPosition(0.0, 0.0, -1.0),
        .motion = .static,
        .collision_group = layer_b,
        .collision_mask = all_groups,
    });

    const hit_a = wp.raycast(.{ 0.0, 0.0, 5.0 }, .{ 0.0, 0.0, -5.0 }, all_groups, layer_a);
    try std.testing.expect(hit_a != null);
    try std.testing.expect(hit_a.?.body_id.eql(id_a));
    try std.testing.expectEqual(@as(i32, 101), hit_a.?.user_id);

    const hit_b = wp.raycast(.{ 0.0, 0.0, 5.0 }, .{ 0.0, 0.0, -5.0 }, all_groups, layer_b);
    try std.testing.expect(hit_b != null);
    try std.testing.expect(hit_b.?.body_id.eql(id_b));
    try std.testing.expectEqual(@as(i32, 202), hit_b.?.user_id);

    const miss = wp.raycast(.{ 0.0, 0.0, 5.0 }, .{ 0.0, 0.0, -5.0 }, all_groups, 1 << 3);
    try std.testing.expectEqual(@as(?RayHit, null), miss);
}

test "triangle mesh rejects out of bounds indices and stops falling sphere" {
    zbullet.init(std.testing.allocator);
    defer zbullet.deinit();

    var wp = WorldPhysics.init(std.testing.allocator, .{ 0.0, -9.81, 0.0 });
    defer wp.deinit();

    const floor_verts = [_][3]f32{
        .{ -5.0, 0.0, -5.0 },
        .{ 5.0, 0.0, -5.0 },
        .{ 5.0, 0.0, 5.0 },
        .{ -5.0, 0.0, 5.0 },
    };
    const bad_indices = [_]u32{ 0, 1, 99 };
    try std.testing.expectError(
        error.IndexOutOfBounds,
        wp.addTriangleMesh(&floor_verts, &bad_indices, .{}),
    );
    try std.testing.expectEqual(@as(u32, 0), wp.bodyCount());

    const floor_indices = [_]u32{ 0, 2, 1, 0, 3, 2 };
    _ = try wp.addTriangleMesh(&floor_verts, &floor_indices, .{ .user_id = 100 });

    const sphere_id = try wp.addBody(.{
        .user_id = 7,
        .shape = .{ .sphere = .{ .radius = 0.5 } },
        .transform = Transform.fromPosition(0.0, 2.0, 0.0),
        .motion = .dynamic,
        .mass = 1.0,
        .restitution = 0.0,
    });

    for (0..120) |_| {
        wp.step(1.0 / 60.0);
    }

    const pos = wp.getPosition(sphere_id) orelse return error.MissingBody;
    try std.testing.expect(pos[1] >= 0.4 and pos[1] <= 0.65);
}
