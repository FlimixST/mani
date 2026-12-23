const std = @import("std");
const zmath = @import("zmath");
const handle_mod = @import("../core/handle.zig");
const transform_mod = @import("../core/transform.zig");
const cam_mod = @import("camera.zig");

pub const Transform = transform_mod.Transform;
pub const Camera = cam_mod.Camera;
pub const Camera2D = cam_mod.Camera2D;

pub const NodeTag = struct {};
pub const ModelTag = struct {};
pub const LightTag = struct {};

pub const NodeId = handle_mod.Handle(NodeTag);
pub const ModelId = handle_mod.Handle(ModelTag);
pub const LightId = handle_mod.Handle(LightTag);

pub const max_scene_lights: usize = 256;
pub const max_hierarchy_depth: u8 = 32;

pub const DirectionalLight = struct {
    direction: [3]f32 = .{ -0.4, -0.7, -0.6 },
    color: [3]f32 = .{ 1.0, 1.0, 1.0 },
    intensity: f32 = 1.0,
    ambient_color: [3]f32 = .{ 0.35, 0.35, 0.4 },
};

pub const LightKind = enum(u32) {
    point = 0,
    spot = 1,
};

pub const Light = struct {
    kind: LightKind = .point,
    position: [3]f32 = .{ 0.0, 2.0, 0.0 },
    range: f32 = 8.0,
    color: [3]f32 = .{ 1.0, 1.0, 1.0 },
    intensity: f32 = 1.0,
    direction: [3]f32 = .{ 0.0, -1.0, 0.0 },
    inner_cone_rad: f32 = std.math.degreesToRadians(18.0),
    outer_cone_rad: f32 = std.math.degreesToRadians(32.0),
    visible: bool = true,
};

pub const ToneMapper = enum(u8) {
    agx = 0,
    aces = 1,
    none = 2,
};

pub const PostSettings = struct {
    tone_mapper: ToneMapper = .agx,
    bloom_threshold: f32 = 1.0,
    bloom_intensity: f32 = 0.22,
    exposure: f32 = 1.0,
    tint: [3]f32 = .{ 1.0, 1.0, 1.0 },
    saturation: f32 = 1.0,
    contrast: f32 = 1.0,
    vignette_strength: f32 = 0.0,
    vignette_softness: f32 = 0.5,
    dof_focus: f32 = 3.0,
    dof_range: f32 = 1.5,
    dof_strength: f32 = 0.0,
    ssao_strength: f32 = 0.0,
    ssao_radius: f32 = 1.5,
    chromatic_aberration: f32 = 0.0,
    glitch: f32 = 0.0,
    grain: f32 = 0.0,
    time_seconds: f32 = 0.0,
};

pub const SkySettings = struct {
    enabled: bool = false,
    zenith_color: [3]f32 = .{ 0.14, 0.34, 0.72 },
    horizon_color: [3]f32 = .{ 0.68, 0.80, 0.94 },
    ground_color: [3]f32 = .{ 0.18, 0.16, 0.15 },
    sun_disk_size: f32 = 0.996,
    ibl_intensity: f32 = 0.6,
};

pub const Node = struct {
    model: ModelId = .invalid,
    transform: Transform = .identity,
    parent: NodeId = .invalid,
    visible: bool = true,
    cull_enabled: bool = true,
    world_matrix: zmath.Mat = zmath.identity(),
    world_visible: bool = true,
    dirty: bool = true,
    world_version: u64 = 0,
    parent_version: u64 = 0,
};

pub const World = struct {
    gpa: std.mem.Allocator,
    camera: Camera = .{},
    camera_2d: Camera2D = .{},
    sun: DirectionalLight = .{},
    post: PostSettings = .{},
    sky: SkySettings = .{},
    shadow_splits: [3]f32 = .{ 10.0, 35.0, 120.0 },
    clear_color: [4]f32 = .{ 0.0, 0.0, 0.0, 1.0 },
    frustum_culling: bool = true,
    nodes: handle_mod.Pool(Node, NodeTag) = .empty,
    lights: handle_mod.Pool(Light, LightTag) = .empty,

    pub fn init(gpa: std.mem.Allocator) World {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *World) void {
        self.lights.deinit(self.gpa);
        self.nodes.deinit(self.gpa);
        self.* = undefined;
    }

    pub fn spawn(self: *World, model: ModelId, transform: Transform) !NodeId {
        return try self.nodes.insert(self.gpa, .{
            .model = model,
            .transform = transform,
            .dirty = true,
        });
    }

    pub fn despawn(self: *World, id: NodeId) bool {
        if (!self.nodes.contains(id)) return false;

        // Detach any children referencing this node so they become root nodes.
        var it = self.nodes.iterator();
        while (it.next()) |entry| {
            if (entry.value.parent.eql(id)) {
                entry.value.parent = .invalid;
                entry.value.dirty = true;
            }
        }
        return self.nodes.remove(self.gpa, id) != null;
    }

    pub fn getNode(self: *World, id: NodeId) ?*Node {
        return self.nodes.get(id);
    }

    pub fn getNodeConst(self: *const World, id: NodeId) ?*const Node {
        return self.nodes.getConst(id);
    }

    pub fn setTransform(self: *World, id: NodeId, transform: Transform) void {
        const node = self.nodes.get(id) orelse return;
        node.transform = transform;
        node.dirty = true;
    }

    pub fn setVisible(self: *World, id: NodeId, visible: bool) void {
        const node = self.nodes.get(id) orelse return;
        node.visible = visible;
        node.dirty = true;
    }

    pub fn setParent(self: *World, child_id: NodeId, parent_id: NodeId) bool {
        const child = self.nodes.get(child_id) orelse return false;
        if (!parent_id.isValid()) {
            child.parent = .invalid;
            child.dirty = true;
            return true;
        }
        if (parent_id.eql(child_id) or !self.nodes.contains(parent_id)) {
            return false;
        }

        var cursor = parent_id;
        var depth: u8 = 0;
        while (cursor.isValid()) {
            if (cursor.eql(child_id) or depth >= max_hierarchy_depth) {
                return false;
            }
            const cur_node = self.nodes.getConst(cursor) orelse break;
            cursor = cur_node.parent;
            depth += 1;
        }

        child.parent = parent_id;
        child.dirty = true;
        return true;
    }

    pub fn addLight(self: *World, light: Light) !?LightId {
        if (self.lights.count() >= max_scene_lights) return null;
        return try self.lights.insert(self.gpa, light);
    }

    pub fn removeLight(self: *World, id: LightId) bool {
        return self.lights.remove(self.gpa, id) != null;
    }

    pub fn getLight(self: *World, id: LightId) ?*Light {
        return self.lights.get(id);
    }

    /// Recomputes cached world matrices and inherited visibility only for dirty nodes
    /// and descendants whose parent changed since the last update.
    pub fn updateTransforms(self: *World) void {
        var it = self.nodes.iterator();
        while (it.next()) |entry| {
            _ = self.resolveNode(entry.id, 0);
        }
    }

    fn resolveNode(
        self: *World,
        id: NodeId,
        depth: u8,
    ) struct { mat: zmath.Mat, vis: bool, version: u64 } {
        const node = self.nodes.get(id) orelse {
            return .{ .mat = zmath.identity(), .vis = false, .version = 0 };
        };

        if (!node.parent.isValid() or depth >= max_hierarchy_depth) {
            if (node.dirty) {
                node.world_matrix = node.transform.matrix();
                node.world_visible = node.visible;
                node.dirty = false;
                node.parent_version = 0;
                node.world_version +%= 1;
            }
            return .{
                .mat = node.world_matrix,
                .vis = node.world_visible,
                .version = node.world_version,
            };
        }

        const parent_res = self.resolveNode(node.parent, depth + 1);
        const target = self.nodes.get(id).?;
        if (!target.dirty and target.parent_version == parent_res.version) {
            return .{
                .mat = target.world_matrix,
                .vis = target.world_visible,
                .version = target.world_version,
            };
        }

        const local = target.transform.matrix();
        target.world_matrix = zmath.mul(local, parent_res.mat);
        target.world_visible = target.visible and parent_res.vis;
        target.dirty = false;
        target.parent_version = parent_res.version;
        target.world_version +%= 1;
        return .{
            .mat = target.world_matrix,
            .vis = target.world_visible,
            .version = target.world_version,
        };
    }
};

test "world supports spawn, hierarchy, visibility propagation, cycle rejection, and despawn" {
    var w = World.init(std.testing.allocator);
    defer w.deinit();

    const parent = try w.spawn(.invalid, Transform.fromPosition(10.0, 0.0, 0.0));
    const child = try w.spawn(.invalid, Transform.fromPosition(0.0, 2.0, 0.0));

    try std.testing.expect(w.setParent(child, parent));
    try std.testing.expect(!w.setParent(parent, child));

    w.setVisible(parent, false);
    w.updateTransforms();

    const child_node = w.getNodeConst(child).?;
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), child_node.world_matrix[3][0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), child_node.world_matrix[3][1], 1e-5);
    try std.testing.expect(!child_node.world_visible);

    try std.testing.expect(w.despawn(parent));
    try std.testing.expectEqual(@as(?*const Node, null), w.getNodeConst(parent));
    w.updateTransforms();
    try std.testing.expect(w.getNodeConst(child).?.world_visible);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), w.getNodeConst(child).?.world_matrix[3][0], 1e-5);
}
