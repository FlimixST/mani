const std = @import("std");

pub const Vertex = extern struct {
    position: [3]f32,
    normal: [3]f32,
    uv: [2]f32,
    tangent: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 },
    joints: [4]u16 = .{ 0, 0, 0, 0 },
    weights: [4]f32 = .{ 1.0, 0.0, 0.0, 0.0 },
    edge_scale: f32 = 1.0,
};

pub const MorphDelta = extern struct {
    morph_index: u32,
    dx: f32,
    dy: f32,
    dz: f32,
    du: f32,
    dv: f32,
};

pub const SdefVertex = extern struct {
    c_flag: [4]f32,
    cr0_pad: [4]f32,
    cr1_pad: [4]f32,
};

comptime {
    std.debug.assert(@sizeOf(Vertex) == 76);
    std.debug.assert(@sizeOf(MorphDelta) == 24);
    std.debug.assert(@sizeOf(SdefVertex) == 48);
}

pub const MorphData = struct {
    morph_count: u32,
    /// Per-vertex [start, count] slice into deltas.
    vertex_ranges: [][2]u32,
    deltas: []MorphDelta,
};

pub const AlphaMode = enum(u8) {
    @"opaque" = 0,
    mask = 1,
    blend = 2,
};

pub const ShadingModel = enum(u8) {
    pbr = 0,
    mmd_toon = 1,
    unlit = 2,
};

pub const SphereMode = enum(u8) {
    none = 0,
    multiply = 1,
    add = 2,
};

pub const TextureColorSpace = enum(u8) {
    srgb = 0,
    linear = 1,
};

pub const TextureSource = struct {
    data: Data,
    color_space: TextureColorSpace = .srgb,

    pub const Data = union(enum) {
        file_path: []const u8,
        encoded_bytes: []const u8,
        rgba8: struct {
            width_px: u32,
            height_px: u32,
            pixels: []const u8,
        },
    };
};

pub const Material = struct {
    name: []const u8 = "",
    shading: ShadingModel = .pbr,
    alpha_mode: AlphaMode = .@"opaque",
    alpha_cutoff: f32 = 0.5,
    double_sided: bool = false,

    base_color: [4]f32 = .{ 1.0, 1.0, 1.0, 1.0 },
    specular_color: [3]f32 = .{ 0.0, 0.0, 0.0 },
    ambient_color: [3]f32 = .{ 0.6, 0.6, 0.6 },
    emissive_color: [3]f32 = .{ 0.0, 0.0, 0.0 },
    metallic: f32 = 0.0,
    roughness: f32 = 1.0,
    specular_power: f32 = 5.0,

    albedo_texture: ?u32 = null,
    normal_texture: ?u32 = null,
    metallic_roughness_texture: ?u32 = null,
    occlusion_texture: ?u32 = null,
    emissive_texture: ?u32 = null,
    toon_texture: ?u32 = null,
    shared_toon_index: ?u8 = null,
    sphere_texture: ?u32 = null,
    sphere_mode: SphereMode = .none,

    cast_shadow: bool = true,
    receive_shadow: bool = true,

    tex_mul_factor: [4]f32 = .{ 1.0, 1.0, 1.0, 1.0 },
    tex_add_factor: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 },
    sphere_mul_factor: [4]f32 = .{ 1.0, 1.0, 1.0, 1.0 },
    sphere_add_factor: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 },
    toon_mul_factor: [4]f32 = .{ 1.0, 1.0, 1.0, 1.0 },
    toon_add_factor: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 },

    draw_edge: bool = false,
    edge_color: [4]f32 = .{ 0.0, 0.0, 0.0, 1.0 },
    edge_size: f32 = 0.0,
};

pub const Submesh = struct {
    first_index: u32,
    index_count: u32,
    material_index: u32,
};

pub const Bone = struct {
    name: []const u8,
    parent_index: i32,
    rest_position: [3]f32,
};

pub const Bounds = struct {
    min: [3]f32 = .{ 0.0, 0.0, 0.0 },
    max: [3]f32 = .{ 0.0, 0.0, 0.0 },

    pub fn center(self: Bounds) [3]f32 {
        return .{
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        };
    }

    pub fn extents(self: Bounds) [3]f32 {
        return .{
            0.5 * (self.max[0] - self.min[0]),
            0.5 * (self.max[1] - self.min[1]),
            0.5 * (self.max[2] - self.min[2]),
        };
    }

    pub fn radius(self: Bounds) f32 {
        const e = self.extents();
        return @sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
    }
};

pub const AssetData = struct {
    arena: std.heap.ArenaAllocator,
    name: []const u8,
    vertices: []Vertex,
    indices: []u32,
    materials: []Material,
    submeshes: []Submesh,
    textures: []TextureSource,
    bones: []Bone,
    morphs: ?MorphData = null,
    sdef_vertices: []SdefVertex = &.{},
    bounds: Bounds,

    pub fn deinit(self: *AssetData) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn computeBounds(vertices: []const Vertex) Bounds {
        if (vertices.len == 0) return .{};
        var min_v = vertices[0].position;
        var max_v = vertices[0].position;
        for (vertices[1..]) |v| {
            for (0..3) |i| {
                if (v.position[i] < min_v[i]) min_v[i] = v.position[i];
                if (v.position[i] > max_v[i]) max_v[i] = v.position[i];
            }
        }
        return .{ .min = min_v, .max = max_v };
    }
};

test "bounds computes center, extents, and radius" {
    const verts = [_]Vertex{
        .{ .position = .{ -1.0, 0.0, -2.0 }, .normal = .{ 0, 1, 0 }, .uv = .{ 0, 0 } },
        .{ .position = .{ 3.0, 4.0, 2.0 }, .normal = .{ 0, 1, 0 }, .uv = .{ 1, 1 } },
    };
    const b = AssetData.computeBounds(&verts);
    try std.testing.expectEqual([3]f32{ 1.0, 2.0, 0.0 }, b.center());
    try std.testing.expectEqual([3]f32{ 2.0, 2.0, 2.0 }, b.extents());
    try std.testing.expectApproxEqAbs(@sqrt(@as(f32, 12.0)), b.radius(), 1e-5);
}
