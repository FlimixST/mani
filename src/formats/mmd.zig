const std = @import("std");
const zmmd = @import("zmmd");
const pmx = zmmd.pmx;
const asset = @import("../core/asset.zig");

pub const mmd_to_meters = zmmd.mmd_to_meters;

pub const ConvertOptions = struct {
    alpha_mode_override: ?asset.AlphaMode = null,
};

/// Converts a parsed PMX model into unified z3d AssetData (right-handed, meters),
/// including packed vertex/UV morphs and SDEF skinning parameters.
pub fn fromPmx(
    gpa: std.mem.Allocator,
    model: *const pmx.PmxModel,
    resource_dir: []const u8,
) !asset.AssetData {
    return fromPmxWithOptions(gpa, model, resource_dir, .{});
}

/// Converts a parsed PMX model with explicit conversion overrides.
pub fn fromPmxWithOptions(
    gpa: std.mem.Allocator,
    model: *const pmx.PmxModel,
    resource_dir: []const u8,
    options: ConvertOptions,
) !asset.AssetData {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const alloc = arena.allocator();

    const vertices = try alloc.alloc(asset.Vertex, model.vertices.len);
    var has_sdef = false;
    for (model.vertices, 0..) |src, idx| {
        if (src.skinning == .sdef) has_sdef = true;
        const skin = packSkinning(src.skinning);
        // MMD is left-handed (+Z forward); negate Z for right-handed WebGPU/glTF space.
        vertices[idx] = .{
            .position = .{
                src.position[0] * mmd_to_meters,
                src.position[1] * mmd_to_meters,
                -src.position[2] * mmd_to_meters,
            },
            .normal = .{
                src.normal[0],
                src.normal[1],
                -src.normal[2],
            },
            .uv = src.uv,
            .joints = skin.joints,
            .weights = skin.weights,
            .edge_scale = src.edge_scale,
        };
    }

    // Drop trailing partial triangle indices and flip winding to match the Z mirror.
    const tri_count = model.indices.len / 3;
    const index_count_valid = tri_count * 3;
    const indices = try alloc.alloc(u32, index_count_valid);
    for (0..tri_count) |t| {
        const base = t * 3;
        indices[base] = model.indices[base];
        indices[base + 1] = model.indices[base + 2];
        indices[base + 2] = model.indices[base + 1];
    }

    const textures = try alloc.alloc(asset.TextureSource, model.textures.len);
    for (model.textures, 0..) |rel_path, idx| {
        const normalized = try normalizePathSlashes(alloc, rel_path);
        const full = if (resource_dir.len > 0)
            try std.fs.path.join(alloc, &.{ resource_dir, normalized })
        else
            normalized;
        textures[idx] = .{
            .data = .{ .file_path = full },
            .color_space = .srgb,
        };
    }

    const materials = try alloc.alloc(asset.Material, model.materials.len);
    const submeshes = try alloc.alloc(asset.Submesh, model.materials.len);
    var index_cursor: usize = 0;
    for (model.materials, 0..) |mat, idx| {
        const tex_idx: ?u32 = resolveTextureIndex(mat.texture_index, textures.len);
        const sph_idx: ?u32 = resolveTextureIndex(mat.sphere_index, textures.len);
        const toon_idx: ?u32 = if (!mat.shared_toon)
            resolveTextureIndex(mat.toon_index, textures.len)
        else
            null;
        const shared_toon_idx: ?u8 = if (mat.shared_toon and
            mat.toon_index >= 0 and mat.toon_index < 10)
            @intCast(mat.toon_index)
        else
            null;

        const alpha_mode: asset.AlphaMode = if (options.alpha_mode_override) |override|
            override
        else if (mat.diffuse[3] < 0.999)
            .blend
        else
            .@"opaque";

        materials[idx] = .{
            .name = try alloc.dupe(u8, if (mat.name_en.len > 0) mat.name_en else mat.name_jp),
            .shading = .mmd_toon,
            .alpha_mode = alpha_mode,
            .alpha_cutoff = 0.05,
            .double_sided = mat.flags.double_sided,
            .base_color = mat.diffuse,
            .specular_color = mat.specular,
            .ambient_color = mat.ambient,
            .specular_power = mat.specular_power,
            .albedo_texture = tex_idx,
            .toon_texture = toon_idx,
            .shared_toon_index = shared_toon_idx,
            .sphere_texture = sph_idx,
            .sphere_mode = switch (mat.sphere_mode) {
                .multiply => .multiply,
                .add => .add,
                .none, .sub_texture => .none,
            },
            .cast_shadow = mat.flags.self_shadow_map,
            .receive_shadow = mat.flags.self_shadow,
            .draw_edge = mat.flags.draw_edge and mat.edge_size > 0.0 and mat.edge_color[3] > 0.0,
            .edge_color = mat.edge_color,
            .edge_size = mat.edge_size * mmd_to_meters * 0.02,
        };

        const remaining = if (index_cursor <= indices.len)
            indices.len - index_cursor
        else
            0;
        const clamped_count: usize = @min(@as(usize, mat.index_count), remaining);
        submeshes[idx] = .{
            .first_index = @intCast(index_cursor),
            .index_count = @intCast(clamped_count),
            .material_index = @intCast(idx),
        };
        index_cursor += clamped_count;
    }

    const bones = try alloc.alloc(asset.Bone, model.bones.len);
    for (model.bones, 0..) |b, idx| {
        bones[idx] = .{
            .name = try alloc.dupe(u8, if (b.name_jp.len > 0) b.name_jp else b.name_en),
            .parent_index = b.parent_index,
            .rest_position = .{
                b.position[0] * mmd_to_meters,
                b.position[1] * mmd_to_meters,
                -b.position[2] * mmd_to_meters,
            },
        };
    }

    const morphs = try packMorphData(alloc, gpa, model, vertices.len);
    const sdef_vertices: []asset.SdefVertex = if (has_sdef)
        try packSdefVertices(alloc, model.vertices)
    else
        &.{};

    return .{
        .arena = arena,
        .name = try alloc.dupe(u8, if (model.name_en.len > 0) model.name_en else model.name_jp),
        .vertices = vertices,
        .indices = indices,
        .materials = materials,
        .submeshes = submeshes,
        .textures = textures,
        .bones = bones,
        .morphs = morphs,
        .sdef_vertices = sdef_vertices,
        .bounds = asset.AssetData.computeBounds(vertices),
    };
}

fn resolveTextureIndex(raw_index: i32, texture_count: usize) ?u32 {
    if (raw_index < 0) return null;
    const idx: usize = @intCast(raw_index);
    if (idx >= texture_count) return null;
    return @intCast(idx);
}

fn normalizePathSlashes(alloc: std.mem.Allocator, raw_path: []const u8) ![]u8 {
    const out = try alloc.dupe(u8, raw_path);
    for (out) |*ch| {
        if (ch.* == '\\') ch.* = '/';
    }
    return out;
}

fn packMorphData(
    alloc: std.mem.Allocator,
    scratch_gpa: std.mem.Allocator,
    model: *const pmx.PmxModel,
    vertex_count: usize,
) !?asset.MorphData {
    if (vertex_count == 0 or model.morphs.len == 0) return null;

    const counts = try scratch_gpa.alloc(u32, vertex_count);
    defer scratch_gpa.free(counts);
    @memset(counts, 0);

    var total_deltas: usize = 0;
    for (model.morphs) |m| {
        switch (m.data) {
            .vertex => |deltas| {
                for (deltas) |d| {
                    if (d.vertex_index < vertex_count) {
                        counts[d.vertex_index] += 1;
                        total_deltas += 1;
                    }
                }
            },
            .uv => |deltas| {
                for (deltas) |d| {
                    if (d.vertex_index < vertex_count) {
                        counts[d.vertex_index] += 1;
                        total_deltas += 1;
                    }
                }
            },
            else => {},
        }
    }
    if (total_deltas == 0) return null;

    const ranges = try alloc.alloc([2]u32, vertex_count);
    const cursors = try scratch_gpa.alloc(u32, vertex_count);
    defer scratch_gpa.free(cursors);

    var running: u32 = 0;
    for (0..vertex_count) |vi| {
        ranges[vi] = .{ running, counts[vi] };
        cursors[vi] = running;
        running += counts[vi];
    }
    std.debug.assert(running == total_deltas);

    const deltas = try alloc.alloc(asset.MorphDelta, total_deltas);
    for (model.morphs, 0..) |m, mi| {
        const morph_idx: u32 = @intCast(mi);
        switch (m.data) {
            .vertex => |vdeltas| {
                for (vdeltas) |d| {
                    if (d.vertex_index >= vertex_count) continue;
                    const dst_idx = cursors[d.vertex_index];
                    cursors[d.vertex_index] = dst_idx + 1;
                    deltas[dst_idx] = .{
                        .morph_index = morph_idx,
                        .dx = d.offset[0] * mmd_to_meters,
                        .dy = d.offset[1] * mmd_to_meters,
                        .dz = -d.offset[2] * mmd_to_meters,
                        .du = 0.0,
                        .dv = 0.0,
                    };
                }
            },
            .uv => |udeltas| {
                for (udeltas) |d| {
                    if (d.vertex_index >= vertex_count) continue;
                    const dst_idx = cursors[d.vertex_index];
                    cursors[d.vertex_index] = dst_idx + 1;
                    deltas[dst_idx] = .{
                        .morph_index = morph_idx,
                        .dx = 0.0,
                        .dy = 0.0,
                        .dz = 0.0,
                        .du = d.offset[0],
                        .dv = d.offset[1],
                    };
                }
            },
            else => {},
        }
    }

    return .{
        .morph_count = @intCast(model.morphs.len),
        .vertex_ranges = ranges,
        .deltas = deltas,
    };
}

fn packSdefVertices(
    alloc: std.mem.Allocator,
    vertices: []const pmx.Vertex,
) ![]asset.SdefVertex {
    const out = try alloc.alloc(asset.SdefVertex, vertices.len);
    @memset(out, .{
        .c_flag = .{ 0, 0, 0, 0 },
        .cr0_pad = .{ 0, 0, 0, 0 },
        .cr1_pad = .{ 0, 0, 0, 0 },
    });
    for (vertices, 0..) |v, vi| {
        if (v.skinning != .sdef) continue;
        const sd = v.skinning.sdef;
        const w0 = sd.weight0;
        const w1 = 1.0 - w0;
        const s = mmd_to_meters;
        const center = [3]f32{ sd.c[0] * s, sd.c[1] * s, -sd.c[2] * s };
        const raw_r0 = [3]f32{ sd.r0[0] * s, sd.r0[1] * s, -sd.r0[2] * s };
        const raw_r1 = [3]f32{ sd.r1[0] * s, sd.r1[1] * s, -sd.r1[2] * s };
        const rw = [3]f32{
            raw_r0[0] * w0 + raw_r1[0] * w1,
            raw_r0[1] * w0 + raw_r1[1] * w1,
            raw_r0[2] * w0 + raw_r1[2] * w1,
        };
        const r0 = [3]f32{
            center[0] + raw_r0[0] - rw[0],
            center[1] + raw_r0[1] - rw[1],
            center[2] + raw_r0[2] - rw[2],
        };
        const r1 = [3]f32{
            center[0] + raw_r1[0] - rw[0],
            center[1] + raw_r1[1] - rw[1],
            center[2] + raw_r1[2] - rw[2],
        };
        out[vi] = .{
            .c_flag = .{ center[0], center[1], center[2], 1.0 },
            .cr0_pad = .{
                (center[0] + r0[0]) * 0.5,
                (center[1] + r0[1]) * 0.5,
                (center[2] + r0[2]) * 0.5,
                0.0,
            },
            .cr1_pad = .{
                (center[0] + r1[0]) * 0.5,
                (center[1] + r1[1]) * 0.5,
                (center[2] + r1[2]) * 0.5,
                0.0,
            },
        };
    }
    return out;
}

const PackedSkin = struct {
    joints: [4]u16,
    weights: [4]f32,
};

fn clampJoint(index: i32) u16 {
    if (index < 0) return 0;
    return @intCast(@min(index, std.math.maxInt(u16)));
}

fn normalizeWeights4(weights: [4]f32) [4]f32 {
    const sum = weights[0] + weights[1] + weights[2] + weights[3];
    if (sum > 1e-6) {
        const inv = 1.0 / sum;
        return .{
            weights[0] * inv,
            weights[1] * inv,
            weights[2] * inv,
            weights[3] * inv,
        };
    }
    return .{ 1.0, 0.0, 0.0, 0.0 };
}

fn packSkinning(skin: pmx.Skinning) PackedSkin {
    return switch (skin) {
        .bdef1 => |s| .{
            .joints = .{ clampJoint(s.bone), 0, 0, 0 },
            .weights = .{ 1.0, 0.0, 0.0, 0.0 },
        },
        .bdef2 => |s| .{
            .joints = .{ clampJoint(s.bones[0]), clampJoint(s.bones[1]), 0, 0 },
            .weights = .{ s.weight0, 1.0 - s.weight0, 0.0, 0.0 },
        },
        .sdef => |s| .{
            .joints = .{ clampJoint(s.bones[0]), clampJoint(s.bones[1]), 0, 0 },
            .weights = .{ s.weight0, 1.0 - s.weight0, 0.0, 0.0 },
        },
        .bdef4 => |s| .{
            .joints = .{
                clampJoint(s.bones[0]),
                clampJoint(s.bones[1]),
                clampJoint(s.bones[2]),
                clampJoint(s.bones[3]),
            },
            .weights = normalizeWeights4(s.weights),
        },
        .qdef => |s| .{
            .joints = .{
                clampJoint(s.bones[0]),
                clampJoint(s.bones[1]),
                clampJoint(s.bones[2]),
                clampJoint(s.bones[3]),
            },
            .weights = normalizeWeights4(s.weights),
        },
    };
}

fn emptyTestModel(allocator: std.mem.Allocator) pmx.PmxModel {
    return .{
        .arena = std.heap.ArenaAllocator.init(allocator),
        .version = 2.1,
        .name_jp = "test",
        .name_en = "test",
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

test "fromPmx trims trailing indices, clamps submeshes, normalizes paths and weights" {
    var model = emptyTestModel(std.testing.allocator);
    defer model.deinit();

    var verts = [_]pmx.Vertex{
        .{
            .position = .{ 0.0, 0.0, 10.0 },
            .normal = .{ 0.0, 0.0, 1.0 },
            .uv = .{ 0.0, 0.0 },
            .additional_uv = @splat(.{ 0, 0, 0, 0 }),
            .skinning = .{ .bdef4 = .{
                .bones = .{ 0, 1, 2, -1 },
                .weights = .{ 1.0, 1.0, 2.0, 0.0 },
            } },
            .edge_scale = 1.0,
        },
        .{
            .position = .{ 10.0, 0.0, 0.0 },
            .normal = .{ 0.0, 1.0, 0.0 },
            .uv = .{ 1.0, 0.0 },
            .additional_uv = @splat(.{ 0, 0, 0, 0 }),
            .skinning = .{ .bdef1 = .{ .bone = 0 } },
            .edge_scale = 1.0,
        },
        .{
            .position = .{ 0.0, 10.0, 0.0 },
            .normal = .{ 0.0, 1.0, 0.0 },
            .uv = .{ 0.0, 1.0 },
            .additional_uv = @splat(.{ 0, 0, 0, 0 }),
            .skinning = .{ .sdef = .{
                .bones = .{ 0, 1 },
                .weight0 = 0.5,
                .c = .{ 1.0, 2.0, 3.0 },
                .r0 = .{ 0.0, 0.0, 0.0 },
                .r1 = .{ 2.0, 0.0, 0.0 },
            } },
            .edge_scale = 1.0,
        },
    };
    var raw_indices = [_]u32{ 0, 1, 2, 1, 2 };
    var raw_textures = [_][]const u8{"tex\\body.png"};
    var raw_materials = [_]pmx.Material{
        .{
            .name_jp = "body",
            .name_en = "body",
            .diffuse = .{ 1.0, 1.0, 1.0, 1.0 },
            .specular = .{ 0.5, 0.5, 0.5 },
            .specular_power = 5.0,
            .ambient = .{ 0.5, 0.5, 0.5 },
            .flags = .{},
            .edge_color = .{ 0.0, 0.0, 0.0, 1.0 },
            .edge_size = 1.0,
            .texture_index = 0,
            .sphere_index = -1,
            .sphere_mode = .none,
            .shared_toon = true,
            .toon_index = 0,
            .memo = "",
            .index_count = 6,
        },
        .{
            .name_jp = "glass",
            .name_en = "glass",
            .diffuse = .{ 1.0, 1.0, 1.0, 0.5 },
            .specular = .{ 0.5, 0.5, 0.5 },
            .specular_power = 5.0,
            .ambient = .{ 0.5, 0.5, 0.5 },
            .flags = .{},
            .edge_color = .{ 0.0, 0.0, 0.0, 1.0 },
            .edge_size = 0.0,
            .texture_index = 0,
            .sphere_index = -1,
            .sphere_mode = .none,
            .shared_toon = false,
            .toon_index = -1,
            .memo = "",
            .index_count = 3,
        },
    };
    model.vertices = &verts;
    model.indices = &raw_indices;
    model.textures = &raw_textures;
    model.materials = &raw_materials;

    var converted = try fromPmx(std.testing.allocator, &model, "assets/mmd");
    defer converted.deinit();

    // Non-multiple-of-3 tail dropped and winding flipped.
    try std.testing.expectEqual(@as(usize, 3), converted.indices.len);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 1 }, converted.indices);

    // Submesh index counts clamped to available indices.
    try std.testing.expectEqual(@as(u32, 0), converted.submeshes[0].first_index);
    try std.testing.expectEqual(@as(u32, 3), converted.submeshes[0].index_count);
    try std.testing.expectEqual(@as(u32, 3), converted.submeshes[1].first_index);
    try std.testing.expectEqual(@as(u32, 0), converted.submeshes[1].index_count);

    // Textured opaque material stays opaque; translucent material uses blend.
    try std.testing.expectEqual(asset.AlphaMode.@"opaque", converted.materials[0].alpha_mode);
    try std.testing.expectEqual(asset.AlphaMode.blend, converted.materials[1].alpha_mode);

    // Backslash normalized to forward slash and sRGB color space set.
    try std.testing.expectEqual(asset.TextureColorSpace.srgb, converted.textures[0].color_space);
    try std.testing.expectEqualStrings(
        "assets/mmd/tex/body.png",
        converted.textures[0].data.file_path,
    );

    // BDEF4 weights normalized.
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), converted.vertices[0].weights[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), converted.vertices[0].weights[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.50), converted.vertices[0].weights[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), converted.vertices[0].weights[3], 1e-5);

    // Z mirrored into RH meters and SDEF table populated.
    try std.testing.expectApproxEqAbs(
        -10.0 * mmd_to_meters,
        converted.vertices[0].position[2],
        1e-5,
    );
    try std.testing.expectEqual(@as(usize, 3), converted.sdef_vertices.len);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), converted.sdef_vertices[2].c_flag[3], 1e-5);
}

test "fromPmxWithOptions respects alpha mode override" {
    var model = emptyTestModel(std.testing.allocator);
    defer model.deinit();

    var raw_materials = [_]pmx.Material{.{
        .name_jp = "hair",
        .name_en = "hair",
        .diffuse = .{ 1.0, 1.0, 1.0, 1.0 },
        .specular = .{ 0.0, 0.0, 0.0 },
        .specular_power = 1.0,
        .ambient = .{ 0.5, 0.5, 0.5 },
        .flags = .{},
        .edge_color = .{ 0, 0, 0, 0 },
        .edge_size = 0.0,
        .texture_index = -1,
        .sphere_index = -1,
        .sphere_mode = .none,
        .shared_toon = false,
        .toon_index = -1,
        .memo = "",
        .index_count = 0,
    }};
    model.materials = &raw_materials;

    var converted = try fromPmxWithOptions(
        std.testing.allocator,
        &model,
        "",
        .{ .alpha_mode_override = .mask },
    );
    defer converted.deinit();

    try std.testing.expectEqual(asset.AlphaMode.mask, converted.materials[0].alpha_mode);
}
