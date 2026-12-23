const std = @import("std");
const zmesh = @import("zmesh");
const zmath = @import("zmath");
const cgltf = zmesh.io.zcgltf;
const asset = @import("../core/asset.zig");
const gltf_anim = @import("../anim/gltf_anim.zig");

const max_node_depth: usize = 128;

pub const LoadError = error{
    ParseFailed,
    LoadBuffersFailed,
    OutOfMemory,
};

pub const LoadedGltf = struct {
    asset: asset.AssetData,
    rig: ?gltf_anim.GltfRig,

    pub fn deinit(self: *LoadedGltf) void {
        if (self.rig) |*r| r.deinit();
        self.asset.deinit();
        self.* = undefined;
    }
};

/// Loads a .glb or .gltf file in a single parse pass, extracting mesh data and optional rig.
pub fn loadFile(gpa: std.mem.Allocator, path: []const u8) LoadError!LoadedGltf {
    const path_z = try gpa.dupeSentinel(u8, path, 0);
    defer gpa.free(path_z);

    const data = cgltf.parseAndLoadFile(path_z) catch return LoadError.ParseFailed;
    defer cgltf.freeData(data);

    const resource_dir = std.fs.path.dirname(path) orelse "";
    var asset_data = try fromCgltf(gpa, data, resource_dir);
    errdefer asset_data.deinit();

    const rig = try gltf_anim.GltfRig.fromCgltf(gpa, data);
    return .{
        .asset = asset_data,
        .rig = rig,
    };
}

/// Converts an already-parsed cgltf.Data into AssetData.
pub fn fromCgltf(
    gpa: std.mem.Allocator,
    data: *cgltf.Data,
    resource_dir: []const u8,
) LoadError!asset.AssetData {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const alloc = arena.allocator();

    const image_count = data.images_count;
    const textures = try alloc.alloc(asset.TextureSource, image_count);
    if (data.images) |imgs| {
        for (0..image_count) |i| {
            const img = imgs[i];
            if (img.buffer_view) |bv| {
                if (bv.buffer.data) |raw_ptr| {
                    const base_ptr: [*]const u8 = @ptrCast(raw_ptr);
                    const slice = base_ptr[bv.offset .. bv.offset + bv.size];
                    textures[i] = .{
                        .data = .{ .encoded_bytes = try alloc.dupe(u8, slice) },
                        .color_space = .srgb,
                    };
                } else {
                    textures[i] = .{
                        .data = .{ .encoded_bytes = &.{} },
                        .color_space = .srgb,
                    };
                }
            } else if (img.uri) |uri_c| {
                const uri = std.mem.span(uri_c);
                if (std.mem.startsWith(u8, uri, "data:")) {
                    const decoded = try decodeDataUri(alloc, uri);
                    textures[i] = .{
                        .data = .{ .encoded_bytes = decoded orelse &.{} },
                        .color_space = .srgb,
                    };
                } else {
                    const full = if (resource_dir.len > 0)
                        try std.fs.path.join(alloc, &.{ resource_dir, uri })
                    else
                        try alloc.dupe(u8, uri);
                    textures[i] = .{
                        .data = .{ .file_path = full },
                        .color_space = .srgb,
                    };
                }
            } else {
                textures[i] = .{
                    .data = .{ .encoded_bytes = &.{} },
                    .color_space = .srgb,
                };
            }
        }
    }

    const mat_count = data.materials_count;
    const materials = try alloc.alloc(asset.Material, mat_count + 1);
    if (data.materials) |mats| {
        for (0..mat_count) |i| {
            const m = mats[i];
            const pbr = m.pbr_metallic_roughness;
            const albedo_idx = findTextureImageIndex(data, pbr.base_color_texture.texture);
            const normal_idx = findTextureImageIndex(data, m.normal_texture.texture);
            const mr_idx = findTextureImageIndex(data, pbr.metallic_roughness_texture.texture);
            const occ_idx = findTextureImageIndex(data, m.occlusion_texture.texture);
            const emissive_idx = findTextureImageIndex(data, m.emissive_texture.texture);

            if (normal_idx) |idx| textures[idx].color_space = .linear;
            if (mr_idx) |idx| textures[idx].color_space = .linear;
            if (occ_idx) |idx| textures[idx].color_space = .linear;
            if (albedo_idx) |idx| textures[idx].color_space = .srgb;
            if (emissive_idx) |idx| textures[idx].color_space = .srgb;

            const alpha_mode: asset.AlphaMode = switch (m.alpha_mode) {
                .@"opaque" => .@"opaque",
                .mask => .mask,
                .blend => .blend,
            };
            materials[i] = .{
                .name = if (m.name) |n| try alloc.dupe(u8, std.mem.span(n)) else "",
                .shading = if (m.unlit != 0) .unlit else .pbr,
                .alpha_mode = alpha_mode,
                .alpha_cutoff = m.alpha_cutoff,
                .double_sided = m.double_sided != 0,
                .base_color = pbr.base_color_factor,
                .emissive_color = m.emissive_factor,
                .metallic = pbr.metallic_factor,
                .roughness = pbr.roughness_factor,
                .albedo_texture = albedo_idx,
                .normal_texture = normal_idx,
                .metallic_roughness_texture = mr_idx,
                .occlusion_texture = occ_idx,
                .emissive_texture = emissive_idx,
            };
        }
    }
    materials[mat_count] = .{ .name = "default", .shading = .pbr };

    var vertices: std.ArrayList(asset.Vertex) = .empty;
    var indices: std.ArrayList(u32) = .empty;
    var submeshes: std.ArrayList(asset.Submesh) = .empty;

    const active_scene: ?*const cgltf.Scene = if (data.scene) |sc|
        sc
    else if (data.scenes_count > 0 and data.scenes != null)
        &data.scenes.?[0]
    else
        null;

    if (active_scene) |scene| {
        if (scene.nodes) |roots| {
            for (0..scene.nodes_count) |ri| {
                try traverseNode(
                    alloc,
                    data,
                    roots[ri],
                    zmath.identity(),
                    @intCast(mat_count),
                    &vertices,
                    &indices,
                    &submeshes,
                    0,
                );
            }
        }
    } else if (data.nodes) |nodes| {
        for (0..data.nodes_count) |ni| {
            const node = &nodes[ni];
            if (node.parent != null) continue;
            try traverseNode(
                alloc,
                data,
                node,
                zmath.identity(),
                @intCast(mat_count),
                &vertices,
                &indices,
                &submeshes,
                0,
            );
        }
    }

    const bones = try extractBones(alloc, data);
    const verts_owned = try vertices.toOwnedSlice(alloc);
    const inds_owned = try indices.toOwnedSlice(alloc);
    const subs_owned = try submeshes.toOwnedSlice(alloc);

    return .{
        .arena = arena,
        .name = "gltf",
        .vertices = verts_owned,
        .indices = inds_owned,
        .materials = materials,
        .submeshes = subs_owned,
        .textures = textures,
        .bones = bones,
        .bounds = asset.AssetData.computeBounds(verts_owned),
    };
}

fn traverseNode(
    alloc: std.mem.Allocator,
    data: *cgltf.Data,
    node: *const cgltf.Node,
    parent_world: zmath.Mat,
    default_mat: u32,
    vertices: *std.ArrayList(asset.Vertex),
    indices: *std.ArrayList(u32),
    submeshes: *std.ArrayList(asset.Submesh),
    depth: usize,
) !void {
    if (depth >= max_node_depth) return;

    const local_col = node.transformLocal();
    const local_mat = zmath.loadMat(&local_col);
    const world_mat = zmath.mul(local_mat, parent_world);

    if (node.mesh) |mesh| {
        // Skinned meshes are deformed by joint matrices; keep vertices in bind space.
        const bake_mat = if (node.skin != null) zmath.identity() else world_mat;
        const det3 = matrixDet3(bake_mat);
        const flip_winding = det3 < 0.0;
        const normal_mat = if (@abs(det3) > 1e-10)
            zmath.transpose(zmath.inverse(bake_mat))
        else
            zmath.identity();

        for (0..mesh.primitives_count) |pi| {
            const prim = &mesh.primitives[pi];
            if (prim.type != .triangles) continue;
            try appendPrimitive(
                alloc,
                data,
                prim,
                bake_mat,
                normal_mat,
                flip_winding,
                default_mat,
                vertices,
                indices,
                submeshes,
            );
        }
    }

    if (node.children) |children| {
        for (0..node.children_count) |ci| {
            try traverseNode(
                alloc,
                data,
                children[ci],
                world_mat,
                default_mat,
                vertices,
                indices,
                submeshes,
                depth + 1,
            );
        }
    }
}

fn extractBones(alloc: std.mem.Allocator, data: *const cgltf.Data) ![]asset.Bone {
    if (data.skins_count == 0 or data.skins == null) return &.{};
    const skin = &data.skins.?[0];
    const bone_count = skin.joints_count;
    const bones = try alloc.alloc(asset.Bone, bone_count);

    var joint_map: std.AutoHashMapUnmanaged(*const cgltf.Node, i32) = .empty;
    try joint_map.ensureTotalCapacity(alloc, @intCast(bone_count));
    for (0..bone_count) |bi| {
        joint_map.putAssumeCapacity(skin.joints[bi], @intCast(bi));
    }

    for (0..bone_count) |bi| {
        const jnode = skin.joints[bi];
        const name = if (jnode.name) |nm| try alloc.dupe(u8, std.mem.span(nm)) else "";

        var parent_idx: i32 = -1;
        var cur_parent = jnode.parent;
        var steps: usize = 0;
        while (cur_parent) |p| : (steps += 1) {
            if (steps >= max_node_depth) break;
            if (joint_map.get(p)) |found| {
                parent_idx = found;
                break;
            }
            cur_parent = p.parent;
        }

        const rest_pos: [3]f32 = if (jnode.has_matrix != 0)
            .{ jnode.matrix[12], jnode.matrix[13], jnode.matrix[14] }
        else if (jnode.has_translation != 0)
            jnode.translation
        else
            .{ 0, 0, 0 };

        bones[bi] = .{
            .name = name,
            .parent_index = parent_idx,
            .rest_position = rest_pos,
        };
    }
    return bones;
}

fn decodeDataUri(alloc: std.mem.Allocator, uri: []const u8) !?[]u8 {
    const marker = ";base64,";
    const idx = std.mem.indexOf(u8, uri, marker) orelse return null;
    const payload = uri[idx + marker.len ..];
    if (payload.len == 0) return null;
    const decoded_len = std.base64.standard.Decoder.calcSizeForSlice(payload) catch return null;
    const out = try alloc.alloc(u8, decoded_len);
    std.base64.standard.Decoder.decode(out, payload) catch return null;
    return out;
}

fn matrixDet3(m: zmath.Mat) f32 {
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
        m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
        m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}

fn findTextureImageIndex(data: *cgltf.Data, tex: ?*cgltf.Texture) ?u32 {
    const t = tex orelse return null;
    const img = t.image orelse return null;
    const base = data.images orelse return null;
    const offset = (@intFromPtr(img) - @intFromPtr(base)) / @sizeOf(cgltf.Image);
    if (offset >= data.images_count) return null;
    return @intCast(offset);
}

fn findMaterialIndex(data: *cgltf.Data, mat: ?*cgltf.Material, fallback: u32) u32 {
    const m = mat orelse return fallback;
    const base = data.materials orelse return fallback;
    const offset = (@intFromPtr(m) - @intFromPtr(base)) / @sizeOf(cgltf.Material);
    if (offset >= data.materials_count) return fallback;
    return @intCast(offset);
}

fn appendPrimitive(
    alloc: std.mem.Allocator,
    data: *cgltf.Data,
    prim: *const cgltf.Primitive,
    world_mat: zmath.Mat,
    normal_mat: zmath.Mat,
    flip_winding: bool,
    default_mat: u32,
    vertices: *std.ArrayList(asset.Vertex),
    indices: *std.ArrayList(u32),
    submeshes: *std.ArrayList(asset.Submesh),
) !void {
    var pos_acc: ?*const cgltf.Accessor = null;
    var norm_acc: ?*const cgltf.Accessor = null;
    var uv_acc: ?*const cgltf.Accessor = null;
    var tangent_acc: ?*const cgltf.Accessor = null;
    var joints_acc: ?*const cgltf.Accessor = null;
    var weights_acc: ?*const cgltf.Accessor = null;

    for (0..prim.attributes_count) |ai| {
        const attr = prim.attributes[ai];
        switch (attr.type) {
            .position => pos_acc = attr.data,
            .normal => norm_acc = attr.data,
            .tangent => tangent_acc = attr.data,
            .texcoord => if (attr.index == 0) {
                uv_acc = attr.data;
            },
            .joints => if (attr.index == 0) {
                joints_acc = attr.data;
            },
            .weights => if (attr.index == 0) {
                weights_acc = attr.data;
            },
            else => {},
        }
    }
    const pos = pos_acc orelse return;
    const vert_count = pos.count;
    const base_vertex: u32 = @intCast(vertices.items.len);

    try vertices.ensureUnusedCapacity(alloc, vert_count);
    for (0..vert_count) |vi| {
        var p: [3]f32 = .{ 0, 0, 0 };
        _ = pos.readFloat(vi, &p);
        const wp = zmath.mul(zmath.f32x4(p[0], p[1], p[2], 1.0), world_mat);

        var n: [3]f32 = .{ 0, 1, 0 };
        if (norm_acc) |na| _ = na.readFloat(vi, &n);
        const wn_raw = zmath.mul(zmath.f32x4(n[0], n[1], n[2], 0.0), normal_mat);
        const wn = if (zmath.lengthSq3(wn_raw)[0] > 1e-8)
            zmath.normalize3(wn_raw)
        else
            zmath.f32x4(0, 1, 0, 0);

        var uv: [2]f32 = .{ 0, 0 };
        if (uv_acc) |ua| _ = ua.readFloat(vi, &uv);

        var tangent: [4]f32 = .{ 0, 0, 0, 0 };
        if (tangent_acc) |ta| {
            var t_raw: [4]f32 = .{ 1, 0, 0, 1 };
            _ = ta.readFloat(vi, &t_raw);
            const wt_raw = zmath.mul(zmath.f32x4(t_raw[0], t_raw[1], t_raw[2], 0.0), world_mat);
            if (zmath.lengthSq3(wt_raw)[0] > 1e-8) {
                const wt = zmath.normalize3(wt_raw);
                const sign = if (flip_winding) -t_raw[3] else t_raw[3];
                tangent = .{ wt[0], wt[1], wt[2], sign };
            }
        }

        var joints: [4]u16 = .{ 0, 0, 0, 0 };
        var weights: [4]f32 = .{ 1.0, 0.0, 0.0, 0.0 };
        if (joints_acc) |ja| {
            var j_u32: [4]u32 = .{ 0, 0, 0, 0 };
            _ = ja.readUint(vi, &j_u32);
            joints = .{
                @intCast(@min(j_u32[0], std.math.maxInt(u16))),
                @intCast(@min(j_u32[1], std.math.maxInt(u16))),
                @intCast(@min(j_u32[2], std.math.maxInt(u16))),
                @intCast(@min(j_u32[3], std.math.maxInt(u16))),
            };
        }
        if (weights_acc) |wa| {
            _ = wa.readFloat(vi, &weights);
        }

        vertices.appendAssumeCapacity(.{
            .position = .{ wp[0], wp[1], wp[2] },
            .normal = .{ wn[0], wn[1], wn[2] },
            .uv = uv,
            .tangent = tangent,
            .joints = joints,
            .weights = weights,
        });
    }

    const first_index: u32 = @intCast(indices.items.len);
    const raw_idx_count: usize = if (prim.indices) |ia| ia.count else vert_count;
    const tri_count = raw_idx_count / 3;
    const idx_count: u32 = @intCast(tri_count * 3);
    try indices.ensureUnusedCapacity(alloc, idx_count);

    for (0..tri_count) |ti| {
        const base = ti * 3;
        const idx0: u32 = base_vertex + @as(u32, @intCast(if (prim.indices) |ia|
            ia.readIndex(base)
        else
            base));
        const idx1: u32 = base_vertex + @as(u32, @intCast(if (prim.indices) |ia|
            ia.readIndex(base + 1)
        else
            base + 1));
        const idx2: u32 = base_vertex + @as(u32, @intCast(if (prim.indices) |ia|
            ia.readIndex(base + 2)
        else
            base + 2));

        indices.appendAssumeCapacity(idx0);
        if (flip_winding) {
            indices.appendAssumeCapacity(idx2);
            indices.appendAssumeCapacity(idx1);
        } else {
            indices.appendAssumeCapacity(idx1);
            indices.appendAssumeCapacity(idx2);
        }
    }

    try submeshes.append(alloc, .{
        .first_index = first_index,
        .index_count = idx_count,
        .material_index = findMaterialIndex(data, prim.material, default_mat),
    });
}

test "gltf loader handles active scene, negative det winding flip, data URIs, and bone parents" {
    zmesh.init(std.testing.allocator);
    defer zmesh.deinit();

    // 3 vertices (9 floats = 36 bytes) + 3 u16 indices (6 bytes) = 42 bytes.
    var bin: [42]u8 = undefined;
    const positions = [_]f32{ 0, 0, 0, 1, 0, 0, 0, 1, 0 };
    @memcpy(bin[0..36], std.mem.asBytes(&positions));
    const tris = [_]u16{ 0, 1, 2 };
    @memcpy(bin[36..42], std.mem.asBytes(&tris));

    const gltf_json =
        \\{
        \\  "asset": { "version": "2.0" },
        \\  "scene": 0,
        \\  "scenes": [ { "nodes": [0] }, { "nodes": [1] } ],
        \\  "nodes": [
        \\    { "mesh": 0, "scale": [-1, 1, 1], "children": [2] },
        \\    { "mesh": 0 },
        \\    { "name": "root_joint", "translation": [0, 1, 0], "children": [3] },
        \\    { "name": "child_joint", "translation": [0, 2, 0] }
        \\  ],
        \\  "skins": [ { "joints": [2, 3] } ],
        \\  "images": [
        \\    { "uri": "data:image/png;base64,AQID" },
        \\    { "uri": "data:text/plain,invalid" },
        \\    { "uri": "occ.png" }
        \\  ],
        \\  "textures": [ { "source": 0 }, { "source": 1 }, { "source": 2 } ],
        \\  "materials": [ {
        \\    "name": "mat0",
        \\    "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } },
        \\    "normalTexture": { "index": 1 },
        \\    "occlusionTexture": { "index": 2 }
        \\  } ],
        \\  "meshes": [ { "primitives": [ {
        \\    "attributes": { "POSITION": 0 },
        \\    "indices": 1,
        \\    "material": 0
        \\  } ] } ],
        \\  "buffers": [ { "byteLength": 42 } ],
        \\  "bufferViews": [
        \\    { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
        \\    { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
        \\  ],
        \\  "accessors": [
        \\    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
        \\    { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
        \\  ]
        \\}
    ;

    const data = try cgltf.parse(.{}, gltf_json);
    defer cgltf.freeData(data);
    data.buffers.?[0].data = @ptrCast(&bin);

    var loaded = try fromCgltf(std.testing.allocator, data, "models");
    defer loaded.deinit();

    // Only scene 0's node is traversed (1 submesh, not 2).
    try std.testing.expectEqual(@as(usize, 1), loaded.submeshes.len);
    // Negative scale determinant flips winding from (0, 1, 2) to (0, 2, 1).
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 1 }, loaded.indices);

    // Texture color spaces and data: URI handling.
    try std.testing.expectEqual(asset.TextureColorSpace.srgb, loaded.textures[0].color_space);
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3 }, loaded.textures[0].data.encoded_bytes);
    try std.testing.expectEqual(asset.TextureColorSpace.linear, loaded.textures[1].color_space);
    try std.testing.expectEqual(@as(usize, 0), loaded.textures[1].data.encoded_bytes.len);
    try std.testing.expectEqual(asset.TextureColorSpace.linear, loaded.textures[2].color_space);
    try std.testing.expectEqualStrings("models/occ.png", loaded.textures[2].data.file_path);

    // Occlusion texture wired on material.
    try std.testing.expectEqual(@as(?u32, 2), loaded.materials[0].occlusion_texture);

    // Bone parent indices resolved from skin joint hierarchy.
    try std.testing.expectEqual(@as(usize, 2), loaded.bones.len);
    try std.testing.expectEqual(@as(i32, -1), loaded.bones[0].parent_index);
    try std.testing.expectEqual(@as(i32, 0), loaded.bones[1].parent_index);
}
