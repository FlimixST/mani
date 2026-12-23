const std = @import("std");
const zmath = @import("zmath");
const zmmd = @import("zmmd");
const pmx = zmmd.pmx;
const vmd = zmmd.vmd;
const vpd = zmmd.vpd;
const asset = @import("../core/asset.zig");
const skel_mod = @import("skeleton.zig");

const max_group_depth: usize = 8;

pub const MorphDataOwned = union(enum) {
    vertex,
    uv,
    group: []const pmx.GroupMorphOffset,
    flip: []const pmx.GroupMorphOffset,
    bone: []const pmx.BoneMorphOffset,
    material: []const pmx.MaterialMorphOffset,
    other,
};

pub const OwnedMorph = struct {
    name_jp: []const u8,
    name_en: []const u8,
    data: MorphDataOwned,
};

pub const MorphTrack = struct {
    morph_index: usize,
    frames: []vmd.MorphFrame,
};

pub const VmdMorphClip = struct {
    arena: std.heap.ArenaAllocator,
    tracks: []MorphTrack,

    /// Merges morph tracks from multiple VMD motions (e.g. body + lip-sync + eye).
    pub fn initFromSlice(
        gpa: std.mem.Allocator,
        state: *const MorphState,
        motions: []const vmd.VmdMotion,
    ) !VmdMorphClip {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const alloc = arena.allocator();

        var buckets = try alloc.alloc(std.ArrayList(vmd.MorphFrame), state.morphs.len);
        for (buckets) |*b| b.* = .empty;

        for (motions) |motion| {
            for (motion.morph_frames) |mf| {
                const idx = state.findMorph(mf.morph_name) orelse continue;
                try buckets[idx].append(alloc, mf);
            }
        }

        var tracks: std.ArrayList(MorphTrack) = .empty;
        for (buckets, 0..) |*b, idx| {
            if (b.items.len == 0) continue;
            std.mem.sort(vmd.MorphFrame, b.items, {}, struct {
                fn lessThan(_: void, a: vmd.MorphFrame, c: vmd.MorphFrame) bool {
                    return a.frame < c.frame;
                }
            }.lessThan);
            try tracks.append(alloc, .{
                .morph_index = idx,
                .frames = try b.toOwnedSlice(alloc),
            });
        }

        return .{
            .arena = arena,
            .tracks = try tracks.toOwnedSlice(alloc),
        };
    }

    pub fn deinit(self: *VmdMorphClip) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

pub const MorphState = struct {
    arena: std.heap.ArenaAllocator,
    morphs: []OwnedMorph,
    weights: []f32,
    effective_weights: []f32,
    last_vertex_weights: []f32,
    last_material_weights: []f32,
    groups_dirty: bool = true,
    name_map: std.StringHashMapUnmanaged(usize) = .empty,

    /// Builds an owning MorphState from a PMX model; the model may be freed afterward.
    pub fn initFromPmx(gpa: std.mem.Allocator, model: *const pmx.PmxModel) !MorphState {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const alloc = arena.allocator();

        const count = model.morphs.len;
        const owned_morphs = try alloc.alloc(OwnedMorph, count);
        const weights = try alloc.alloc(f32, count);
        @memset(weights, 0.0);

        const effective = try alloc.alloc(f32, count);
        @memset(effective, 0.0);

        const last_v = try alloc.alloc(f32, count);
        @memset(last_v, -1.0);

        const last_m = try alloc.alloc(f32, count);
        @memset(last_m, -1.0);

        var name_map: std.StringHashMapUnmanaged(usize) = .empty;
        try name_map.ensureTotalCapacity(alloc, @intCast(count * 2));

        for (model.morphs, 0..) |m, i| {
            const name_jp = if (m.name_jp.len > 0) try alloc.dupe(u8, m.name_jp) else "";
            const name_en = if (m.name_en.len > 0) try alloc.dupe(u8, m.name_en) else "";
            const data_owned: MorphDataOwned = switch (m.data) {
                .vertex => .vertex,
                .uv => .uv,
                .group => |entries| .{ .group = try alloc.dupe(pmx.GroupMorphOffset, entries) },
                .flip => |entries| .{ .flip = try alloc.dupe(pmx.GroupMorphOffset, entries) },
                .bone => |entries| .{ .bone = try alloc.dupe(pmx.BoneMorphOffset, entries) },
                .material => |entries| .{
                    .material = try alloc.dupe(pmx.MaterialMorphOffset, entries),
                },
                else => .other,
            };
            owned_morphs[i] = .{
                .name_jp = name_jp,
                .name_en = name_en,
                .data = data_owned,
            };
            if (name_jp.len > 0) name_map.putAssumeCapacity(name_jp, i);
            if (name_en.len > 0) name_map.putAssumeCapacity(name_en, i);
        }

        return .{
            .arena = arena,
            .morphs = owned_morphs,
            .weights = weights,
            .effective_weights = effective,
            .last_vertex_weights = last_v,
            .last_material_weights = last_m,
            .name_map = name_map,
        };
    }

    pub fn deinit(self: *MorphState) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn findMorph(self: *const MorphState, name: []const u8) ?usize {
        return self.name_map.get(name);
    }

    pub fn clearWeights(self: *MorphState) void {
        @memset(self.weights, 0.0);
        self.groups_dirty = true;
    }

    pub fn setWeight(self: *MorphState, name: []const u8, weight: f32) void {
        const idx = self.findMorph(name) orelse return;
        self.weights[idx] = weight;
        self.groups_dirty = true;
    }

    pub fn applyVpd(self: *MorphState, pose: *const vpd.VpdPose) void {
        for (pose.morphs) |mp| {
            const idx = self.findMorph(mp.morph_name) orelse continue;
            self.weights[idx] = mp.weight;
        }
        self.groups_dirty = true;
    }

    pub fn sampleVmd(self: *MorphState, clip: *const VmdMorphClip, time_seconds: f32) void {
        const frame_f = @max(time_seconds, 0.0) * vmd.fps;
        for (clip.tracks) |track| {
            const frames = track.frames;
            if (frames.len == 0) continue;

            var lo: usize = 0;
            var hi: usize = frames.len;
            while (lo + 1 < hi) {
                const mid = lo + (hi - lo) / 2;
                if (@as(f32, @floatFromInt(frames[mid].frame)) <= frame_f) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }

            var w = frames[lo].weight;
            if (lo + 1 < frames.len) {
                const a = frames[lo];
                const b = frames[lo + 1];
                if (b.frame > a.frame) {
                    const span: f32 = @floatFromInt(b.frame - a.frame);
                    const t = std.math.clamp(
                        (frame_f - @as(f32, @floatFromInt(a.frame))) / span,
                        0.0,
                        1.0,
                    );
                    w = a.weight + (b.weight - a.weight) * t;
                }
            }
            self.weights[track.morph_index] = w;
        }
        self.groups_dirty = true;
    }

    fn expandGroupWeights(self: *MorphState) void {
        if (!self.groups_dirty) return;
        @memset(self.effective_weights, 0.0);
        for (self.morphs, 0..) |_, i| {
            const w = self.weights[i];
            if (@abs(w) < 1e-5) continue;
            self.accumulateMorphWeight(i, w, 0);
        }
        self.groups_dirty = false;
    }

    fn accumulateMorphWeight(self: *MorphState, idx: usize, weight: f32, depth: usize) void {
        if (idx >= self.morphs.len or depth >= max_group_depth) return;
        const m = self.morphs[idx];
        switch (m.data) {
            .group => |entries| {
                self.effective_weights[idx] += weight;
                for (entries) |entry| {
                    if (entry.morph_index < 0) continue;
                    const child: usize = @intCast(entry.morph_index);
                    if (child == idx or child >= self.morphs.len) continue;
                    const child_w = weight * entry.weight;
                    if (@abs(child_w) < 1e-5) continue;
                    self.accumulateMorphWeight(child, child_w, depth + 1);
                }
            },
            .flip => |entries| {
                self.effective_weights[idx] += weight;
                if (entries.len == 0 or weight <= 0.0) return;
                const scaled = @floor(weight * @as(f32, @floatFromInt(entries.len)));
                const clamped: usize = @min(
                    @as(usize, @intFromFloat(@max(scaled, 0.0))),
                    entries.len - 1,
                );
                const entry = entries[clamped];
                if (entry.morph_index < 0) return;
                const child: usize = @intCast(entry.morph_index);
                if (child == idx or child >= self.morphs.len) return;
                self.accumulateMorphWeight(child, entry.weight, depth + 1);
            },
            else => {
                self.effective_weights[idx] += weight;
            },
        }
    }

    /// Applies PMX bone morphs (translation and rotation offsets) onto the skeleton.
    pub fn applyToSkeleton(self: *MorphState, skel: *skel_mod.Skeleton) void {
        self.expandGroupWeights();
        const s = zmmd.mmd_to_meters;
        for (self.morphs, 0..) |m, i| {
            const w = self.effective_weights[i];
            if (@abs(w) < 1e-5) continue;
            if (m.data != .bone) continue;
            for (m.data.bone) |bm| {
                if (bm.bone_index < 0) continue;
                const bidx: usize = @intCast(bm.bone_index);
                if (bidx >= skel.bones.len) continue;
                const bone = &skel.bones[bidx];
                bone.local_pos = bone.local_pos + zmath.f32x4(
                    bm.translation[0] * s * w,
                    bm.translation[1] * s * w,
                    -bm.translation[2] * s * w,
                    0.0,
                );
                const raw_q = zmath.f32x4(
                    -bm.rotation[0],
                    -bm.rotation[1],
                    bm.rotation[2],
                    bm.rotation[3],
                );
                if (zmath.lengthSq4(raw_q)[0] > 1e-8) {
                    const target_q = zmath.normalize4(raw_q);
                    const delta_q = skel_mod.quatScaleAngle(target_q, w);
                    bone.local_rot = zmath.normalize4(zmath.qmul(bone.local_rot, delta_q));
                }
            }
        }
    }

    /// Expands group morphs and returns effective weights if any vertex or UV morph changed.
    pub fn syncVertexWeights(self: *MorphState) ?[]const f32 {
        self.expandGroupWeights();
        var changed = false;
        for (self.morphs, 0..) |m, i| {
            if (m.data == .vertex or m.data == .uv) {
                if (@abs(self.effective_weights[i] - self.last_vertex_weights[i]) > 1e-4) {
                    changed = true;
                    break;
                }
            }
        }
        if (!changed) return null;
        @memcpy(self.last_vertex_weights, self.effective_weights);
        return self.effective_weights;
    }

    /// Applies PMX material morphs (multiply and additive) into dst_materials.
    pub fn applyToMaterials(
        self: *MorphState,
        base_materials: []const asset.Material,
        dst_materials: []asset.Material,
    ) bool {
        std.debug.assert(base_materials.len == dst_materials.len);
        self.expandGroupWeights();

        var changed = false;
        for (self.morphs, 0..) |m, i| {
            if (m.data == .material) {
                if (@abs(self.effective_weights[i] - self.last_material_weights[i]) > 1e-4) {
                    changed = true;
                    break;
                }
            }
        }
        if (!changed) return false;
        @memcpy(self.last_material_weights, self.effective_weights);

        @memcpy(dst_materials, base_materials);

        // PMX spec applies all multiply morphs before additive morphs.
        for (0..2) |pass| {
            const want_add = pass == 1;
            for (self.morphs, 0..) |m, i| {
                const w = self.effective_weights[i];
                if (@abs(w) < 1e-5) continue;
                if (m.data != .material) continue;
                for (m.data.material) |mo| {
                    const is_add = mo.operation != 0;
                    if (is_add != want_add) continue;

                    var start: usize = 0;
                    var end: usize = dst_materials.len;
                    if (mo.material_index >= 0) {
                        const target_idx: usize = @intCast(mo.material_index);
                        if (target_idx >= dst_materials.len) continue;
                        start = target_idx;
                        end = target_idx + 1;
                    }

                    for (start..end) |mi| {
                        const dst = &dst_materials[mi];
                        if (!is_add) {
                            for (0..4) |c| {
                                dst.base_color[c] *= 1.0 + (mo.diffuse[c] - 1.0) * w;
                                dst.edge_color[c] *= 1.0 + (mo.edge_color[c] - 1.0) * w;
                                dst.tex_mul_factor[c] *= 1.0 + (mo.texture_tint[c] - 1.0) * w;
                                dst.sphere_mul_factor[c] *= 1.0 + (mo.sphere_tint[c] - 1.0) * w;
                                dst.toon_mul_factor[c] *= 1.0 + (mo.toon_tint[c] - 1.0) * w;
                            }
                            for (0..3) |c| {
                                dst.specular_color[c] *= 1.0 + (mo.specular[c] - 1.0) * w;
                                dst.ambient_color[c] *= 1.0 + (mo.ambient[c] - 1.0) * w;
                            }
                            dst.specular_power *= 1.0 + (mo.specular_power - 1.0) * w;
                            dst.edge_size *= 1.0 + (mo.edge_size - 1.0) * w;
                        } else {
                            for (0..4) |c| {
                                dst.base_color[c] += mo.diffuse[c] * w;
                                dst.edge_color[c] += mo.edge_color[c] * w;
                                dst.tex_add_factor[c] += mo.texture_tint[c] * w;
                                dst.sphere_add_factor[c] += mo.sphere_tint[c] * w;
                                dst.toon_add_factor[c] += mo.toon_tint[c] * w;
                            }
                            for (0..3) |c| {
                                dst.specular_color[c] += mo.specular[c] * w;
                                dst.ambient_color[c] += mo.ambient[c] * w;
                            }
                            dst.specular_power += mo.specular_power * w;
                            dst.edge_size += mo.edge_size * zmmd.mmd_to_meters * 0.02 * w;
                        }
                    }
                }
            }
        }

        for (dst_materials, base_materials) |*dst, base| {
            dst.draw_edge = dst.edge_size > 1e-6 and dst.edge_color[3] > 1e-5;
            if (dst.base_color[3] < 0.999) {
                dst.alpha_mode = .blend;
            } else if (base.alpha_mode == .blend) {
                dst.alpha_mode = .@"opaque";
            } else {
                dst.alpha_mode = base.alpha_mode;
            }
        }
        return true;
    }
};

fn emptyTestModel(allocator: std.mem.Allocator) pmx.PmxModel {
    return .{
        .arena = std.heap.ArenaAllocator.init(allocator),
        .version = 2.1,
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

test "morph state expands nested group and flip morphs after PmxModel is freed" {
    var state: MorphState = undefined;
    {
        var model = emptyTestModel(std.testing.allocator);
        defer model.deinit();

        const alloc = model.arena.allocator();
        const v_offsets = try alloc.dupe(pmx.VertexMorphOffset, &.{.{
            .vertex_index = 0,
            .offset = .{ 10, 0, 0 },
        }});
        const inner_group = try alloc.dupe(pmx.GroupMorphOffset, &.{.{
            .morph_index = 0,
            .weight = 0.5,
        }});
        const flip_entries = try alloc.dupe(pmx.GroupMorphOffset, &.{
            .{ .morph_index = 1, .weight = 1.0 },
            .{ .morph_index = 0, .weight = 1.0 },
        });
        const morphs_arr = try alloc.dupe(pmx.Morph, &.{
            .{
                .name_jp = try alloc.dupe(u8, "v0"),
                .name_en = "",
                .panel = 1,
                .data = .{ .vertex = v_offsets },
            },
            .{
                .name_jp = try alloc.dupe(u8, "g1"),
                .name_en = "",
                .panel = 1,
                .data = .{ .group = inner_group },
            },
            .{
                .name_jp = try alloc.dupe(u8, "f2"),
                .name_en = "",
                .panel = 1,
                .data = .{ .flip = flip_entries },
            },
        });
        model.morphs = morphs_arr;

        state = try MorphState.initFromPmx(std.testing.allocator, &model);
    }
    defer state.deinit();

    state.setWeight("f2", 0.25);
    const eff = state.syncVertexWeights().?;
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), eff[0], 1e-5);
}

test "material morph skips out-of-bounds material_index and updates alpha_mode and draw_edge" {
    var model = emptyTestModel(std.testing.allocator);
    defer model.deinit();

    var mat_offsets = [_]pmx.MaterialMorphOffset{
        .{
            .material_index = 99,
            .operation = 0,
            .diffuse = .{ 0, 0, 0, 0 },
            .specular = .{ 1, 1, 1 },
            .specular_power = 1,
            .ambient = .{ 1, 1, 1 },
            .edge_color = .{ 1, 1, 1, 1 },
            .edge_size = 1,
            .texture_tint = .{ 1, 1, 1, 1 },
            .sphere_tint = .{ 1, 1, 1, 1 },
            .toon_tint = .{ 1, 1, 1, 1 },
        },
        .{
            .material_index = 0,
            .operation = 0,
            .diffuse = .{ 1, 1, 1, 0.5 },
            .specular = .{ 1, 1, 1 },
            .specular_power = 1,
            .ambient = .{ 1, 1, 1 },
            .edge_color = .{ 1, 1, 1, 0.0 },
            .edge_size = 0.0,
            .texture_tint = .{ 1, 1, 1, 1 },
            .sphere_tint = .{ 1, 1, 1, 1 },
            .toon_tint = .{ 1, 1, 1, 1 },
        },
    };
    var morphs_arr = [_]pmx.Morph{.{
        .name_jp = "fade",
        .name_en = "",
        .panel = 1,
        .data = .{ .material = &mat_offsets },
    }};
    model.morphs = &morphs_arr;

    var state = try MorphState.initFromPmx(std.testing.allocator, &model);
    defer state.deinit();

    const base_mats = [_]asset.Material{.{
        .alpha_mode = .@"opaque",
        .base_color = .{ 1, 1, 1, 1 },
        .draw_edge = true,
        .edge_size = 0.02,
        .edge_color = .{ 0, 0, 0, 1 },
    }};
    var dst_mats = base_mats;

    state.setWeight("fade", 1.0);
    const updated = state.applyToMaterials(&base_mats, &dst_mats);
    try std.testing.expect(updated);
    try std.testing.expectEqual(asset.AlphaMode.blend, dst_mats[0].alpha_mode);
    try std.testing.expect(!dst_mats[0].draw_edge);
}

test "bone morph supports negative and >1 rotation weights" {
    var model = emptyTestModel(std.testing.allocator);
    defer model.deinit();

    const q_20 = zmath.quatFromAxisAngle(
        zmath.f32x4(0, 0, 1, 0),
        std.math.degreesToRadians(20.0),
    );
    var bone_offsets = [_]pmx.BoneMorphOffset{.{
        .bone_index = 0,
        .translation = .{ 0, 0, 0 },
        .rotation = .{ q_20[0], q_20[1], q_20[2], q_20[3] },
    }};
    var morphs_arr = [_]pmx.Morph{.{
        .name_jp = "twist",
        .name_en = "",
        .panel = 1,
        .data = .{ .bone = &bone_offsets },
    }};
    var bones_arr = [_]pmx.Bone{.{
        .name_jp = "root",
        .name_en = "root",
        .position = .{ 0, 0, 0 },
        .parent_index = -1,
        .layer = 0,
        .flags = .{ .rotatable = true },
        .tail_bone_index = -1,
        .tail_offset = .{ 0, 0, 0 },
        .inherit_parent_index = -1,
        .inherit_weight = 0,
        .fixed_axis = .{ 0, 0, 0 },
        .local_axis_x = .{ 1, 0, 0 },
        .local_axis_z = .{ 0, 0, 1 },
        .external_parent_key = 0,
        .ik = null,
    }};
    model.bones = &bones_arr;
    model.morphs = &morphs_arr;

    var skel = try skel_mod.Skeleton.initFromPmx(std.testing.allocator, &model);
    defer skel.deinit();
    var state = try MorphState.initFromPmx(std.testing.allocator, &model);
    defer state.deinit();

    state.setWeight("twist", 2.0);
    state.applyToSkeleton(&skel);
    const expected_pos = zmath.quatFromAxisAngle(
        zmath.f32x4(0, 0, 1, 0),
        std.math.degreesToRadians(40.0),
    );
    try std.testing.expectApproxEqAbs(expected_pos[2], skel.bones[0].local_rot[2], 1e-4);

    skel.resetPose();
    state.setWeight("twist", -1.5);
    state.applyToSkeleton(&skel);
    const expected_neg = zmath.quatFromAxisAngle(
        zmath.f32x4(0, 0, 1, 0),
        std.math.degreesToRadians(-30.0),
    );
    try std.testing.expectApproxEqAbs(expected_neg[2], skel.bones[0].local_rot[2], 1e-4);
}
