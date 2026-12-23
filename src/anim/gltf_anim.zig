const std = @import("std");
const zmesh = @import("zmesh");
const zmath = @import("zmath");
const cgltf = zmesh.io.zcgltf;

pub const Interpolation = enum(u8) {
    linear = 0,
    step = 1,
    cubic_spline = 2,
};

pub const NodeTrs = struct {
    parent_index: i32,
    rest_t: [3]f32,
    rest_r: [4]f32,
    rest_s: [3]f32,
    has_rest_matrix: bool = false,
    rest_matrix: zmath.Mat = zmath.identity(),
    t: [3]f32,
    r: [4]f32,
    s: [3]f32,
    animated: bool = false,
    world: zmath.Mat = zmath.identity(),
};

pub const ChannelPath = enum(u8) {
    translation,
    rotation,
    scale,
};

pub const Channel = struct {
    node_index: usize,
    path: ChannelPath,
    interpolation: Interpolation = .linear,
    times: []f32,
    values: []f32,
    stride: u8,
};

pub const Clip = struct {
    name: []const u8,
    duration_seconds: f32,
    channels: []Channel,
};

pub const BlendOptions = struct {
    clip_a: usize,
    time_a_seconds: f32,
    clip_b: usize,
    time_b_seconds: f32,
    blend_weight: f32,
    loop_a: bool = true,
    loop_b: bool = true,
};

pub const GltfRig = struct {
    arena: std.heap.ArenaAllocator,
    nodes: []NodeTrs,
    topo_order: []usize,
    joint_nodes: []usize,
    inv_bind_matrices: []zmath.Mat,
    skin_matrices: []zmath.Mat,
    clips: []Clip,

    /// Builds a GltfRig for skinned or non-skinned animated glTF scenes.
    pub fn fromCgltf(gpa: std.mem.Allocator, data: *const cgltf.Data) !?GltfRig {
        if (data.nodes_count == 0) return null;
        if (data.skins_count == 0 and data.animations_count == 0) return null;
        const raw_nodes = data.nodes orelse return null;

        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const alloc = arena.allocator();

        const nodes = try alloc.alloc(NodeTrs, data.nodes_count);
        for (0..data.nodes_count) |i| {
            const n = &raw_nodes[i];
            const parent_idx: i32 = if (n.parent) |p| blk: {
                const offset = (@intFromPtr(p) - @intFromPtr(raw_nodes)) / @sizeOf(cgltf.Node);
                break :blk if (offset < data.nodes_count) @intCast(offset) else -1;
            } else -1;

            if (n.has_matrix != 0) {
                const mat = zmath.loadMat(&n.matrix);
                const trs = decomposeMatrix(mat);
                nodes[i] = .{
                    .parent_index = parent_idx,
                    .rest_t = trs.t,
                    .rest_r = trs.r,
                    .rest_s = trs.s,
                    .has_rest_matrix = true,
                    .rest_matrix = mat,
                    .t = trs.t,
                    .r = trs.r,
                    .s = trs.s,
                };
            } else {
                const t = if (n.has_translation != 0) n.translation else [3]f32{ 0, 0, 0 };
                const r = if (n.has_rotation != 0) n.rotation else [4]f32{ 0, 0, 0, 1 };
                const s = if (n.has_scale != 0) n.scale else [3]f32{ 1, 1, 1 };
                nodes[i] = .{
                    .parent_index = parent_idx,
                    .rest_t = t,
                    .rest_r = r,
                    .rest_s = s,
                    .t = t,
                    .r = r,
                    .s = s,
                };
            }
        }

        const topo_order = try alloc.alloc(usize, nodes.len);
        try buildTopoOrder(gpa, nodes, topo_order);

        var joint_nodes: []usize = &.{};
        var inv_binds: []zmath.Mat = &.{};
        var skin_mats: []zmath.Mat = &.{};
        if (data.skins_count > 0 and data.skins != null) {
            const skin = &data.skins.?[0];
            const joint_count = skin.joints_count;
            joint_nodes = try alloc.alloc(usize, joint_count);
            inv_binds = try alloc.alloc(zmath.Mat, joint_count);
            skin_mats = try alloc.alloc(zmath.Mat, @max(joint_count, 1));
            for (skin_mats) |*m| m.* = zmath.identity();

            for (0..joint_count) |ji| {
                const jnode = skin.joints[ji];
                const node_idx =
                    (@intFromPtr(jnode) - @intFromPtr(raw_nodes)) / @sizeOf(cgltf.Node);
                joint_nodes[ji] = if (node_idx < data.nodes_count) node_idx else 0;
                if (skin.inverse_bind_matrices) |ibm_acc| {
                    var arr: [16]f32 = undefined;
                    _ = ibm_acc.readFloat(ji, &arr);
                    inv_binds[ji] = zmath.loadMat(&arr);
                } else {
                    inv_binds[ji] = zmath.identity();
                }
            }
        }

        const clips = try alloc.alloc(Clip, data.animations_count);
        if (data.animations) |anims| {
            for (0..data.animations_count) |ai| {
                const anim = &anims[ai];
                var ch_list: std.ArrayList(Channel) = .empty;
                var max_time: f32 = 0.0;

                for (0..anim.channels_count) |ci| {
                    const ch = &anim.channels[ci];
                    const tnode = ch.target_node orelse continue;
                    const path_kind: ChannelPath = switch (ch.target_path) {
                        .translation => .translation,
                        .rotation => .rotation,
                        .scale => .scale,
                        else => continue,
                    };
                    const stride: u8 = if (path_kind == .rotation) 4 else 3;
                    const sampler = ch.sampler;
                    const key_count = sampler.input.count;
                    if (key_count == 0) continue;

                    const interp: Interpolation = switch (sampler.interpolation) {
                        .step => .step,
                        .cubic_spline => .cubic_spline,
                        .linear => .linear,
                    };
                    const values_per_key: usize = if (interp == .cubic_spline) 3 else 1;
                    if (sampler.output.count < key_count * values_per_key) continue;

                    const times = try alloc.alloc(f32, key_count);
                    const total_elems = key_count * values_per_key;
                    const values = try alloc.alloc(f32, total_elems * stride);

                    for (0..key_count) |ki| {
                        var tv: [1]f32 = .{0};
                        _ = sampler.input.readFloat(ki, &tv);
                        times[ki] = tv[0];
                        if (tv[0] > max_time) max_time = tv[0];
                    }
                    for (0..total_elems) |ei| {
                        if (stride == 4) {
                            var v4: [4]f32 = .{ 0, 0, 0, 1 };
                            _ = sampler.output.readFloat(ei, &v4);
                            @memcpy(values[ei * 4 ..][0..4], &v4);
                        } else {
                            var v3: [3]f32 = .{ 0, 0, 0 };
                            _ = sampler.output.readFloat(ei, &v3);
                            @memcpy(values[ei * 3 ..][0..3], &v3);
                        }
                    }

                    const node_idx =
                        (@intFromPtr(tnode) - @intFromPtr(raw_nodes)) / @sizeOf(cgltf.Node);
                    if (node_idx >= data.nodes_count) continue;
                    try ch_list.append(alloc, .{
                        .node_index = node_idx,
                        .path = path_kind,
                        .interpolation = interp,
                        .times = times,
                        .values = values,
                        .stride = stride,
                    });
                }

                clips[ai] = .{
                    .name = if (anim.name) |nm| try alloc.dupe(u8, std.mem.span(nm)) else "",
                    .duration_seconds = max_time,
                    .channels = try ch_list.toOwnedSlice(alloc),
                };
            }
        }

        var rig: GltfRig = .{
            .arena = arena,
            .nodes = nodes,
            .topo_order = topo_order,
            .joint_nodes = joint_nodes,
            .inv_bind_matrices = inv_binds,
            .skin_matrices = skin_mats,
            .clips = clips,
        };
        rig.evaluate(0, 0.0, true);
        return rig;
    }

    pub fn deinit(self: *GltfRig) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn evaluate(self: *GltfRig, clip_index: usize, time_seconds: f32, loop: bool) void {
        self.resetNodes();
        self.sampleClipIntoNodes(clip_index, time_seconds, loop, 1.0);
        self.finalizeWorldAndSkinMatrices();
    }

    pub fn evaluateBlended(self: *GltfRig, options: BlendOptions) void {
        const w = std.math.clamp(options.blend_weight, 0.0, 1.0);
        self.resetNodes();
        self.sampleClipIntoNodes(options.clip_a, options.time_a_seconds, options.loop_a, 1.0);
        if (w > 1e-4) {
            self.sampleClipIntoNodes(options.clip_b, options.time_b_seconds, options.loop_b, w);
        }
        self.finalizeWorldAndSkinMatrices();
    }

    fn resetNodes(self: *GltfRig) void {
        for (self.nodes) |*n| {
            n.t = n.rest_t;
            n.r = n.rest_r;
            n.s = n.rest_s;
            n.animated = false;
        }
    }

    fn sampleClipIntoNodes(
        self: *GltfRig,
        clip_index: usize,
        time_seconds: f32,
        loop: bool,
        weight: f32,
    ) void {
        if (clip_index >= self.clips.len) return;
        const clip = &self.clips[clip_index];
        const t = if (clip.duration_seconds > 0.0 and loop)
            @mod(@max(time_seconds, 0.0), clip.duration_seconds)
        else
            std.math.clamp(time_seconds, 0.0, clip.duration_seconds);

        for (clip.channels) |ch| {
            if (ch.node_index >= self.nodes.len or ch.times.len == 0) continue;
            const node = &self.nodes[ch.node_index];
            node.animated = true;

            switch (ch.path) {
                .translation => {
                    const sampled = sampleVec3(ch, t);
                    node.t = .{
                        node.t[0] + (sampled[0] - node.t[0]) * weight,
                        node.t[1] + (sampled[1] - node.t[1]) * weight,
                        node.t[2] + (sampled[2] - node.t[2]) * weight,
                    };
                },
                .scale => {
                    const sampled = sampleVec3(ch, t);
                    node.s = .{
                        node.s[0] + (sampled[0] - node.s[0]) * weight,
                        node.s[1] + (sampled[1] - node.s[1]) * weight,
                        node.s[2] + (sampled[2] - node.s[2]) * weight,
                    };
                },
                .rotation => {
                    const sampled = sampleQuat(ch, t);
                    const cur = zmath.f32x4(node.r[0], node.r[1], node.r[2], node.r[3]);
                    const qr = if (weight >= 0.999) sampled else zmath.slerp(cur, sampled, weight);
                    node.r = .{ qr[0], qr[1], qr[2], qr[3] };
                },
            }
        }
    }

    fn finalizeWorldAndSkinMatrices(self: *GltfRig) void {
        if (self.topo_order.len == self.nodes.len) {
            for (self.topo_order) |idx| {
                self.updateNodeWorld(idx);
            }
        } else {
            for (0..self.nodes.len) |idx| {
                self.updateNodeWorld(idx);
            }
        }

        for (self.joint_nodes, 0..) |node_idx, ji| {
            if (ji >= self.skin_matrices.len or node_idx >= self.nodes.len) continue;
            self.skin_matrices[ji] = zmath.mul(
                self.inv_bind_matrices[ji],
                self.nodes[node_idx].world,
            );
        }
    }

    fn updateNodeWorld(self: *GltfRig, idx: usize) void {
        const n = &self.nodes[idx];
        const local = if (n.has_rest_matrix and !n.animated)
            n.rest_matrix
        else blk: {
            const s = zmath.scaling(n.s[0], n.s[1], n.s[2]);
            const r = zmath.matFromQuat(zmath.normalize4(zmath.f32x4(
                n.r[0],
                n.r[1],
                n.r[2],
                n.r[3],
            )));
            const t = zmath.translation(n.t[0], n.t[1], n.t[2]);
            break :blk zmath.mul(zmath.mul(s, r), t);
        };

        if (n.parent_index >= 0) {
            const pidx: usize = @intCast(n.parent_index);
            if (pidx < self.nodes.len) {
                n.world = zmath.mul(local, self.nodes[pidx].world);
                return;
            }
        }
        n.world = local;
    }
};

const KeyframeBracket = struct {
    lo: usize,
    hi: usize,
    dt: f32,
    s: f32,
};

fn findKeyframeBracket(times: []const f32, t: f32) KeyframeBracket {
    if (times.len <= 1 or t <= times[0]) {
        return .{ .lo = 0, .hi = 0, .dt = 0.0, .s = 0.0 };
    }
    const last = times.len - 1;
    if (t >= times[last]) {
        return .{ .lo = last, .hi = last, .dt = 0.0, .s = 0.0 };
    }

    var lo: usize = 0;
    var hi: usize = times.len;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if (times[mid] <= t) lo = mid else hi = mid;
    }
    const next = @min(lo + 1, last);
    const dt = times[next] - times[lo];
    const s = if (dt > 1e-6) std.math.clamp((t - times[lo]) / dt, 0.0, 1.0) else 0.0;
    return .{ .lo = lo, .hi = next, .dt = dt, .s = s };
}

fn sampleVec3(ch: Channel, t: f32) [3]f32 {
    const b = findKeyframeBracket(ch.times, t);
    switch (ch.interpolation) {
        .step => {
            const v = ch.values[b.lo * 3 ..][0..3];
            return .{ v[0], v[1], v[2] };
        },
        .linear => {
            const a = ch.values[b.lo * 3 ..][0..3];
            const c = ch.values[b.hi * 3 ..][0..3];
            return .{
                a[0] + (c[0] - a[0]) * b.s,
                a[1] + (c[1] - a[1]) * b.s,
                a[2] + (c[2] - a[2]) * b.s,
            };
        },
        .cubic_spline => {
            const v0 = ch.values[(b.lo * 3 + 1) * 3 ..][0..3];
            if (b.lo == b.hi or b.dt <= 1e-6) return .{ v0[0], v0[1], v0[2] };
            const out_t0 = ch.values[(b.lo * 3 + 2) * 3 ..][0..3];
            const in_t1 = ch.values[(b.hi * 3 + 0) * 3 ..][0..3];
            const v1 = ch.values[(b.hi * 3 + 1) * 3 ..][0..3];

            const s = b.s;
            const s2 = s * s;
            const s3 = s2 * s;
            const h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
            const h10 = s3 - 2.0 * s2 + s;
            const h01 = -2.0 * s3 + 3.0 * s2;
            const h11 = s3 - s2;
            return .{
                h00 * v0[0] + h10 * b.dt * out_t0[0] + h01 * v1[0] + h11 * b.dt * in_t1[0],
                h00 * v0[1] + h10 * b.dt * out_t0[1] + h01 * v1[1] + h11 * b.dt * in_t1[1],
                h00 * v0[2] + h10 * b.dt * out_t0[2] + h01 * v1[2] + h11 * b.dt * in_t1[2],
            };
        },
    }
}

fn sampleQuat(ch: Channel, t: f32) zmath.Quat {
    const b = findKeyframeBracket(ch.times, t);
    switch (ch.interpolation) {
        .step => {
            const v = ch.values[b.lo * 4 ..][0..4];
            return zmath.normalize4(zmath.f32x4(v[0], v[1], v[2], v[3]));
        },
        .linear => {
            const a = ch.values[b.lo * 4 ..][0..4];
            const c = ch.values[b.hi * 4 ..][0..4];
            const qa = zmath.normalize4(zmath.f32x4(a[0], a[1], a[2], a[3]));
            const qb = zmath.normalize4(zmath.f32x4(c[0], c[1], c[2], c[3]));
            return zmath.slerp(qa, qb, b.s);
        },
        .cubic_spline => {
            const v0 = ch.values[(b.lo * 3 + 1) * 4 ..][0..4];
            if (b.lo == b.hi or b.dt <= 1e-6) {
                return zmath.normalize4(zmath.f32x4(v0[0], v0[1], v0[2], v0[3]));
            }
            const out_t0 = ch.values[(b.lo * 3 + 2) * 4 ..][0..4];
            const in_t1 = ch.values[(b.hi * 3 + 0) * 4 ..][0..4];
            const v1 = ch.values[(b.hi * 3 + 1) * 4 ..][0..4];

            const s = b.s;
            const s2 = s * s;
            const s3 = s2 * s;
            const h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
            const h10 = s3 - 2.0 * s2 + s;
            const h01 = -2.0 * s3 + 3.0 * s2;
            const h11 = s3 - s2;
            const raw = zmath.f32x4(
                h00 * v0[0] + h10 * b.dt * out_t0[0] + h01 * v1[0] + h11 * b.dt * in_t1[0],
                h00 * v0[1] + h10 * b.dt * out_t0[1] + h01 * v1[1] + h11 * b.dt * in_t1[1],
                h00 * v0[2] + h10 * b.dt * out_t0[2] + h01 * v1[2] + h11 * b.dt * in_t1[2],
                h00 * v0[3] + h10 * b.dt * out_t0[3] + h01 * v1[3] + h11 * b.dt * in_t1[3],
            );
            if (zmath.lengthSq4(raw)[0] < 1e-10) return zmath.qidentity();
            return zmath.normalize4(raw);
        },
    }
}

const DecomposedTrs = struct {
    t: [3]f32,
    r: [4]f32,
    s: [3]f32,
};

fn decomposeMatrix(m: zmath.Mat) DecomposedTrs {
    const t = [3]f32{ m[3][0], m[3][1], m[3][2] };
    var sx = zmath.length3(m[0])[0];
    const sy = zmath.length3(m[1])[0];
    const sz = zmath.length3(m[2])[0];

    const det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
        m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
        m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if (det < 0.0) sx = -sx;

    const r0 = if (@abs(sx) > 1e-6) m[0] / zmath.f32x4s(sx) else zmath.f32x4(1, 0, 0, 0);
    const r1 = if (@abs(sy) > 1e-6) m[1] / zmath.f32x4s(sy) else zmath.f32x4(0, 1, 0, 0);
    const r2 = if (@abs(sz) > 1e-6) m[2] / zmath.f32x4s(sz) else zmath.f32x4(0, 0, 1, 0);
    const rot_mat = zmath.Mat{
        zmath.f32x4(r0[0], r0[1], r0[2], 0.0),
        zmath.f32x4(r1[0], r1[1], r1[2], 0.0),
        zmath.f32x4(r2[0], r2[1], r2[2], 0.0),
        zmath.f32x4(0.0, 0.0, 0.0, 1.0),
    };
    const q = zmath.normalize4(zmath.quatFromMat(rot_mat));
    return .{
        .t = t,
        .r = .{ q[0], q[1], q[2], q[3] },
        .s = .{ sx, sy, sz },
    };
}

fn buildTopoOrder(
    alloc: std.mem.Allocator,
    nodes: []const NodeTrs,
    out_order: []usize,
) !void {
    const count = nodes.len;
    const state = try alloc.alloc(u8, count);
    defer alloc.free(state);
    @memset(state, 0);

    var write_pos: usize = 0;
    var stack: std.ArrayList(usize) = .empty;
    defer stack.deinit(alloc);

    for (0..count) |root| {
        if (state[root] != 0) continue;
        try stack.append(alloc, root);
        while (stack.items.len > 0) {
            const idx = stack.last().?;
            if (state[idx] == 2) {
                _ = stack.pop();
                continue;
            }
            const pidx = nodes[idx].parent_index;
            if (pidx >= 0 and @as(usize, @intCast(pidx)) < count and
                state[@intCast(pidx)] == 0)
            {
                state[idx] = 1;
                try stack.append(alloc, @intCast(pidx));
            } else {
                _ = stack.pop();
                state[idx] = 2;
                out_order[write_pos] = idx;
                write_pos += 1;
            }
        }
    }
    std.debug.assert(write_pos == count);
}

test "gltf rig evaluates STEP and CUBICSPLINE channels and per-clip loop flags" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    const alloc = arena.allocator();

    // Child node precedes parent node to verify topological ordering.
    const nodes = try alloc.alloc(NodeTrs, 2);
    nodes[0] = .{
        .parent_index = 1,
        .rest_t = .{ 1, 0, 0 },
        .rest_r = .{ 0, 0, 0, 1 },
        .rest_s = .{ 1, 1, 1 },
        .t = .{ 1, 0, 0 },
        .r = .{ 0, 0, 0, 1 },
        .s = .{ 1, 1, 1 },
    };
    nodes[1] = .{
        .parent_index = -1,
        .rest_t = .{ 0, 0, 0 },
        .rest_r = .{ 0, 0, 0, 1 },
        .rest_s = .{ 1, 1, 1 },
        .t = .{ 0, 0, 0 },
        .r = .{ 0, 0, 0, 1 },
        .s = .{ 1, 1, 1 },
    };
    const topo_order = try alloc.alloc(usize, 2);
    try buildTopoOrder(std.testing.allocator, nodes, topo_order);

    const times = try alloc.dupe(f32, &.{ 0.0, 1.0 });
    const step_vals = try alloc.dupe(f32, &.{ 2, 0, 0, 10, 0, 0 });
    // CUBICSPLINE: [in0, v0, out0, in1, v1, out1]. Zero tangents yield smoothstep 3s^2 - 2s^3.
    const cubic_vals = try alloc.dupe(f32, &.{
        0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 4, 0, 0, 0, 0, 0,
    });
    const ch_step = try alloc.dupe(Channel, &.{.{
        .node_index = 1,
        .path = .translation,
        .interpolation = .step,
        .times = times,
        .values = step_vals,
        .stride = 3,
    }});
    const ch_cubic = try alloc.dupe(Channel, &.{.{
        .node_index = 1,
        .path = .translation,
        .interpolation = .cubic_spline,
        .times = times,
        .values = cubic_vals,
        .stride = 3,
    }});
    const clips = try alloc.dupe(Clip, &.{
        .{ .name = "step", .duration_seconds = 1.0, .channels = ch_step },
        .{ .name = "cubic", .duration_seconds = 1.0, .channels = ch_cubic },
    });

    var rig: GltfRig = .{
        .arena = arena,
        .nodes = nodes,
        .topo_order = topo_order,
        .joint_nodes = &.{},
        .inv_bind_matrices = &.{},
        .skin_matrices = &.{},
        .clips = clips,
    };
    defer rig.deinit();

    // STEP holds keyframe 0 (x=2) at t=0.75; child adds local x=1 -> world x=3.
    rig.evaluate(0, 0.75, false);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), rig.nodes[1].world[3][0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), rig.nodes[0].world[3][0], 1e-5);

    // CUBICSPLINE at t=0.5 with zero tangents: h01(0.5) = 0.5 -> x=2.0.
    rig.evaluate(1, 0.5, false);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), rig.nodes[1].world[3][0], 1e-5);

    // Per-clip loop flags: clip_a (step, loop_a=true) at 1.25 wraps to 0.25 -> x=2;
    // clip_b (cubic, loop_b=false) at 1.5 clamps to 1.0 -> x=4; 50/50 blend -> x=3.
    rig.evaluateBlended(.{
        .clip_a = 0,
        .time_a_seconds = 1.25,
        .clip_b = 1,
        .time_b_seconds = 1.5,
        .blend_weight = 0.5,
        .loop_a = true,
        .loop_b = false,
    });
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), rig.nodes[1].world[3][0], 1e-4);
}
