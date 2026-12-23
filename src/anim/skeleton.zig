const std = @import("std");
const zmath = @import("zmath");
const zmmd = @import("zmmd");
const pmx = zmmd.pmx;
const vmd = zmmd.vmd;
const vpd = zmmd.vpd;

pub const max_ik_loops: usize = 64;
const max_ik_links: usize = 64;

pub const BoneState = struct {
    name: []const u8,
    parent_index: i32,
    first_child: i32 = -1,
    next_sibling: i32 = -1,
    layer: i32 = 0,
    rest_pos: [3]f32,
    local_offset: [3]f32,
    after_physics: bool = false,
    flags: pmx.BoneFlags,
    inherit_parent_index: i32,
    inherit_weight: f32,
    ik: ?pmx.IkData,
    ik_enabled: bool = true,

    local_pos: zmath.Vec = zmath.f32x4s(0.0),
    local_rot: zmath.Quat = zmath.qidentity(),
    append_pos: zmath.Vec = zmath.f32x4s(0.0),
    append_rot: zmath.Quat = zmath.qidentity(),
    ik_rot: zmath.Quat = zmath.qidentity(),
};

pub const BoneTrack = struct {
    bone_index: usize,
    frames: []vmd.BoneFrame,
};

pub const IkKey = struct {
    frame: u32,
    enable: bool,
};

pub const IkTrack = struct {
    bone_index: usize,
    frames: []IkKey,
};

pub const ShowKey = struct {
    frame: u32,
    show: bool,
};

pub const VmdBoneClip = struct {
    arena: std.heap.ArenaAllocator,
    tracks: []BoneTrack,
    ik_tracks: []IkTrack = &.{},
    show_frames: []ShowKey = &.{},
    duration_seconds: f32,

    /// Merges bone, IK, and visibility tracks from multiple VMD motions.
    pub fn initFromSlice(
        gpa: std.mem.Allocator,
        skel: *const Skeleton,
        motions: []const vmd.VmdMotion,
    ) !VmdBoneClip {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const alloc = arena.allocator();

        var buckets = try alloc.alloc(std.ArrayList(vmd.BoneFrame), skel.bones.len);
        for (buckets) |*b| b.* = .empty;

        var ik_buckets = try alloc.alloc(std.ArrayList(IkKey), skel.bones.len);
        for (ik_buckets) |*b| b.* = .empty;
        var show_list: std.ArrayList(ShowKey) = .empty;
        var max_dur: f32 = 0.0;

        for (motions) |motion| {
            max_dur = @max(max_dur, motion.durationSeconds());
            for (motion.bone_frames) |bf| {
                const bone_idx = skel.findBone(bf.bone_name) orelse continue;
                try buckets[bone_idx].append(alloc, bf);
            }
            for (motion.show_ik_frames) |sf| {
                try show_list.append(alloc, .{ .frame = sf.frame, .show = sf.show });
                for (sf.ik_states) |st| {
                    const bone_idx = skel.findBone(st.bone_name) orelse continue;
                    try ik_buckets[bone_idx].append(alloc, .{
                        .frame = sf.frame,
                        .enable = st.enable,
                    });
                }
            }
        }

        var tracks: std.ArrayList(BoneTrack) = .empty;
        for (buckets, 0..) |*b, idx| {
            if (b.items.len == 0) continue;
            std.mem.sort(vmd.BoneFrame, b.items, {}, struct {
                fn lessThan(_: void, a: vmd.BoneFrame, c: vmd.BoneFrame) bool {
                    return a.frame < c.frame;
                }
            }.lessThan);
            try tracks.append(alloc, .{
                .bone_index = idx,
                .frames = try b.toOwnedSlice(alloc),
            });
        }

        var ik_tracks: std.ArrayList(IkTrack) = .empty;
        for (ik_buckets, 0..) |*b, idx| {
            if (b.items.len == 0) continue;
            std.mem.sort(IkKey, b.items, {}, struct {
                fn lessThan(_: void, a: IkKey, c: IkKey) bool {
                    return a.frame < c.frame;
                }
            }.lessThan);
            try ik_tracks.append(alloc, .{
                .bone_index = idx,
                .frames = try b.toOwnedSlice(alloc),
            });
        }

        std.mem.sort(ShowKey, show_list.items, {}, struct {
            fn lessThan(_: void, a: ShowKey, c: ShowKey) bool {
                return a.frame < c.frame;
            }
        }.lessThan);

        return .{
            .arena = arena,
            .tracks = try tracks.toOwnedSlice(alloc),
            .ik_tracks = try ik_tracks.toOwnedSlice(alloc),
            .show_frames = try show_list.toOwnedSlice(alloc),
            .duration_seconds = max_dur,
        };
    }

    pub fn deinit(self: *VmdBoneClip) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

pub const Skeleton = struct {
    arena: std.heap.ArenaAllocator,
    bones: []BoneState,
    eval_order: []usize,
    topo_order: []usize,
    world_matrices: []zmath.Mat,
    skin_matrices: [][16]f32,
    visible: bool = true,
    name_map: std.StringHashMapUnmanaged(usize) = .empty,

    /// Builds an owning Skeleton from a PMX model; the model may be freed afterward.
    pub fn initFromPmx(gpa: std.mem.Allocator, model: *const pmx.PmxModel) !Skeleton {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const alloc = arena.allocator();

        const count = model.bones.len;
        const bones = try alloc.alloc(BoneState, count);
        const eval_order = try alloc.alloc(usize, count);
        const topo_order = try alloc.alloc(usize, count);
        const world_matrices = try alloc.alloc(zmath.Mat, count);
        for (world_matrices) |*m| m.* = zmath.identity();

        const skin_matrices = try alloc.alloc([16]f32, @max(count, 1));
        const ident_arr = zmath.matToArr(zmath.identity());
        for (skin_matrices) |*m| m.* = ident_arr;

        var name_map: std.StringHashMapUnmanaged(usize) = .empty;
        try name_map.ensureTotalCapacity(alloc, @intCast(count * 2));

        const s = zmmd.mmd_to_meters;
        for (model.bones, 0..) |b, i| {
            const parent_valid = b.parent_index >= 0 and
                @as(usize, @intCast(b.parent_index)) < count and
                !hasParentCycle(model.bones, i);
            const parent_idx: i32 = if (parent_valid) b.parent_index else -1;
            const rest = [3]f32{ b.position[0] * s, b.position[1] * s, -b.position[2] * s };
            const parent_pos = if (parent_idx >= 0) blk: {
                const p = model.bones[@intCast(parent_idx)].position;
                break :blk [3]f32{ p[0] * s, p[1] * s, -p[2] * s };
            } else [3]f32{ 0, 0, 0 };

            const name_jp = if (b.name_jp.len > 0) try alloc.dupe(u8, b.name_jp) else "";
            const name_en = if (b.name_en.len > 0) try alloc.dupe(u8, b.name_en) else "";

            const ik_copy: ?pmx.IkData = if (b.ik) |ik| .{
                .target_index = ik.target_index,
                .loop_count = ik.loop_count,
                .limit_rad = ik.limit_rad,
                .links = try alloc.dupe(pmx.IkLink, ik.links),
            } else null;

            bones[i] = .{
                .name = if (name_jp.len > 0) name_jp else name_en,
                .parent_index = parent_idx,
                .layer = b.layer,
                .rest_pos = rest,
                .local_offset = .{
                    rest[0] - parent_pos[0],
                    rest[1] - parent_pos[1],
                    rest[2] - parent_pos[2],
                },
                .after_physics = b.flags.after_physics,
                .flags = b.flags,
                .inherit_parent_index = b.inherit_parent_index,
                .inherit_weight = b.inherit_weight,
                .ik = ik_copy,
            };

            if (name_jp.len > 0) name_map.putAssumeCapacity(name_jp, i);
            if (name_en.len > 0) name_map.putAssumeCapacity(name_en, i);
            eval_order[i] = i;
        }

        for (bones, 0..) |b, i| {
            if (b.parent_index < 0) continue;
            const pidx: usize = @intCast(b.parent_index);
            bones[i].next_sibling = bones[pidx].first_child;
            bones[pidx].first_child = @intCast(i);
        }

        // Stable sort by deform layer so IK and grant chains evaluate in PMX spec order.
        std.mem.sort(usize, eval_order, bones, struct {
            fn lessThan(ctx: []const BoneState, a: usize, b: usize) bool {
                if (ctx[a].layer != ctx[b].layer) return ctx[a].layer < ctx[b].layer;
                return a < b;
            }
        }.lessThan);

        try buildTopoOrder(gpa, bones, topo_order);

        var skel: Skeleton = .{
            .arena = arena,
            .bones = bones,
            .eval_order = eval_order,
            .topo_order = topo_order,
            .world_matrices = world_matrices,
            .skin_matrices = skin_matrices,
            .name_map = name_map,
        };
        skel.solve();
        return skel;
    }

    pub fn deinit(self: *Skeleton) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn findBone(self: *const Skeleton, name: []const u8) ?usize {
        return self.name_map.get(name);
    }

    pub fn setBoneWorldMatrix(self: *Skeleton, bone_idx: usize, mat: zmath.Mat) void {
        std.debug.assert(bone_idx < self.world_matrices.len);
        self.world_matrices[bone_idx] = mat;
    }

    pub fn resetPose(self: *Skeleton) void {
        self.visible = true;
        for (self.bones) |*b| {
            b.local_pos = zmath.f32x4s(0.0);
            b.local_rot = zmath.qidentity();
            b.append_pos = zmath.f32x4s(0.0);
            b.append_rot = zmath.qidentity();
            b.ik_rot = zmath.qidentity();
            b.ik_enabled = true;
        }
    }

    pub fn applyVpd(self: *Skeleton, pose: *const vpd.VpdPose) void {
        const s = zmmd.mmd_to_meters;
        for (pose.bones) |bp| {
            const idx = self.findBone(bp.bone_name) orelse continue;
            self.bones[idx].local_pos = zmath.f32x4(
                bp.translation[0] * s,
                bp.translation[1] * s,
                -bp.translation[2] * s,
                0.0,
            );
            self.bones[idx].local_rot = vmdQuatToRh(bp.rotation);
        }
    }

    pub fn sampleVmd(self: *Skeleton, clip: *const VmdBoneClip, time_seconds: f32) void {
        const frame_f = @max(time_seconds, 0.0) * vmd.fps;
        const s = zmmd.mmd_to_meters;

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

            const a = frames[lo];
            var pos = [3]f32{ a.translation[0] * s, a.translation[1] * s, -a.translation[2] * s };
            var rot = vmdQuatToRh(a.rotation);

            if (lo + 1 < frames.len) {
                const b = frames[lo + 1];
                const span = @as(f32, @floatFromInt(b.frame - a.frame));
                if (span > 0.0) {
                    const t = std.math.clamp(
                        (frame_f - @as(f32, @floatFromInt(a.frame))) / span,
                        0.0,
                        1.0,
                    );
                    const b_pos = [3]f32{
                        b.translation[0] * s,
                        b.translation[1] * s,
                        -b.translation[2] * s,
                    };
                    pos[0] = pos[0] + (b_pos[0] - pos[0]) * b.interp_x.eval(t);
                    pos[1] = pos[1] + (b_pos[1] - pos[1]) * b.interp_y.eval(t);
                    pos[2] = pos[2] + (b_pos[2] - pos[2]) * b.interp_z.eval(t);
                    const b_rot = vmdQuatToRh(b.rotation);
                    rot = zmath.slerp(rot, b_rot, b.interp_r.eval(t));
                }
            }

            self.bones[track.bone_index].local_pos = zmath.f32x4(pos[0], pos[1], pos[2], 0.0);
            self.bones[track.bone_index].local_rot = zmath.normalize4(rot);
        }

        for (clip.ik_tracks) |track| {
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
            self.bones[track.bone_index].ik_enabled = frames[lo].enable;
        }

        if (clip.show_frames.len > 0) {
            var lo: usize = 0;
            var hi: usize = clip.show_frames.len;
            while (lo + 1 < hi) {
                const mid = lo + (hi - lo) / 2;
                if (@as(f32, @floatFromInt(clip.show_frames[mid].frame)) <= frame_f) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            self.visible = clip.show_frames[lo].show;
        }
    }

    /// Evaluates pre-physics and post-physics stages, then computes skin matrices.
    pub fn solve(self: *Skeleton) void {
        self.solveStage(false);
        self.solveStage(true);
        self.computeSkinMatrices();
    }

    /// Evaluates bones scheduled before physics simulation.
    pub fn solveBeforePhysics(self: *Skeleton) void {
        self.solveStage(false);
    }

    /// Evaluates bones scheduled after physics simulation and recomputes skin matrices.
    pub fn solveAfterPhysics(self: *Skeleton) void {
        self.solveStage(true);
        self.computeSkinMatrices();
    }

    fn solveStage(self: *Skeleton, after_physics: bool) void {
        if (!after_physics) {
            for (self.bones) |*b| {
                b.append_pos = zmath.f32x4s(0.0);
                b.append_rot = zmath.qidentity();
                b.ik_rot = zmath.qidentity();
            }
            self.updateWorldTransforms();
        }

        var touched_after = false;
        for (self.eval_order) |idx| {
            const bone = &self.bones[idx];
            if (bone.after_physics != after_physics) continue;
            touched_after = true;

            if (bone.flags.inherit_rotation or bone.flags.inherit_translation) {
                self.updateAppendTransform(idx);
                self.updateSubtreeWorldTransforms(idx, after_physics);
            }
            if (bone.ik) |ik| {
                if (bone.ik_enabled) {
                    self.solveIk(idx, ik, after_physics);
                }
            }
        }

        if (!after_physics) {
            self.updateWorldTransforms();
        } else if (touched_after) {
            // Only update after_physics bones so physics-driven world_matrices are preserved.
            for (self.topo_order) |idx| {
                if (self.bones[idx].after_physics) {
                    self.updateBoneWorldTransform(idx);
                }
            }
        }
    }

    fn updateAppendTransform(self: *Skeleton, bone_idx: usize) void {
        const bone = &self.bones[bone_idx];
        if (bone.inherit_parent_index < 0) return;
        const pidx: usize = @intCast(bone.inherit_parent_index);
        if (pidx >= self.bones.len) return;
        const parent = &self.bones[pidx];
        const w = bone.inherit_weight;

        if (bone.flags.inherit_rotation) {
            const base_src = if (bone.flags.inherit_local)
                parent.local_rot
            else
                zmath.qmul(parent.append_rot, parent.local_rot);
            const src_rot = zmath.normalize4(zmath.qmul(base_src, parent.ik_rot));
            bone.append_rot = quatScaleAngle(src_rot, w);
        }

        if (bone.flags.inherit_translation) {
            const src_pos = if (bone.flags.inherit_local)
                parent.local_pos
            else
                parent.local_pos + parent.append_pos;
            bone.append_pos = src_pos * zmath.f32x4s(w);
        }
    }

    pub fn updateWorldTransforms(self: *Skeleton) void {
        for (self.topo_order) |i| {
            self.updateBoneWorldTransform(i);
        }
    }

    pub fn computeBoneLocalMatrix(bone: *const BoneState) zmath.Mat {
        const anim_rot = zmath.qmul(bone.append_rot, bone.local_rot);
        const combined_rot = zmath.qmul(anim_rot, bone.ik_rot);
        const pos = zmath.f32x4(
            bone.local_offset[0] + bone.local_pos[0] + bone.append_pos[0],
            bone.local_offset[1] + bone.local_pos[1] + bone.append_pos[1],
            bone.local_offset[2] + bone.local_pos[2] + bone.append_pos[2],
            0.0,
        );
        const t = zmath.translation(pos[0], pos[1], pos[2]);
        const r = zmath.matFromQuat(zmath.normalize4(combined_rot));
        return zmath.mul(r, t);
    }

    fn updateBoneWorldTransform(self: *Skeleton, idx: usize) void {
        const bone = &self.bones[idx];
        const local_mat = computeBoneLocalMatrix(bone);
        if (bone.parent_index >= 0) {
            const pidx: usize = @intCast(bone.parent_index);
            self.world_matrices[idx] = zmath.mul(local_mat, self.world_matrices[pidx]);
        } else {
            self.world_matrices[idx] = local_mat;
        }
    }

    pub fn computeSkinMatrices(self: *Skeleton) void {
        for (self.bones, 0..) |bone, i| {
            const inv_bind = zmath.translation(
                -bone.rest_pos[0],
                -bone.rest_pos[1],
                -bone.rest_pos[2],
            );
            const skin_mat = zmath.mul(inv_bind, self.world_matrices[i]);
            self.skin_matrices[i] = zmath.matToArr(skin_mat);
        }
    }

    pub fn updateSubtreeWorldTransforms(
        self: *Skeleton,
        root_idx: usize,
        after_physics_only: bool,
    ) void {
        self.updateSubtreeDepth(root_idx, after_physics_only, 0);
    }

    pub fn updateChildrenWorldTransformsSkipping(
        self: *Skeleton,
        parent_idx: usize,
        skip: []const bool,
    ) void {
        var child = self.bones[parent_idx].first_child;
        while (child >= 0) {
            const cidx: usize = @intCast(child);
            self.updateSubtreeSkippingDepth(cidx, skip, 1);
            child = self.bones[cidx].next_sibling;
        }
    }

    fn updateSubtreeDepth(
        self: *Skeleton,
        idx: usize,
        after_physics_only: bool,
        depth: usize,
    ) void {
        if (depth >= self.bones.len) return;
        if (!after_physics_only or self.bones[idx].after_physics) {
            self.updateBoneWorldTransform(idx);
        }
        var child = self.bones[idx].first_child;
        while (child >= 0) {
            const cidx: usize = @intCast(child);
            self.updateSubtreeDepth(cidx, after_physics_only, depth + 1);
            child = self.bones[cidx].next_sibling;
        }
    }

    fn updateSubtreeSkippingDepth(
        self: *Skeleton,
        idx: usize,
        skip: []const bool,
        depth: usize,
    ) void {
        if (depth >= self.bones.len) return;
        if (idx < skip.len and skip[idx]) return;
        self.updateBoneWorldTransform(idx);
        var child = self.bones[idx].first_child;
        while (child >= 0) {
            const cidx: usize = @intCast(child);
            self.updateSubtreeSkippingDepth(cidx, skip, depth + 1);
            child = self.bones[cidx].next_sibling;
        }
    }

    fn solveIk(self: *Skeleton, ik_bone_idx: usize, ik: pmx.IkData, after_physics: bool) void {
        if (ik.target_index < 0) return;
        const target_idx: usize = @intCast(ik.target_index);
        if (target_idx >= self.bones.len) return;

        const link_count = @min(ik.links.len, max_ik_links);
        if (link_count == 0) return;

        var prev_angles: [max_ik_links][3]f32 = @splat(.{ 0, 0, 0 });
        var plane_angles: [max_ik_links]f32 = @splat(0.0);
        var saved_rots: [max_ik_links]zmath.Quat = @splat(zmath.qidentity());

        for (0..link_count) |li| {
            const bidx = ik.links[li].bone_index;
            if (bidx < 0 or @as(usize, @intCast(bidx)) >= self.bones.len) continue;
            const uidx: usize = @intCast(bidx);
            const link_bone = &self.bones[uidx];
            link_bone.ik_rot = zmath.qidentity();

            const base_rot = zmath.normalize4(
                zmath.qmul(link_bone.append_rot, link_bone.local_rot),
            );
            const init_euler = decomposeEulerContinuous(base_rot, .{ 0, 0, 0 });
            prev_angles[li] = init_euler;

            if (ik.links[li].has_limits) {
                const min_rh = [3]f32{
                    -ik.links[li].limit_max_rad[0],
                    -ik.links[li].limit_max_rad[1],
                    -ik.links[li].limit_max_rad[2],
                };
                const max_rh = [3]f32{
                    -ik.links[li].limit_min_rad[0],
                    -ik.links[li].limit_min_rad[1],
                    -ik.links[li].limit_min_rad[2],
                };
                if (singleActiveAxis(min_rh, max_rh)) |axis_idx| {
                    plane_angles[li] = std.math.clamp(
                        init_euler[axis_idx],
                        min_rh[axis_idx],
                        max_rh[axis_idx],
                    );
                }
            }
            self.updateSubtreeWorldTransforms(uidx, after_physics);
        }

        const goal_pos = self.world_matrices[ik_bone_idx][3];
        const loops: usize = @min(@as(usize, @intCast(@max(ik.loop_count, 0))), max_ik_loops);
        var best_dist: f32 = zmath.length3(goal_pos - self.world_matrices[target_idx][3])[0];
        var last_dist: f32 = best_dist;

        for (0..loops) |iter| {
            for (0..link_count) |li| {
                const link = ik.links[li];
                if (link.bone_index < 0) continue;
                const link_idx: usize = @intCast(link.bone_index);
                if (link_idx >= self.bones.len or link_idx == target_idx) continue;

                if (link.has_limits) {
                    const min_rh = [3]f32{
                        -link.limit_max_rad[0],
                        -link.limit_max_rad[1],
                        -link.limit_max_rad[2],
                    };
                    const max_rh = [3]f32{
                        -link.limit_min_rad[0],
                        -link.limit_min_rad[1],
                        -link.limit_min_rad[2],
                    };
                    if (singleActiveAxis(min_rh, max_rh)) |axis_idx| {
                        self.solveIkPlane(
                            iter,
                            link_idx,
                            target_idx,
                            goal_pos,
                            ik.limit_rad,
                            axis_idx,
                            min_rh[axis_idx],
                            max_rh[axis_idx],
                            &plane_angles[li],
                            after_physics,
                        );
                        continue;
                    }
                }

                const link_bone = &self.bones[link_idx];
                const inv_link = zmath.inverse(self.world_matrices[link_idx]);
                const eff_local_raw = zmath.mul(self.world_matrices[target_idx][3], inv_link);
                const goal_local_raw = zmath.mul(goal_pos, inv_link);
                if (zmath.lengthSq3(eff_local_raw)[0] < 1e-10 or
                    zmath.lengthSq3(goal_local_raw)[0] < 1e-10)
                {
                    continue;
                }
                const local_eff = zmath.normalize3(eff_local_raw);
                const local_goal = zmath.normalize3(goal_local_raw);

                const dot_val = std.math.clamp(zmath.dot3(local_eff, local_goal)[0], -1.0, 1.0);
                const raw_angle = std.math.acos(dot_val);
                if (std.math.radiansToDegrees(raw_angle) < 1e-3) continue;
                const angle = std.math.clamp(raw_angle, -ik.limit_rad, ik.limit_rad);

                const axis = zmath.cross3(local_eff, local_goal);
                if (zmath.lengthSq3(axis)[0] < 1e-10) continue;

                const delta = zmath.quatFromAxisAngle(zmath.normalize3(axis), angle);
                const base_rot = zmath.normalize4(
                    zmath.qmul(link_bone.append_rot, link_bone.local_rot),
                );
                var chain_rot = zmath.normalize4(zmath.qmul(
                    delta,
                    zmath.qmul(base_rot, link_bone.ik_rot),
                ));

                if (link.has_limits) {
                    const min_rh = [3]f32{
                        -link.limit_max_rad[0],
                        -link.limit_max_rad[1],
                        -link.limit_max_rad[2],
                    };
                    const max_rh = [3]f32{
                        -link.limit_min_rad[0],
                        -link.limit_min_rad[1],
                        -link.limit_min_rad[2],
                    };
                    const euler = decomposeEulerContinuous(chain_rot, prev_angles[li]);
                    var clamped = [3]f32{
                        std.math.clamp(euler[0], min_rh[0], max_rh[0]),
                        std.math.clamp(euler[1], min_rh[1], max_rh[1]),
                        std.math.clamp(euler[2], min_rh[2], max_rh[2]),
                    };
                    for (0..3) |c| {
                        clamped[c] = std.math.clamp(
                            clamped[c] - prev_angles[li][c],
                            -ik.limit_rad,
                            ik.limit_rad,
                        ) + prev_angles[li][c];
                    }
                    prev_angles[li] = clamped;
                    chain_rot = quatFromEulerXYZ(clamped);
                }

                link_bone.ik_rot = zmath.normalize4(
                    zmath.qmul(zmath.conjugate(base_rot), chain_rot),
                );
                self.updateSubtreeWorldTransforms(link_idx, after_physics);
            }

            const eff_pos = self.world_matrices[target_idx][3];
            last_dist = zmath.length3(goal_pos - eff_pos)[0];
            if (last_dist < best_dist) {
                best_dist = last_dist;
                for (0..link_count) |li| {
                    const bidx = ik.links[li].bone_index;
                    if (bidx < 0 or @as(usize, @intCast(bidx)) >= self.bones.len) continue;
                    saved_rots[li] = self.bones[@intCast(bidx)].ik_rot;
                }
                if (best_dist < 1e-4) break;
            }
        }

        // Restore the best iterate only after all iterations complete to avoid early stalls.
        if (last_dist > best_dist) {
            for (0..link_count) |li| {
                const bidx = ik.links[li].bone_index;
                if (bidx < 0 or @as(usize, @intCast(bidx)) >= self.bones.len) continue;
                const uidx: usize = @intCast(bidx);
                self.bones[uidx].ik_rot = saved_rots[li];
                self.updateSubtreeWorldTransforms(uidx, after_physics);
            }
        }
    }

    fn solveIkPlane(
        self: *Skeleton,
        iter: usize,
        link_idx: usize,
        target_idx: usize,
        goal_pos: zmath.Vec,
        limit_rad: f32,
        axis_idx: usize,
        min_ang: f32,
        max_ang: f32,
        plane_angle: *f32,
        after_physics: bool,
    ) void {
        const rotate_axis = switch (axis_idx) {
            0 => zmath.f32x4(1, 0, 0, 0),
            1 => zmath.f32x4(0, 1, 0, 0),
            else => zmath.f32x4(0, 0, 1, 0),
        };

        const link_bone = &self.bones[link_idx];
        const inv_link = zmath.inverse(self.world_matrices[link_idx]);
        const eff_raw = zmath.mul(self.world_matrices[target_idx][3], inv_link);
        const goal_raw = zmath.mul(goal_pos, inv_link);
        if (zmath.lengthSq3(eff_raw)[0] < 1e-10 or zmath.lengthSq3(goal_raw)[0] < 1e-10) {
            return;
        }
        const local_eff = zmath.normalize3(eff_raw);
        const local_goal = zmath.normalize3(goal_raw);

        const dot_val = std.math.clamp(zmath.dot3(local_eff, local_goal)[0], -1.0, 1.0);
        const angle = std.math.clamp(std.math.acos(dot_val), -limit_rad, limit_rad);

        const r_pos = zmath.matFromQuat(zmath.quatFromAxisAngle(rotate_axis, angle));
        const r_neg = zmath.matFromQuat(zmath.quatFromAxisAngle(rotate_axis, -angle));
        const d_pos = zmath.dot3(zmath.mul(local_eff, r_pos), local_goal)[0];
        const d_neg = zmath.dot3(zmath.mul(local_eff, r_neg), local_goal)[0];

        var new_angle = plane_angle.* + (if (d_pos > d_neg) angle else -angle);
        if (iter == 0 and (new_angle < min_ang or new_angle > max_ang)) {
            if (-new_angle > min_ang and -new_angle < max_ang) {
                new_angle = -new_angle;
            } else {
                const half_rad = (min_ang + max_ang) * 0.5;
                if (@abs(half_rad - new_angle) > @abs(half_rad + new_angle)) {
                    new_angle = -new_angle;
                }
            }
        }
        new_angle = std.math.clamp(new_angle, min_ang, max_ang);
        plane_angle.* = new_angle;

        const target_q = zmath.quatFromAxisAngle(rotate_axis, new_angle);
        const base_rot = zmath.normalize4(zmath.qmul(link_bone.append_rot, link_bone.local_rot));
        link_bone.ik_rot = zmath.normalize4(
            zmath.qmul(zmath.conjugate(base_rot), target_q),
        );
        self.updateSubtreeWorldTransforms(link_idx, after_physics);
    }
};

/// Scales a unit quaternion's rotation angle by an arbitrary weight (including < 0 and > 1).
pub fn quatScaleAngle(q_in: zmath.Quat, weight: f32) zmath.Quat {
    if (@abs(weight) < 1e-6) return zmath.qidentity();
    var q = zmath.normalize4(q_in);
    if (q[3] < 0.0) {
        q = -q;
    }
    const v_len = @sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    if (v_len < 1e-6) return zmath.qidentity();
    const half_angle = std.math.atan2(v_len, q[3]);
    const scaled_half = half_angle * weight;
    const sin_s = @sin(scaled_half);
    const cos_s = @cos(scaled_half);
    const inv_len = sin_s / v_len;
    return zmath.normalize4(zmath.f32x4(
        q[0] * inv_len,
        q[1] * inv_len,
        q[2] * inv_len,
        cos_s,
    ));
}

fn singleActiveAxis(min_r: [3]f32, max_r: [3]f32) ?usize {
    const x_active = min_r[0] != 0.0 or max_r[0] != 0.0;
    const y_active = min_r[1] != 0.0 or max_r[1] != 0.0;
    const z_active = min_r[2] != 0.0 or max_r[2] != 0.0;
    if (x_active and !y_active and !z_active) return 0;
    if (y_active and !x_active and !z_active) return 1;
    if (z_active and !x_active and !y_active) return 2;
    return null;
}

fn hasParentCycle(bones: []const pmx.Bone, start: usize) bool {
    var cur = bones[start].parent_index;
    var steps: usize = 0;
    while (cur >= 0 and @as(usize, @intCast(cur)) < bones.len) {
        if (@as(usize, @intCast(cur)) == start) return true;
        steps += 1;
        if (steps > bones.len) return true;
        cur = bones[@intCast(cur)].parent_index;
    }
    return false;
}

fn buildTopoOrder(
    alloc: std.mem.Allocator,
    bones: []const BoneState,
    out_order: []usize,
) !void {
    const count = bones.len;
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
            const pidx = bones[idx].parent_index;
            if (pidx >= 0 and state[@intCast(pidx)] == 0) {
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

fn normalizeAngle(angle: f32) f32 {
    const two_pi = std.math.pi * 2.0;
    var ret = @mod(angle, two_pi);
    if (ret < 0.0) ret += two_pi;
    return ret;
}

fn diffAngle(a: f32, b: f32) f32 {
    const pi = std.math.pi;
    var d = normalizeAngle(a) - normalizeAngle(b);
    if (d > pi) {
        d -= pi * 2.0;
    } else if (d < -pi) {
        d += pi * 2.0;
    }
    return d;
}

fn decomposeEulerContinuous(q: zmath.Quat, before: [3]f32) [3]f32 {
    const m = zmath.matFromQuat(zmath.normalize4(q));
    const sy = std.math.clamp(-m[0][2], -1.0, 1.0);
    var r: [3]f32 = undefined;
    if ((1.0 - @abs(sy)) < 1e-6) {
        r[1] = std.math.asin(sy);
        if (@abs(@sin(before[0])) < @abs(@sin(before[2]))) {
            if (@cos(before[0]) > 0.0) {
                r[0] = 0.0;
                r[2] = std.math.asin(std.math.clamp(-m[1][0], -1.0, 1.0));
            } else {
                r[0] = std.math.pi;
                r[2] = std.math.asin(std.math.clamp(m[1][0], -1.0, 1.0));
            }
        } else {
            if (@cos(before[2]) > 0.0) {
                r[2] = 0.0;
                r[0] = std.math.asin(std.math.clamp(-m[2][1], -1.0, 1.0));
            } else {
                r[2] = std.math.pi;
                r[0] = std.math.asin(std.math.clamp(m[2][1], -1.0, 1.0));
            }
        }
    } else {
        r[0] = std.math.atan2(m[1][2], m[2][2]);
        r[1] = std.math.asin(sy);
        r[2] = std.math.atan2(m[0][1], m[0][0]);
    }

    const pi = std.math.pi;
    const candidates = [_][3]f32{
        .{ r[0] + pi, pi - r[1], r[2] + pi },
        .{ r[0] + pi, pi - r[1], r[2] - pi },
        .{ r[0] + pi, -pi - r[1], r[2] + pi },
        .{ r[0] + pi, -pi - r[1], r[2] - pi },
        .{ r[0] - pi, pi - r[1], r[2] + pi },
        .{ r[0] - pi, pi - r[1], r[2] - pi },
        .{ r[0] - pi, -pi - r[1], r[2] + pi },
        .{ r[0] - pi, -pi - r[1], r[2] - pi },
    };

    var min_err = @abs(diffAngle(r[0], before[0])) +
        @abs(diffAngle(r[1], before[1])) +
        @abs(diffAngle(r[2], before[2]));
    for (candidates) |cand| {
        const err = @abs(diffAngle(cand[0], before[0])) +
            @abs(diffAngle(cand[1], before[1])) +
            @abs(diffAngle(cand[2], before[2]));
        if (err < min_err) {
            min_err = err;
            r = cand;
        }
    }
    return r;
}

fn quatFromEulerXYZ(angles: [3]f32) zmath.Quat {
    const qx = zmath.quatFromAxisAngle(zmath.f32x4(1, 0, 0, 0), angles[0]);
    const qy = zmath.quatFromAxisAngle(zmath.f32x4(0, 1, 0, 0), angles[1]);
    const qz = zmath.quatFromAxisAngle(zmath.f32x4(0, 0, 1, 0), angles[2]);
    return zmath.normalize4(zmath.qmul(zmath.qmul(qx, qy), qz));
}

fn vmdQuatToRh(q: [4]f32) zmath.Quat {
    // Mirror across Z flips X and Y rotation components.
    const raw = zmath.f32x4(-q[0], -q[1], q[2], q[3]);
    if (zmath.lengthSq4(raw)[0] < 1e-8) return zmath.qidentity();
    return zmath.normalize4(raw);
}

fn makeTestBone(name: []const u8, pos: [3]f32, parent: i32) pmx.Bone {
    return .{
        .name_jp = name,
        .name_en = name,
        .position = pos,
        .parent_index = parent,
        .layer = 0,
        .flags = .{ .rotatable = true },
        .tail_bone_index = -1,
        .tail_offset = .{ 0, 0, 0 },
        .inherit_parent_index = -1,
        .inherit_weight = 0.0,
        .fixed_axis = .{ 0, 0, 0 },
        .local_axis_x = .{ 1, 0, 0 },
        .local_axis_z = .{ 0, 0, 1 },
        .external_parent_key = 0,
        .ik = null,
    };
}

test "skeleton owns bone names and IK links after PmxModel is freed" {
    var skel: Skeleton = undefined;
    {
        var model: pmx.PmxModel = .{
            .arena = std.heap.ArenaAllocator.init(std.testing.allocator),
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
        defer model.deinit();

        const alloc = model.arena.allocator();
        const jp_name = try alloc.dupe(u8, "root_jp");
        const en_name = try alloc.dupe(u8, "root_en");
        const links = try alloc.dupe(pmx.IkLink, &.{.{
            .bone_index = 0,
            .has_limits = false,
            .limit_min_rad = .{ 0, 0, 0 },
            .limit_max_rad = .{ 0, 0, 0 },
        }});
        var bones_arr = [_]pmx.Bone{makeTestBone(jp_name, .{ 0, 10, 0 }, -1)};
        bones_arr[0].name_en = en_name;
        bones_arr[0].ik = .{
            .target_index = 0,
            .loop_count = 4,
            .limit_rad = 1.0,
            .links = links,
        };
        model.bones = &bones_arr;

        skel = try Skeleton.initFromPmx(std.testing.allocator, &model);
    }
    defer skel.deinit();

    // PmxModel arena is freed; lookups and solve must remain valid.
    try std.testing.expectEqual(@as(?usize, 0), skel.findBone("root_jp"));
    try std.testing.expectEqual(@as(?usize, 0), skel.findBone("root_en"));
    try std.testing.expectEqualStrings("root_jp", skel.bones[0].name);
    skel.solve();
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), skel.skin_matrices[0][0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), skel.skin_matrices[0][13], 1e-5);
}

test "skeleton supports append weights greater than 1 and chains parent local plus append" {
    var model: pmx.PmxModel = .{
        .arena = std.heap.ArenaAllocator.init(std.testing.allocator),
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
    defer model.deinit();

    var bones_arr = [_]pmx.Bone{
        makeTestBone("driver", .{ 0, 0, 0 }, -1),
        makeTestBone("mid", .{ 0, 1, 0 }, -1),
        makeTestBone("follower", .{ 0, 2, 0 }, -1),
    };
    bones_arr[1].layer = 1;
    bones_arr[1].flags.inherit_rotation = true;
    bones_arr[1].flags.inherit_translation = true;
    bones_arr[1].inherit_parent_index = 0;
    bones_arr[1].inherit_weight = 1.5;

    bones_arr[2].layer = 2;
    bones_arr[2].flags.inherit_rotation = true;
    bones_arr[2].flags.inherit_translation = true;
    bones_arr[2].inherit_parent_index = 1;
    bones_arr[2].inherit_weight = 1.0;
    model.bones = &bones_arr;

    var skel = try Skeleton.initFromPmx(std.testing.allocator, &model);
    defer skel.deinit();

    // Driver rotates 20 deg around Y; mid inherits 1.5x (30 deg) plus its own 15 deg = 45 deg.
    skel.bones[0].local_rot = zmath.quatFromAxisAngle(
        zmath.f32x4(0, 1, 0, 0),
        std.math.degreesToRadians(20.0),
    );
    skel.bones[0].local_pos = zmath.f32x4(1.0, 0.0, 0.0, 0.0);
    skel.bones[1].local_rot = zmath.quatFromAxisAngle(
        zmath.f32x4(0, 1, 0, 0),
        std.math.degreesToRadians(15.0),
    );
    skel.bones[1].local_pos = zmath.f32x4(0.5, 0.0, 0.0, 0.0);
    skel.solve();

    const expected_mid = zmath.quatFromAxisAngle(
        zmath.f32x4(0, 1, 0, 0),
        std.math.degreesToRadians(30.0),
    );
    try std.testing.expectApproxEqAbs(expected_mid[1], skel.bones[1].append_rot[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), skel.bones[1].append_pos[0], 1e-4);

    // Follower inherits mid's combined append + local rotation (45 deg) and translation (2.0).
    const expected_follower = zmath.quatFromAxisAngle(
        zmath.f32x4(0, 1, 0, 0),
        std.math.degreesToRadians(45.0),
    );
    try std.testing.expectApproxEqAbs(expected_follower[1], skel.bones[2].append_rot[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), skel.bones[2].append_pos[0], 1e-4);
}

test "skeleton solves single-axis knee IK and negative append weights" {
    var model: pmx.PmxModel = .{
        .arena = std.heap.ArenaAllocator.init(std.testing.allocator),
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
    defer model.deinit();

    var ik_links = [_]pmx.IkLink{
        .{
            .bone_index = 1,
            .has_limits = true,
            .limit_min_rad = .{ -std.math.pi, 0, 0 },
            .limit_max_rad = .{ -std.math.degreesToRadians(0.5), 0, 0 },
        },
        .{
            .bone_index = 0,
            .has_limits = false,
            .limit_min_rad = .{ 0, 0, 0 },
            .limit_max_rad = .{ 0, 0, 0 },
        },
    };

    var bones_arr = [_]pmx.Bone{
        makeTestBone("thigh", .{ 0, 10, 0 }, -1),
        makeTestBone("knee", .{ 0, 5, 0 }, 0),
        makeTestBone("ankle", .{ 0, 0, 0 }, 1),
        makeTestBone("foot_ik", .{ 0, 0, 0 }, -1),
        makeTestBone("counter", .{ 0, 5, 0 }, -1),
    };
    bones_arr[3].flags = .{ .ik = true, .translatable = true };
    bones_arr[3].ik = .{
        .target_index = 2,
        .loop_count = 40,
        .limit_rad = 1.0,
        .links = &ik_links,
    };
    bones_arr[4].layer = 1;
    bones_arr[4].flags = .{ .inherit_rotation = true };
    bones_arr[4].inherit_parent_index = 1;
    bones_arr[4].inherit_weight = -0.5;
    model.bones = &bones_arr;

    var skel = try Skeleton.initFromPmx(std.testing.allocator, &model);
    defer skel.deinit();

    skel.bones[3].local_pos = zmath.f32x4(0, 0.25, 0, 0);
    skel.solve();

    const ankle_y = skel.world_matrices[2][3][1];
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), ankle_y, 0.02);
    try std.testing.expect(skel.bones[4].append_rot[0] * skel.bones[1].ik_rot[0] < 0.0);
}

test "decomposeEulerContinuous inverts quatFromEulerXYZ" {
    const cases = [_][3]f32{
        .{ 0.35, -0.45, 0.25 },
        .{ -0.6, 0.5, -0.8 },
        .{ 0.2, 0.0, -0.3 },
    };
    for (cases) |angles| {
        const q = quatFromEulerXYZ(angles);
        const out = decomposeEulerContinuous(q, .{ 0.0, 0.0, 0.0 });
        try std.testing.expectApproxEqAbs(angles[0], out[0], 1e-4);
        try std.testing.expectApproxEqAbs(angles[1], out[1], 1e-4);
        try std.testing.expectApproxEqAbs(angles[2], out[2], 1e-4);
    }
}
