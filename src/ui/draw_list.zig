const std = @import("std");
const atlas_mod = @import("atlas.zig");
const font_mod = @import("font.zig");
const svg_mod = @import("svg.zig");

pub const max_ui_quads: u32 = 32768;
const max_clip_depth: usize = 32;

pub const QuadKind = enum(u8) {
    rect = 0,
    glyph = 1,
    icon = 2,
    shadow = 3,
    gradient = 4,
};

pub const UiQuad = extern struct {
    rect: [4]f32,
    uv_rect: [4]f32,
    color: [4]f32,
    border_color: [4]f32,
    radii: [4]f32,
    clip_rect: [4]f32,
    params: [4]f32,
    clip_radii: [4]f32 = .{ 0, 0, 0, 0 },
};

comptime {
    std.debug.assert(@sizeOf(UiQuad) == 128);
}

pub const ClipRect = struct {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radii: [4]f32 = .{ 0, 0, 0, 0 },
};

pub const UiLayer = struct {
    draw_list: *const UiDrawList,
    fonts: ?*font_mod.FontAtlas = null,
    svgs: ?*svg_mod.SvgCache = null,
};

pub const RectDesc = struct {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    color: [4]f32 = .{ 1, 1, 1, 1 },
    radii: [4]f32 = .{ 0, 0, 0, 0 },
    border_width: f32 = 0.0,
    border_color: [4]f32 = .{ 0, 0, 0, 0 },
};

pub const ShadowDesc = struct {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    color: [4]f32 = .{ 0, 0, 0, 0.35 },
    radii: [4]f32 = .{ 0, 0, 0, 0 },
    blur: f32 = 12.0,
    spread: f32 = 0.0,
};

pub const IconDesc = struct {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    tint: [4]f32 = .{ 1, 1, 1, 1 },
    radii: [4]f32 = .{ 0, 0, 0, 0 },
};

pub const GradientDesc = struct {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    start_color: [4]f32 = .{ 1, 1, 1, 1 },
    end_color: [4]f32 = .{ 0, 0, 0, 1 },
    angle_rad: f32 = 0.0,
    radial: bool = false,
    radii: [4]f32 = .{ 0, 0, 0, 0 },
};

pub fn clampRadii(radii: [4]f32, w: f32, h: f32) [4]f32 {
    const max_r = @max(0.0, @min(w * 0.5, h * 0.5));
    return .{
        std.math.clamp(radii[0], 0.0, max_r),
        std.math.clamp(radii[1], 0.0, max_r),
        std.math.clamp(radii[2], 0.0, max_r),
        std.math.clamp(radii[3], 0.0, max_r),
    };
}

/// Immediate-mode UI quad recorder with nested rounded clip intersection.
pub const UiDrawList = struct {
    gpa: std.mem.Allocator,
    quads: std.ArrayList(UiQuad) = .empty,
    external_views: std.ArrayList(*anyopaque) = .empty,
    glyph_scratch: std.ArrayList(font_mod.PositionedGlyph) = .empty,
    clip_stack: [max_clip_depth][4]f32 = @splat(.{ -1e6, -1e6, 1e6, 1e6 }),
    clip_radii_stack: [max_clip_depth][4]f32 = @splat(.{ 0, 0, 0, 0 }),
    clip_depth: usize = 0,
    clip_overflow: u32 = 0,

    pub fn init(gpa: std.mem.Allocator) UiDrawList {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *UiDrawList) void {
        self.glyph_scratch.deinit(self.gpa);
        self.external_views.deinit(self.gpa);
        self.quads.deinit(self.gpa);
        self.* = undefined;
    }

    pub fn clear(self: *UiDrawList) void {
        self.quads.clearRetainingCapacity();
        self.external_views.clearRetainingCapacity();
        self.clip_depth = 0;
        self.clip_overflow = 0;
    }

    pub fn slice(self: *const UiDrawList) []const UiQuad {
        return self.quads.items;
    }

    pub fn pushClip(self: *UiDrawList, rect: ClipRect) void {
        if (self.clip_depth >= max_clip_depth) {
            self.clip_overflow += 1;
            return;
        }
        const parent = self.currentClip();
        const parent_radii = self.currentClipRadii();
        const child_w = @max(rect.w, 0.0);
        const child_h = @max(rect.h, 0.0);
        const child: [4]f32 = .{ rect.x, rect.y, rect.x + child_w, rect.y + child_h };
        const child_radii = clampRadii(rect.radii, child_w, child_h);

        const next: [4]f32 = .{
            @max(parent[0], child[0]),
            @max(parent[1], child[1]),
            @min(parent[2], child[2]),
            @min(parent[3], child[3]),
        };

        const next_w = @max(0.0, next[2] - next[0]);
        const next_h = @max(0.0, next[3] - next[1]);

        // Preserve parent corner radii when the intersected corner still touches the parent arc.
        const eff_radii = intersectClipRadii(parent, parent_radii, child, child_radii, next);
        self.clip_stack[self.clip_depth] = next;
        self.clip_radii_stack[self.clip_depth] = clampRadii(eff_radii, next_w, next_h);
        self.clip_depth += 1;
    }

    pub fn popClip(self: *UiDrawList) void {
        if (self.clip_overflow > 0) {
            self.clip_overflow -= 1;
            return;
        }
        if (self.clip_depth > 0) {
            self.clip_depth -= 1;
        }
    }

    fn currentClip(self: *const UiDrawList) [4]f32 {
        if (self.clip_depth == 0) return .{ -1e6, -1e6, 1e6, 1e6 };
        return self.clip_stack[self.clip_depth - 1];
    }

    fn currentClipRadii(self: *const UiDrawList) [4]f32 {
        if (self.clip_depth == 0) return .{ 0, 0, 0, 0 };
        return self.clip_radii_stack[self.clip_depth - 1];
    }

    fn pushQuad(self: *UiDrawList, q: UiQuad) !void {
        if (self.quads.items.len >= max_ui_quads) return;
        try self.quads.append(self.gpa, q);
    }

    pub fn addRect(self: *UiDrawList, desc: RectDesc) !void {
        if (desc.w <= 0.0 or desc.h <= 0.0) return;
        try self.pushQuad(.{
            .rect = .{ desc.x, desc.y, desc.w, desc.h },
            .uv_rect = .{ 0, 0, 1, 1 },
            .color = desc.color,
            .border_color = desc.border_color,
            .radii = clampRadii(desc.radii, desc.w, desc.h),
            .clip_rect = self.currentClip(),
            .clip_radii = self.currentClipRadii(),
            .params = .{
                @floatFromInt(@backingInt(QuadKind.rect)),
                @max(desc.border_width, 0.0),
                0.0,
                0.0,
            },
        });
    }

    pub fn addShadow(self: *UiDrawList, desc: ShadowDesc) !void {
        const w = desc.w + desc.spread * 2.0;
        const h = desc.h + desc.spread * 2.0;
        if (w <= 0.0 or h <= 0.0) return;
        try self.pushQuad(.{
            .rect = .{ desc.x - desc.spread, desc.y - desc.spread, w, h },
            .uv_rect = .{ 0, 0, 1, 1 },
            .color = desc.color,
            .border_color = .{ 0, 0, 0, 0 },
            .radii = clampRadii(desc.radii, w, h),
            .clip_rect = self.currentClip(),
            .clip_radii = self.currentClipRadii(),
            .params = .{
                @floatFromInt(@backingInt(QuadKind.shadow)),
                0.0,
                @max(desc.blur, 1.0),
                0.0,
            },
        });
    }

    pub fn addGradient(self: *UiDrawList, desc: GradientDesc) !void {
        if (desc.w <= 0.0 or desc.h <= 0.0) return;
        try self.pushQuad(.{
            .rect = .{ desc.x, desc.y, desc.w, desc.h },
            .uv_rect = .{ 0, 0, 1, 1 },
            .color = desc.start_color,
            .border_color = desc.end_color,
            .radii = clampRadii(desc.radii, desc.w, desc.h),
            .clip_rect = self.currentClip(),
            .clip_radii = self.currentClipRadii(),
            .params = .{
                @floatFromInt(@backingInt(QuadKind.gradient)),
                desc.angle_rad,
                if (desc.radial) 1.0 else 0.0,
                0.0,
            },
        });
    }

    pub fn addIconRegion(
        self: *UiDrawList,
        region: atlas_mod.AtlasRegion,
        desc: IconDesc,
    ) !void {
        if (desc.w <= 0.0 or desc.h <= 0.0) return;
        try self.pushQuad(.{
            .rect = .{ desc.x, desc.y, desc.w, desc.h },
            .uv_rect = region.uv,
            .color = desc.tint,
            .border_color = .{ 0, 0, 0, 0 },
            .radii = clampRadii(desc.radii, desc.w, desc.h),
            .clip_rect = self.currentClip(),
            .clip_radii = self.currentClipRadii(),
            .params = .{ @floatFromInt(@backingInt(QuadKind.icon)), 0.0, 0.0, 0.0 },
        });
    }

    pub fn addExternalTexture(
        self: *UiDrawList,
        texture_view: *anyopaque,
        uv: [4]f32,
        desc: IconDesc,
        force_opaque: bool,
    ) !void {
        if (desc.w <= 0.0 or desc.h <= 0.0) return;
        var slot: usize = 0;
        for (self.external_views.items, 0..) |existing, i| {
            if (existing == texture_view) {
                slot = i + 1;
                break;
            }
        }
        if (slot == 0) {
            try self.external_views.append(self.gpa, texture_view);
            slot = self.external_views.items.len;
        }
        try self.pushQuad(.{
            .rect = .{ desc.x, desc.y, desc.w, desc.h },
            .uv_rect = uv,
            .color = desc.tint,
            .border_color = .{ 0, 0, 0, 0 },
            .radii = clampRadii(desc.radii, desc.w, desc.h),
            .clip_rect = self.currentClip(),
            .clip_radii = self.currentClipRadii(),
            .params = .{
                @floatFromInt(@backingInt(QuadKind.icon)),
                if (force_opaque) 1.0 else 0.0,
                0.0,
                @floatFromInt(slot),
            },
        });
    }

    pub fn addSvgMemory(
        self: *UiDrawList,
        cache: *svg_mod.SvgCache,
        svg_bytes: []const u8,
        desc: IconDesc,
    ) !void {
        const pw: u16 = @intFromFloat(std.math.clamp(@ceil(desc.w), 1.0, 1024.0));
        const ph: u16 = @intFromFloat(std.math.clamp(@ceil(desc.h), 1.0, 1024.0));
        const region = try cache.getOrRasterizeMemory(svg_bytes, pw, ph);
        try self.addIconRegion(region, desc);
    }

    pub fn addSvgFile(
        self: *UiDrawList,
        cache: *svg_mod.SvgCache,
        path: []const u8,
        desc: IconDesc,
    ) !void {
        const pw: u16 = @intFromFloat(std.math.clamp(@ceil(desc.w), 1.0, 1024.0));
        const ph: u16 = @intFromFloat(std.math.clamp(@ceil(desc.h), 1.0, 1024.0));
        const region = try cache.getOrRasterizeFile(path, pw, ph);
        try self.addIconRegion(region, desc);
    }

    pub fn addText(
        self: *UiDrawList,
        fonts: *font_mod.FontAtlas,
        font_id: font_mod.FontId,
        px_size: u16,
        origin: [2]f32,
        utf8: []const u8,
        color: [4]f32,
    ) !f32 {
        return self.addTextWithEmoji(fonts, null, font_id, px_size, origin, utf8, color);
    }

    pub fn addTextWithEmoji(
        self: *UiDrawList,
        fonts: *font_mod.FontAtlas,
        svgs: ?*svg_mod.SvgCache,
        font_id: font_mod.FontId,
        px_size: u16,
        origin: [2]f32,
        utf8: []const u8,
        color: [4]f32,
    ) !f32 {
        self.glyph_scratch.clearRetainingCapacity();
        const adv = try fonts.layoutTextWithColor(
            font_id,
            px_size,
            origin[0],
            origin[1],
            utf8,
            svgs,
            &self.glyph_scratch,
            self.gpa,
        );
        const clip = self.currentClip();
        const clip_radii = self.currentClipRadii();
        for (self.glyph_scratch.items) |g| {
            const kind: QuadKind = if (g.is_color) .icon else .glyph;
            const qcolor: [4]f32 = if (g.is_color) .{ 1, 1, 1, color[3] } else color;
            try self.pushQuad(.{
                .rect = .{ g.x, g.y, g.w, g.h },
                .uv_rect = g.uv,
                .color = qcolor,
                .border_color = .{ 0, 0, 0, 0 },
                .radii = .{ 0, 0, 0, 0 },
                .clip_rect = clip,
                .clip_radii = clip_radii,
                .params = .{ @floatFromInt(@backingInt(kind)), 0.0, 0.0, 0.0 },
            });
        }
        return adv;
    }
};

fn intersectClipRadii(
    parent: [4]f32,
    p_rad: [4]f32,
    child: [4]f32,
    c_rad: [4]f32,
    next: [4]f32,
) [4]f32 {
    const p_tl = @max(0.0, @min((parent[0] + p_rad[0]) - next[0], (parent[1] + p_rad[0]) - next[1]));
    const c_tl = @max(0.0, @min((child[0] + c_rad[0]) - next[0], (child[1] + c_rad[0]) - next[1]));

    const p_tr = @max(0.0, @min(next[2] - (parent[2] - p_rad[1]), (parent[1] + p_rad[1]) - next[1]));
    const c_tr = @max(0.0, @min(next[2] - (child[2] - c_rad[1]), (child[1] + c_rad[1]) - next[1]));

    const p_br = @max(0.0, @min(next[2] - (parent[2] - p_rad[2]), next[3] - (parent[3] - p_rad[2])));
    const c_br = @max(0.0, @min(next[2] - (child[2] - c_rad[2]), next[3] - (child[3] - c_rad[2])));

    const p_bl = @max(0.0, @min((parent[0] + p_rad[3]) - next[0], next[3] - (parent[3] - p_rad[3])));
    const c_bl = @max(0.0, @min((child[0] + c_rad[3]) - next[0], next[3] - (child[3] - c_rad[3])));

    return .{
        @max(p_tl, c_tl),
        @max(p_tr, c_tr),
        @max(p_br, c_br),
        @max(p_bl, c_bl),
    };
}

test "ui draw list clips and preserves stack balance on overflow" {
    var dl = UiDrawList.init(std.testing.allocator);
    defer dl.deinit();

    dl.pushClip(.{ .x = 10, .y = 10, .w = 200, .h = 100 });
    try dl.addShadow(.{ .x = 20, .y = 20, .w = 100, .h = 40, .blur = 8 });
    try dl.addRect(.{
        .x = 20,
        .y = 20,
        .w = 100,
        .h = 40,
        .radii = .{ 8, 8, 8, 8 },
        .border_width = 1.5,
        .border_color = .{ 1, 1, 1, 0.5 },
    });

    for (0..40) |_| {
        dl.pushClip(.{ .x = 15, .y = 15, .w = 50, .h = 50 });
    }
    for (0..40) |_| {
        dl.popClip();
    }
    try std.testing.expectEqual(@as(usize, 1), dl.clip_depth);
    dl.popClip();
    try std.testing.expectEqual(@as(usize, 0), dl.clip_depth);

    try std.testing.expectEqual(@as(usize, 2), dl.slice().len);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), dl.slice()[0].clip_rect[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 210.0), dl.slice()[0].clip_rect[2], 1e-5);
}

test "nested rounded clip preserves parent corner radii and clamps to half size" {
    var dl = UiDrawList.init(std.testing.allocator);
    defer dl.deinit();

    // Parent has 16px corners; child clips top half with sharp corners.
    dl.pushClip(.{ .x = 0, .y = 0, .w = 100, .h = 100, .radii = .{ 16, 16, 16, 16 } });
    dl.pushClip(.{ .x = 0, .y = 0, .w = 100, .h = 50, .radii = .{ 0, 0, 0, 0 } });
    try dl.addRect(.{ .x = 0, .y = 0, .w = 100, .h = 50, .radii = .{ 80, 80, 80, 80 } });

    const q = dl.slice()[0];
    // Top corners retain parent's 16px radius; bottom corners are cut off to 0.
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), q.clip_radii[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), q.clip_radii[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), q.clip_radii[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), q.clip_radii[3], 1e-4);

    // Quad radii are clamped to min(w/2, h/2) = 25.
    try std.testing.expectApproxEqAbs(@as(f32, 25.0), q.radii[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 25.0), q.radii[2], 1e-4);
}
