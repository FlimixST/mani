const std = @import("std");
const atlas_mod = @import("atlas.zig");
const svg_mod = @import("svg.zig");

const Z3dTextContext = opaque {};
const Z3dFontFace = opaque {};

const Z3dShapedGlyph = extern struct {
    glyph_id: u32,
    cluster: u32,
    x_advance: f32,
    y_advance: f32,
    x_offset: f32,
    y_offset: f32,
};

const Z3dGlyphBitmap = extern struct {
    bearing_x: i32,
    bearing_y: i32,
    width: u32,
    height: u32,
    pitch: i32,
    pixels: ?[*]const u8,
    is_color: u32,
};

pub const FontMetrics = extern struct {
    ascender: f32,
    descender: f32,
    line_height: f32,
};

extern fn z3d_text_init() ?*Z3dTextContext;
extern fn z3d_text_deinit(ctx: *Z3dTextContext) void;
extern fn z3d_text_load_font_file(ctx: *Z3dTextContext, path: [*:0]const u8) ?*Z3dFontFace;
extern fn z3d_text_load_font_memory(
    ctx: *Z3dTextContext,
    bytes: [*]const u8,
    len: usize,
) ?*Z3dFontFace;
extern fn z3d_text_free_font(face: *Z3dFontFace) void;
extern fn z3d_text_font_metrics(face: *Z3dFontFace, px_size: u32, out: *FontMetrics) c_int;
extern fn z3d_text_has_codepoint(face: *Z3dFontFace, codepoint: u32) u32;
extern fn z3d_text_shape(
    ctx: *Z3dTextContext,
    face: *Z3dFontFace,
    px_size: u32,
    utf8: [*]const u8,
    utf8_len: i32,
    out_glyphs: [*]Z3dShapedGlyph,
    max_glyphs: u32,
) u32;
extern fn z3d_text_rasterize_glyph(
    face: *Z3dFontFace,
    px_size: u32,
    glyph_id: u32,
    out: *Z3dGlyphBitmap,
) c_int;
extern fn z3d_text_set_variations(
    face: *Z3dFontFace,
    tags: [*]const u32,
    values: [*]const f32,
    count: u32,
) c_int;

pub const FontId = u16;
pub const max_shaped_glyphs_per_call: u32 = 4096;
const max_variation_axes: usize = 16;

pub const CachedGlyph = struct {
    region: atlas_mod.AtlasRegion,
    bearing_x: f32,
    bearing_y: f32,
    has_bitmap: bool,
    is_color: bool = false,
    color_atlas_generation: u64 = 0,
};

pub const PositionedGlyph = struct {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    uv: [4]f32,
    is_color: bool = false,
};

pub const GlyphKey = struct {
    font_id: FontId,
    px_size: u16,
    glyph_id: u32,
    variations_hash: u64,
};

pub const TextBounds = struct {
    width: f32,
    height: f32,
};

const FaceEntry = struct {
    handle: *Z3dFontFace,
    variations_hash: u64 = 0,
};

/// FreeType + HarfBuzz text shaper and glyph atlas with variable-font and color-emoji caching.
pub const FontAtlas = struct {
    gpa: std.mem.Allocator,
    ctx: *Z3dTextContext,
    faces: std.ArrayList(FaceEntry) = .empty,
    atlas: atlas_mod.Atlas,
    glyphs: std.AutoHashMapUnmanaged(GlyphKey, CachedGlyph) = .empty,
    shape_scratch: []Z3dShapedGlyph,

    pub fn init(gpa: std.mem.Allocator, atlas_size: u32) !FontAtlas {
        const ctx = z3d_text_init() orelse return error.TextInitFailed;
        errdefer z3d_text_deinit(ctx);
        const size = @max(atlas_size, 256);
        var atlas = try atlas_mod.Atlas.init(gpa, size, size, 1);
        errdefer atlas.deinit();
        const scratch = try gpa.alloc(Z3dShapedGlyph, max_shaped_glyphs_per_call);
        return .{
            .gpa = gpa,
            .ctx = ctx,
            .atlas = atlas,
            .shape_scratch = scratch,
        };
    }

    pub fn deinit(self: *FontAtlas) void {
        self.gpa.free(self.shape_scratch);
        self.glyphs.deinit(self.gpa);
        self.atlas.deinit();
        for (self.faces.items) |face| {
            z3d_text_free_font(face.handle);
        }
        self.faces.deinit(self.gpa);
        z3d_text_deinit(self.ctx);
        self.* = undefined;
    }

    /// Clears cached glyphs and resets the backing atlas. Call only between frames.
    pub fn clearCache(self: *FontAtlas) void {
        self.glyphs.clearRetainingCapacity();
        self.atlas.reset();
    }

    pub fn loadFontFile(self: *FontAtlas, path: []const u8) !FontId {
        const path_z = try self.gpa.dupeSentinel(u8, path, 0);
        defer self.gpa.free(path_z);
        const face = z3d_text_load_font_file(self.ctx, path_z.ptr) orelse {
            return error.FontLoadFailed;
        };
        errdefer z3d_text_free_font(face);
        const id: FontId = @intCast(self.faces.items.len);
        try self.faces.append(self.gpa, .{ .handle = face });
        return id;
    }

    pub fn loadFontMemory(self: *FontAtlas, bytes: []const u8) !FontId {
        if (bytes.len == 0) return error.FontLoadFailed;
        const face = z3d_text_load_font_memory(self.ctx, bytes.ptr, bytes.len) orelse {
            return error.FontLoadFailed;
        };
        errdefer z3d_text_free_font(face);
        const id: FontId = @intCast(self.faces.items.len);
        try self.faces.append(self.gpa, .{ .handle = face });
        return id;
    }

    pub fn setVariations(
        self: *FontAtlas,
        font_id: FontId,
        tags: []const u32,
        values: []const f32,
    ) void {
        if (font_id >= self.faces.items.len) return;
        if (tags.len == 0 or tags.len != values.len) return;
        const count = @min(tags.len, max_variation_axes);
        const face = &self.faces.items[font_id];
        if (z3d_text_set_variations(face.handle, tags.ptr, values.ptr, @intCast(count)) != 0) {
            face.variations_hash = hashVariations(tags[0..count], values[0..count]);
        }
    }

    pub fn variationsHash(self: *const FontAtlas, font_id: FontId) u64 {
        if (font_id >= self.faces.items.len) return 0;
        return self.faces.items[font_id].variations_hash;
    }

    pub fn metrics(self: *FontAtlas, font_id: FontId, px_size: u16) FontMetrics {
        if (font_id >= self.faces.items.len) {
            return .{
                .ascender = @floatFromInt(px_size),
                .descender = 0.0,
                .line_height = @floatFromInt(px_size),
            };
        }
        var out: FontMetrics = undefined;
        if (z3d_text_font_metrics(self.faces.items[font_id].handle, px_size, &out) == 0) {
            return .{
                .ascender = @floatFromInt(px_size),
                .descender = 0.0,
                .line_height = @floatFromInt(px_size),
            };
        }
        return out;
    }

    const ResolvedGlyph = struct {
        font_id: FontId,
        glyph_id: u32,
        x_advance: f32,
        x_offset: f32,
        y_offset: f32,
    };

    fn resolveGlyph(
        self: *FontAtlas,
        font_id: FontId,
        px_size: u16,
        utf8: []const u8,
        sg: Z3dShapedGlyph,
    ) ResolvedGlyph {
        var out: ResolvedGlyph = .{
            .font_id = font_id,
            .glyph_id = sg.glyph_id,
            .x_advance = sg.x_advance,
            .x_offset = sg.x_offset,
            .y_offset = sg.y_offset,
        };
        if (out.glyph_id == 0 and sg.cluster < utf8.len) {
            if (decodeUtf8Slice(utf8[sg.cluster..])) |decoded| {
                for (self.faces.items, 0..) |fb_face, fb_idx| {
                    if (fb_idx == font_id) continue;
                    const gid = z3d_text_has_codepoint(fb_face.handle, decoded.codepoint);
                    if (gid != 0) {
                        out.font_id = @intCast(fb_idx);
                        out.glyph_id = gid;
                        var single: [1]Z3dShapedGlyph = undefined;
                        const n = z3d_text_shape(
                            self.ctx,
                            fb_face.handle,
                            px_size,
                            decoded.slice.ptr,
                            @intCast(decoded.slice.len),
                            &single,
                            1,
                        );
                        if (n > 0) {
                            out.x_advance = single[0].x_advance;
                            out.x_offset = single[0].x_offset;
                            out.y_offset = single[0].y_offset;
                        }
                        break;
                    }
                }
            }
        }
        return out;
    }

    pub fn measureText(
        self: *FontAtlas,
        font_id: FontId,
        px_size: u16,
        utf8: []const u8,
    ) TextBounds {
        const m = self.metrics(font_id, px_size);
        if (utf8.len == 0 or font_id >= self.faces.items.len) {
            return .{ .width = 0.0, .height = m.line_height };
        }
        const face = self.faces.items[font_id].handle;
        const count = z3d_text_shape(
            self.ctx,
            face,
            px_size,
            utf8.ptr,
            @intCast(@min(utf8.len, std.math.maxInt(i32))),
            self.shape_scratch.ptr,
            max_shaped_glyphs_per_call,
        );
        var pen_x: f32 = 0.0;
        for (self.shape_scratch[0..count]) |sg| {
            const resolved = self.resolveGlyph(font_id, px_size, utf8, sg);
            pen_x += resolved.x_advance;
        }
        return .{ .width = pen_x, .height = m.line_height };
    }

    /// Shapes UTF-8 text via HarfBuzz, rasterizes missing glyphs into the R8 atlas,
    /// and appends quads. Returns error.AtlasFull instead of invalidating in-frame UVs.
    pub fn layoutText(
        self: *FontAtlas,
        font_id: FontId,
        px_size: u16,
        origin_x: f32,
        origin_y: f32,
        utf8: []const u8,
        out_quads: *std.ArrayList(PositionedGlyph),
        out_alloc: std.mem.Allocator,
    ) !f32 {
        return self.layoutTextWithColor(
            font_id,
            px_size,
            origin_x,
            origin_y,
            utf8,
            null,
            out_quads,
            out_alloc,
        );
    }

    /// Shapes UTF-8 text and routes color emoji glyphs (BGRA) into color_cache when provided.
    pub fn layoutTextWithColor(
        self: *FontAtlas,
        font_id: FontId,
        px_size: u16,
        origin_x: f32,
        origin_y: f32,
        utf8: []const u8,
        color_cache: ?*svg_mod.SvgCache,
        out_quads: *std.ArrayList(PositionedGlyph),
        out_alloc: std.mem.Allocator,
    ) !f32 {
        if (utf8.len == 0 or font_id >= self.faces.items.len) return 0.0;
        const m = self.metrics(font_id, px_size);
        const face = self.faces.items[font_id].handle;
        const count = z3d_text_shape(
            self.ctx,
            face,
            px_size,
            utf8.ptr,
            @intCast(@min(utf8.len, std.math.maxInt(i32))),
            self.shape_scratch.ptr,
            max_shaped_glyphs_per_call,
        );

        var pen_x = origin_x;
        const baseline_y = origin_y + m.ascender;
        for (self.shape_scratch[0..count]) |sg| {
            const resolved = self.resolveGlyph(font_id, px_size, utf8, sg);

            if (try self.getOrRasterizeGlyph(
                resolved.font_id,
                px_size,
                resolved.glyph_id,
                color_cache,
            )) |cg| {
                if (cg.has_bitmap) {
                    const gx = @round(pen_x + resolved.x_offset + cg.bearing_x);
                    const gy = @round(baseline_y - resolved.y_offset - cg.bearing_y);
                    try out_quads.append(out_alloc, .{
                        .x = gx,
                        .y = gy,
                        .w = @floatFromInt(cg.region.w),
                        .h = @floatFromInt(cg.region.h),
                        .uv = cg.region.uv,
                        .is_color = cg.is_color,
                    });
                }
            }
            pen_x += resolved.x_advance;
        }
        return pen_x - origin_x;
    }

    fn getOrRasterizeGlyph(
        self: *FontAtlas,
        font_id: FontId,
        px_size: u16,
        glyph_id: u32,
        color_cache: ?*svg_mod.SvgCache,
    ) !?CachedGlyph {
        const face_entry = self.faces.items[font_id];
        const key: GlyphKey = .{
            .font_id = font_id,
            .px_size = px_size,
            .glyph_id = glyph_id,
            .variations_hash = face_entry.variations_hash,
        };
        if (self.glyphs.get(key)) |cached| {
            if (!cached.is_color) return cached;
            if (color_cache) |svgs| {
                if (cached.color_atlas_generation == svgs.atlas.generation) {
                    return cached;
                }
            } else {
                return null;
            }
        }

        var bmp: Z3dGlyphBitmap = undefined;
        if (z3d_text_rasterize_glyph(face_entry.handle, px_size, glyph_id, &bmp) == 0) {
            return null;
        }
        if (bmp.width == 0 or bmp.height == 0 or bmp.pixels == null) {
            const empty: CachedGlyph = .{
                .region = .{ .x = 0, .y = 0, .w = 0, .h = 0, .uv = .{ 0, 0, 0, 0 } },
                .bearing_x = @floatFromInt(bmp.bearing_x),
                .bearing_y = @floatFromInt(bmp.bearing_y),
                .has_bitmap = false,
            };
            try self.glyphs.put(self.gpa, key, empty);
            return empty;
        }

        if (bmp.is_color != 0) {
            const svgs = color_cache orelse return null;
            const entry = try self.rasterizeColorGlyph(key, px_size, bmp, svgs);
            try self.glyphs.put(self.gpa, key, entry);
            return entry;
        }

        const region = self.atlas.allocate(bmp.width, bmp.height) orelse return error.AtlasFull;
        const stride: usize = @intCast(@abs(bmp.pitch));
        const src_len = stride * @as(usize, bmp.height);
        self.atlas.blit(region, bmp.pixels.?[0..src_len], stride);

        const entry: CachedGlyph = .{
            .region = region,
            .bearing_x = @floatFromInt(bmp.bearing_x),
            .bearing_y = @floatFromInt(bmp.bearing_y),
            .has_bitmap = true,
        };
        try self.glyphs.put(self.gpa, key, entry);
        return entry;
    }

    fn rasterizeColorGlyph(
        self: *FontAtlas,
        key: GlyphKey,
        px_size: u16,
        bmp: Z3dGlyphBitmap,
        svgs: *svg_mod.SvgCache,
    ) !CachedGlyph {
        const src_w: u32 = bmp.width;
        const src_h: u32 = bmp.height;
        const target_h: u32 = if (src_h > px_size) @max(@as(u32, px_size), 1) else src_h;
        const scale: f32 = @as(f32, @floatFromInt(target_h)) / @as(f32, @floatFromInt(src_h));
        const target_w: u32 = @max(
            @as(u32, @intFromFloat(@round(@as(f32, @floatFromInt(src_w)) * scale))),
            1,
        );
        const rgba = try self.gpa.alloc(u8, @as(usize, target_w) * @as(usize, target_h) * 4);
        defer self.gpa.free(rgba);

        const src_stride: usize = @intCast(@abs(bmp.pitch));
        const src_ptr = bmp.pixels.?;
        for (0..target_h) |dy| {
            const sy = @min((dy * src_h) / target_h, src_h - 1);
            for (0..target_w) |dx| {
                const sx = @min((dx * src_w) / target_w, src_w - 1);
                const s_off = sy * src_stride + sx * 4;
                const d_off = (dy * target_w + dx) * 4;
                const b = src_ptr[s_off + 0];
                const g = src_ptr[s_off + 1];
                const r = src_ptr[s_off + 2];
                const a = src_ptr[s_off + 3];
                // FreeType BGRA bitmaps are premultiplied; unpremultiply for straight RGBA atlas.
                if (a > 0 and a < 255) {
                    const a32: u32 = a;
                    rgba[d_off + 0] = @intCast(@min((@as(u32, r) * 255) / a32, 255));
                    rgba[d_off + 1] = @intCast(@min((@as(u32, g) * 255) / a32, 255));
                    rgba[d_off + 2] = @intCast(@min((@as(u32, b) * 255) / a32, 255));
                } else {
                    rgba[d_off + 0] = r;
                    rgba[d_off + 1] = g;
                    rgba[d_off + 2] = b;
                }
                rgba[d_off + 3] = a;
            }
        }

        const hash = std.hash.Wyhash.hash(0xE0F1, std.mem.asBytes(&key));
        const region = try svgs.insertRgba(hash, @intCast(target_w), @intCast(target_h), rgba);
        return .{
            .region = region,
            .bearing_x = @as(f32, @floatFromInt(bmp.bearing_x)) * scale,
            .bearing_y = @as(f32, @floatFromInt(bmp.bearing_y)) * scale,
            .has_bitmap = true,
            .is_color = true,
            .color_atlas_generation = svgs.atlas.generation,
        };
    }
};

pub fn hashVariations(tags: []const u32, values: []const f32) u64 {
    std.debug.assert(tags.len == values.len);
    var hasher = std.hash.Wyhash.init(0x56415253);
    for (tags, values) |tag, raw_val| {
        const val: f32 = if (raw_val == 0.0) 0.0 else raw_val;
        const bits: u32 = @bitCast(val);
        hasher.update(std.mem.asBytes(&tag));
        hasher.update(std.mem.asBytes(&bits));
    }
    return hasher.final();
}

const DecodedUtf8 = struct {
    codepoint: u32,
    slice: []const u8,
};

fn decodeUtf8Slice(bytes: []const u8) ?DecodedUtf8 {
    if (bytes.len == 0) return null;
    const len = std.unicode.utf8ByteSequenceLength(bytes[0]) catch return null;
    if (len > bytes.len) return null;
    const cp = std.unicode.utf8Decode(bytes[0..len]) catch return null;
    return .{ .codepoint = @intCast(cp), .slice = bytes[0..len] };
}

test "font atlas initializes and handles missing font" {
    var fa = try FontAtlas.init(std.testing.allocator, 256);
    defer fa.deinit();

    const bounds = fa.measureText(0, 16, "Hello");
    try std.testing.expectEqual(@as(f32, 0.0), bounds.width);
    try std.testing.expectEqual(@as(f32, 16.0), bounds.height);
    try std.testing.expectError(error.FontLoadFailed, fa.loadFontMemory(&.{}));
}

test "variation hash distinguishes axis values and canonicalizes negative zero" {
    const wght: u32 = 0x77676874;
    const h_regular = hashVariations(&.{wght}, &.{400.0});
    const h_bold = hashVariations(&.{wght}, &.{700.0});
    try std.testing.expect(h_regular != h_bold);

    const h_pos_zero = hashVariations(&.{wght}, &.{0.0});
    const h_neg_zero = hashVariations(&.{wght}, &.{-0.0});
    try std.testing.expectEqual(h_pos_zero, h_neg_zero);
}

test "glyph key includes variations hash for variable font caching" {
    const k1: GlyphKey = .{
        .font_id = 0,
        .px_size = 16,
        .glyph_id = 42,
        .variations_hash = hashVariations(&.{0x77676874}, &.{400.0}),
    };
    const k2: GlyphKey = .{
        .font_id = 0,
        .px_size = 16,
        .glyph_id = 42,
        .variations_hash = hashVariations(&.{0x77676874}, &.{700.0}),
    };
    try std.testing.expect(!std.meta.eql(k1, k2));
}
