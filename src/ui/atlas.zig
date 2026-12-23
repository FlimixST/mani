const std = @import("std");

pub const AtlasRegion = struct {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    uv: [4]f32,
};

pub const DirtyBand = struct {
    y_min: u32,
    y_max: u32,
};

const history_capacity: usize = 32;

const DirtySpan = struct {
    version: u64 = 0,
    y_min: u32 = 0,
    y_max: u32 = 0,
};

/// Fixed-size CPU texture atlas with shelf packing and lock-free versioned dirty-band tracking.
/// Renderers track their own uploaded_version instead of mutating shared atlas state.
pub const Atlas = struct {
    gpa: std.mem.Allocator,
    width: u32,
    height: u32,
    bytes_per_pixel: u32,
    pixels: []u8,
    cursor_x: u32 = 1,
    cursor_y: u32 = 1,
    shelf_h: u32 = 0,
    dirty_y_min: u32 = 0,
    dirty_y_max: u32 = 0,
    version: u64 = 1,
    generation: u64 = 1,
    history: [history_capacity]DirtySpan = @splat(.{}),
    history_head: usize = 0,

    pub fn init(
        gpa: std.mem.Allocator,
        width: u32,
        height: u32,
        bytes_per_pixel: u32,
    ) !Atlas {
        std.debug.assert(width > 0);
        std.debug.assert(height > 0);
        std.debug.assert(bytes_per_pixel == 1 or bytes_per_pixel == 4);
        const total: usize = @as(usize, width) * @as(usize, height) * @as(usize, bytes_per_pixel);
        const pixels = try gpa.alloc(u8, total);
        @memset(pixels, 0);
        var atlas: Atlas = .{
            .gpa = gpa,
            .width = width,
            .height = height,
            .bytes_per_pixel = bytes_per_pixel,
            .pixels = pixels,
            .dirty_y_min = 0,
            .dirty_y_max = height,
        };
        atlas.recordDirtySpan(0, height);
        return atlas;
    }

    pub fn deinit(self: *Atlas) void {
        self.gpa.free(self.pixels);
        self.* = undefined;
    }

    pub fn reset(self: *Atlas) void {
        @memset(self.pixels, 0);
        self.cursor_x = 1;
        self.cursor_y = 1;
        self.shelf_h = 0;
        self.dirty_y_min = 0;
        self.dirty_y_max = self.height;
        self.generation += 1;
        self.version += 1;
        self.recordDirtySpan(0, self.height);
    }

    pub fn allocate(self: *Atlas, w: u32, h: u32) ?AtlasRegion {
        if (w == 0 or h == 0) return null;
        const pad: u32 = 1;
        if (w + pad * 2 > self.width or h + pad * 2 > self.height) return null;

        if (self.cursor_x + w + pad > self.width) {
            self.cursor_x = pad;
            self.cursor_y += self.shelf_h + pad;
            self.shelf_h = 0;
        }
        if (self.cursor_y + h + pad > self.height) return null;

        const rx = self.cursor_x;
        const ry = self.cursor_y;
        self.cursor_x += w + pad;
        if (h > self.shelf_h) {
            self.shelf_h = h;
        }

        const inv_w = 1.0 / @as(f32, @floatFromInt(self.width));
        const inv_h = 1.0 / @as(f32, @floatFromInt(self.height));
        return .{
            .x = rx,
            .y = ry,
            .w = w,
            .h = h,
            .uv = .{
                @as(f32, @floatFromInt(rx)) * inv_w,
                @as(f32, @floatFromInt(ry)) * inv_h,
                @as(f32, @floatFromInt(rx + w)) * inv_w,
                @as(f32, @floatFromInt(ry + h)) * inv_h,
            },
        };
    }

    pub fn blit(self: *Atlas, region: AtlasRegion, src: []const u8, src_stride_bytes: usize) void {
        if (region.w == 0 or region.h == 0) return;
        const bpp: usize = self.bytes_per_pixel;
        const row_bytes = @as(usize, region.w) * bpp;
        const dst_stride = @as(usize, self.width) * bpp;
        for (0..region.h) |row| {
            const dst_off = (@as(usize, region.y) + row) * dst_stride +
                @as(usize, region.x) * bpp;
            const src_off = row * src_stride_bytes;
            if (src_off + row_bytes <= src.len and dst_off + row_bytes <= self.pixels.len) {
                @memcpy(
                    self.pixels[dst_off .. dst_off + row_bytes],
                    src[src_off .. src_off + row_bytes],
                );
            }
        }
        const y0 = @min(region.y, self.height);
        const y1 = @min(region.y + region.h, self.height);
        self.dirty_y_min = @min(self.dirty_y_min, y0);
        self.dirty_y_max = @max(self.dirty_y_max, y1);
        self.version += 1;
        self.recordDirtySpan(y0, y1);
    }

    /// Returns the union of dirty rows modified after uploaded_version, or null if up to date.
    pub fn dirtyBandSince(self: *const Atlas, uploaded_version: u64) ?DirtyBand {
        if (uploaded_version >= self.version) return null;
        if (uploaded_version == 0 or self.version - uploaded_version > history_capacity) {
            return .{ .y_min = 0, .y_max = self.height };
        }

        var y_min: u32 = self.height;
        var y_max: u32 = 0;
        var found = false;
        for (self.history) |span| {
            if (span.version > uploaded_version and span.version <= self.version) {
                y_min = @min(y_min, span.y_min);
                y_max = @max(y_max, span.y_max);
                found = true;
            }
        }
        if (!found or y_max <= y_min) {
            return .{ .y_min = 0, .y_max = self.height };
        }
        return .{ .y_min = y_min, .y_max = y_max };
    }

    fn recordDirtySpan(self: *Atlas, y_min: u32, y_max: u32) void {
        self.history[self.history_head] = .{
            .version = self.version,
            .y_min = y_min,
            .y_max = y_max,
        };
        self.history_head = (self.history_head + 1) % history_capacity;
    }
};

test "atlas shelf packer allocates non-overlapping regions" {
    var atlas = try Atlas.init(std.testing.allocator, 64, 64, 1);
    defer atlas.deinit();

    const a = atlas.allocate(20, 16) orelse return error.AllocFailed;
    const b = atlas.allocate(20, 16) orelse return error.AllocFailed;
    const c = atlas.allocate(30, 16) orelse return error.AllocFailed;

    try std.testing.expectEqual(a.y, b.y);
    try std.testing.expect(b.x >= a.x + a.w);
    try std.testing.expect(c.y >= a.y + a.h);
}

test "atlas versioned dirty bands serve multiple independent renderers" {
    var atlas = try Atlas.init(std.testing.allocator, 64, 64, 4);
    defer atlas.deinit();

    var renderer_a_version: u64 = 0;
    var renderer_b_version: u64 = 0;

    // Initial sync sees full atlas.
    const init_band = atlas.dirtyBandSince(renderer_a_version).?;
    try std.testing.expectEqual(@as(u32, 0), init_band.y_min);
    try std.testing.expectEqual(@as(u32, 64), init_band.y_max);
    renderer_a_version = atlas.version;
    renderer_b_version = atlas.version;
    try std.testing.expect(atlas.dirtyBandSince(renderer_a_version) == null);

    // Blit into first shelf; renderer A syncs while renderer B stays behind.
    const r1 = atlas.allocate(40, 10) orelse return error.AllocFailed;
    var pixels: [40 * 10 * 4]u8 = @splat(255);
    atlas.blit(r1, &pixels, 40 * 4);

    const band_a1 = atlas.dirtyBandSince(renderer_a_version).?;
    try std.testing.expectEqual(r1.y, band_a1.y_min);
    try std.testing.expectEqual(r1.y + r1.h, band_a1.y_max);
    renderer_a_version = atlas.version;

    // Blit into second shelf; renderer B must receive the union of both shelves.
    const r2 = atlas.allocate(40, 12) orelse return error.AllocFailed;
    var pixels2: [40 * 12 * 4]u8 = @splat(128);
    atlas.blit(r2, &pixels2, 40 * 4);

    const band_a2 = atlas.dirtyBandSince(renderer_a_version).?;
    try std.testing.expectEqual(r2.y, band_a2.y_min);
    try std.testing.expectEqual(r2.y + r2.h, band_a2.y_max);

    const band_b = atlas.dirtyBandSince(renderer_b_version).?;
    try std.testing.expectEqual(r1.y, band_b.y_min);
    try std.testing.expectEqual(r2.y + r2.h, band_b.y_max);

    // Reset increments generation and version and marks full height dirty.
    const prev_gen = atlas.generation;
    atlas.reset();
    try std.testing.expectEqual(prev_gen + 1, atlas.generation);
    const reset_band = atlas.dirtyBandSince(renderer_a_version).?;
    try std.testing.expectEqual(@as(u32, 0), reset_band.y_min);
    try std.testing.expectEqual(@as(u32, 64), reset_band.y_max);
}
