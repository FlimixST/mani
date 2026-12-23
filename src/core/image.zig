const std = @import("std");
const zstbi = @import("zstbi");

const assert = std.debug.assert;

pub const file_size_max: usize = 64 * 1024 * 1024;
pub const dimension_px_max: u32 = 16384;

extern fn WebPGetInfo(
    data: [*]const u8,
    data_size: usize,
    width: ?*c_int,
    height: ?*c_int,
) c_int;

extern fn WebPDecodeRGBA(
    data: [*]const u8,
    data_size: usize,
    width: *c_int,
    height: *c_int,
) ?[*]u8;

extern fn WebPFree(ptr: ?*anyopaque) void;

/// Decoded RGBA8 image owned by the caller's allocator.
pub const DecodedImage = struct {
    width: u32,
    height: u32,
    pixels: []u8,

    pub fn deinit(self: *DecodedImage, gpa: std.mem.Allocator) void {
        if (self.pixels.len > 0) {
            gpa.free(self.pixels);
        }
        self.* = .{
            .width = 0,
            .height = 0,
            .pixels = &.{},
        };
    }
};

pub fn isWebp(bytes: []const u8) bool {
    if (bytes.len < 12) return false;
    return std.mem.eql(u8, bytes[0..4], "RIFF") and
        std.mem.eql(u8, bytes[8..12], "WEBP");
}

/// Decodes PNG, JPEG, BMP, TGA, GIF, or WebP from memory into RGBA8 pixels.
/// Pass max_dim_px > 0 to downscale images whose larger dimension exceeds the limit.
pub fn decodeMemory(
    gpa: std.mem.Allocator,
    bytes: []const u8,
    max_dim_px: u32,
) !DecodedImage {
    if (bytes.len == 0) return error.InvalidImage;
    if (isWebp(bytes)) {
        return decodeWebpMemory(gpa, bytes, max_dim_px);
    }
    return decodeStbiMemory(gpa, bytes, max_dim_px);
}

/// Reads an image file from disk and decodes it into RGBA8 pixels.
pub fn decodeFile(
    gpa: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    max_dim_px: u32,
) !DecodedImage {
    if (path.len == 0) return error.InvalidImage;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        path,
        gpa,
        .limited(file_size_max),
    );
    defer gpa.free(bytes);
    return decodeMemory(gpa, bytes, max_dim_px);
}

fn decodeWebpMemory(
    gpa: std.mem.Allocator,
    bytes: []const u8,
    max_dim_px: u32,
) !DecodedImage {
    var probe_w: c_int = 0;
    var probe_h: c_int = 0;
    if (WebPGetInfo(bytes.ptr, bytes.len, &probe_w, &probe_h) == 0) {
        return error.InvalidImage;
    }
    if (probe_w <= 0 or probe_h <= 0) return error.InvalidImage;
    if (probe_w > dimension_px_max or probe_h > dimension_px_max) {
        return error.ImageTooLarge;
    }

    var raw_w: c_int = 0;
    var raw_h: c_int = 0;
    const raw_ptr = WebPDecodeRGBA(bytes.ptr, bytes.len, &raw_w, &raw_h) orelse {
        return error.ImageDecodeFailed;
    };
    defer WebPFree(raw_ptr);

    if (raw_w <= 0 or raw_h <= 0) return error.InvalidImage;
    const src_w: u32 = @intCast(raw_w);
    const src_h: u32 = @intCast(raw_h);
    const byte_count = @as(usize, src_w) * @as(usize, src_h) * 4;
    return finalizeRgba(gpa, raw_ptr[0..byte_count], src_w, src_h, max_dim_px);
}

fn decodeStbiMemory(
    gpa: std.mem.Allocator,
    bytes: []const u8,
    max_dim_px: u32,
) !DecodedImage {
    if (!zstbi.isInitialized()) return error.LibraryUninitialized;
    var img = try zstbi.Image.loadFromMemory(bytes, 4);
    defer img.deinit();
    if (img.width == 0 or img.height == 0) return error.InvalidImage;
    if (img.width > dimension_px_max or img.height > dimension_px_max) {
        return error.ImageTooLarge;
    }
    return finalizeRgba(gpa, img.data, img.width, img.height, max_dim_px);
}

fn finalizeRgba(
    gpa: std.mem.Allocator,
    src_pixels: []const u8,
    src_w: u32,
    src_h: u32,
    max_dim_px: u32,
) !DecodedImage {
    assert(src_w > 0);
    assert(src_h > 0);
    assert(src_pixels.len >= @as(usize, src_w) * @as(usize, src_h) * 4);

    if (max_dim_px > 0 and (src_w > max_dim_px or src_h > max_dim_px)) {
        const target = fitDimensions(src_w, src_h, max_dim_px);
        const dst_len = @as(usize, target.w) * @as(usize, target.h) * 4;
        const dst = try gpa.alloc(u8, dst_len);
        errdefer gpa.free(dst);
        downsampleRgba(src_pixels, src_w, src_h, dst, target.w, target.h);
        return .{
            .width = target.w,
            .height = target.h,
            .pixels = dst,
        };
    }

    const byte_count = @as(usize, src_w) * @as(usize, src_h) * 4;
    const copy = try gpa.dupe(u8, src_pixels[0..byte_count]);
    return .{
        .width = src_w,
        .height = src_h,
        .pixels = copy,
    };
}

pub fn fitDimensions(src_w: u32, src_h: u32, max_dim_px: u32) struct { w: u32, h: u32 } {
    assert(src_w > 0);
    assert(src_h > 0);
    assert(max_dim_px > 0);
    if (src_w >= src_h) {
        const h: u32 = @max(1, @as(u32, @intCast((@as(u64, src_h) * max_dim_px) / src_w)));
        return .{ .w = max_dim_px, .h = h };
    } else {
        const w: u32 = @max(1, @as(u32, @intCast((@as(u64, src_w) * max_dim_px) / src_h)));
        return .{ .w = w, .h = max_dim_px };
    }
}

/// Downscales straight RGBA8 pixels using an alpha-weighted area box filter.
pub fn downsampleRgba(
    src: []const u8,
    src_w: u32,
    src_h: u32,
    dst: []u8,
    dst_w: u32,
    dst_h: u32,
) void {
    assert(src_w > 0);
    assert(src_h > 0);
    assert(dst_w > 0);
    assert(dst_h > 0);
    assert(src.len >= @as(usize, src_w) * @as(usize, src_h) * 4);
    assert(dst.len >= @as(usize, dst_w) * @as(usize, dst_h) * 4);

    for (0..dst_h) |y| {
        const sy0 = (y * src_h) / dst_h;
        const sy1 = @max(sy0 + 1, @min(@as(usize, src_h), @divCeil((y + 1) * src_h, dst_h)));
        for (0..dst_w) |x| {
            const sx0 = (x * src_w) / dst_w;
            const sx1 = @max(sx0 + 1, @min(@as(usize, src_w), @divCeil((x + 1) * src_w, dst_w)));
            var sum_r: u32 = 0;
            var sum_g: u32 = 0;
            var sum_b: u32 = 0;
            var sum_a: u32 = 0;
            var count: u32 = 0;
            var sy = sy0;
            while (sy < sy1) : (sy += 1) {
                const row = sy * src_w * 4;
                var sx = sx0;
                while (sx < sx1) : (sx += 1) {
                    const off = row + sx * 4;
                    const a: u32 = src[off + 3];
                    sum_r += @as(u32, src[off]) * a;
                    sum_g += @as(u32, src[off + 1]) * a;
                    sum_b += @as(u32, src[off + 2]) * a;
                    sum_a += a;
                    count += 1;
                }
            }
            const dst_off = (y * dst_w + x) * 4;
            if (sum_a > 0) {
                dst[dst_off] = @intCast(sum_r / sum_a);
                dst[dst_off + 1] = @intCast(sum_g / sum_a);
                dst[dst_off + 2] = @intCast(sum_b / sum_a);
                dst[dst_off + 3] = @intCast(sum_a / count);
            } else {
                dst[dst_off] = 0;
                dst[dst_off + 1] = 0;
                dst[dst_off + 2] = 0;
                dst[dst_off + 3] = 0;
            }
        }
    }
}

test "isWebp recognizes RIFF WEBP header" {
    try std.testing.expect(isWebp("RIFF\x1a\x00\x00\x00WEBPVP8L"));
    try std.testing.expect(!isWebp("\x89PNG\r\n\x1a\n0000"));
    try std.testing.expect(!isWebp("short"));
}

test "decodeMemory decodes lossless 1x1 webp into RGBA" {
    // 1x1 lossless WebP (VP8L) pixel: RGBA(255, 0, 128, 255).
    const webp_1x1 = [_]u8{
        0x52, 0x49, 0x46, 0x46, 0x1a, 0x00, 0x00, 0x00,
        0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x4c,
        0x0d, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00,
        0x10, 0x07, 0x10, 0x11, 0x11, 0x88, 0x88, 0xfe,
        0x07, 0x00,
    };
    var img = try decodeMemory(std.testing.allocator, &webp_1x1, 0);
    defer img.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(u32, 1), img.width);
    try std.testing.expectEqual(@as(u32, 1), img.height);
    try std.testing.expectEqual(@as(usize, 4), img.pixels.len);
}

test "downsampleRgba averages 2x2 block into 1x1 pixel" {
    const src = [_]u8{
        100, 0, 0, 255, 200, 0, 0, 255,
        100, 0, 0, 255, 200, 0, 0, 255,
    };
    var dst: [4]u8 = undefined;
    downsampleRgba(&src, 2, 2, &dst, 1, 1);
    try std.testing.expectEqual([4]u8{ 150, 0, 0, 255 }, dst);
}
