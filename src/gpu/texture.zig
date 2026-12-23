const std = @import("std");
const builtin = @import("builtin");
const zgpu = @import("zgpu");
const wgpu = zgpu.wgpu;
const zstbi = @import("zstbi");
const asset = @import("../core/asset.zig");
const color = @import("../core/color.zig");

pub const TextureColorSpace = asset.TextureColorSpace;

pub const GpuTexture = struct {
    texture: zgpu.TextureHandle = .{},
    view: zgpu.TextureViewHandle = .{},
    width_px: u32 = 0,
    height_px: u32 = 0,
    mip_levels: u32 = 1,
    color_space: TextureColorSpace = .srgb,

    pub fn deinit(self: *GpuTexture, gctx: *zgpu.GraphicsContext) void {
        gctx.releaseResource(self.view);
        gctx.releaseResource(self.texture);
        self.* = .{};
    }
};

pub fn computeMipLevelCount(width_px: u32, height_px: u32) u32 {
    std.debug.assert(width_px > 0);
    std.debug.assert(height_px > 0);
    var dim = @max(width_px, height_px);
    var levels: u32 = 1;
    while (dim > 1) : (dim >>= 1) {
        levels += 1;
    }
    return levels;
}

pub fn formatForColorSpace(color_space: TextureColorSpace) wgpu.TextureFormat {
    return switch (color_space) {
        .srgb => .rgba8_unorm_srgb,
        .linear => .rgba8_unorm,
    };
}

/// Uploads an RGBA8 image with full mipmap chain. sRGB textures are downsampled
/// in linear light so minified mip levels do not darken.
pub fn uploadRgba8(
    gpa: std.mem.Allocator,
    gctx: *zgpu.GraphicsContext,
    width_px: u32,
    height_px: u32,
    pixels: []const u8,
    color_space: TextureColorSpace,
    generate_mips: bool,
) !GpuTexture {
    std.debug.assert(width_px > 0);
    std.debug.assert(height_px > 0);
    std.debug.assert(pixels.len >= @as(usize, width_px) * @as(usize, height_px) * 4);

    const mip_levels: u32 = if (generate_mips) computeMipLevelCount(width_px, height_px) else 1;
    const format = formatForColorSpace(color_space);

    const tex = gctx.createTexture(.{
        .usage = .{ .texture_binding = true, .copy_dst = true },
        .dimension = .tdim_2d,
        .size = .{
            .width = width_px,
            .height = height_px,
            .depth_or_array_layers = 1,
        },
        .format = format,
        .mip_level_count = mip_levels,
        .sample_count = 1,
    });
    errdefer gctx.releaseResource(tex);

    const view = gctx.createTextureView(tex, .{
        .format = format,
        .dimension = .tvdim_2d,
        .mip_level_count = mip_levels,
        .array_layer_count = 1,
    });
    errdefer gctx.releaseResource(view);

    var result: GpuTexture = .{
        .texture = tex,
        .view = view,
        .width_px = width_px,
        .height_px = height_px,
        .mip_levels = mip_levels,
        .color_space = color_space,
    };
    try uploadMipChain(gpa, gctx, &result, pixels);
    return result;
}

/// Updates mip 0 and regenerates all lower mip levels if the texture has mipmaps.
pub fn updateRgba8(
    gpa: std.mem.Allocator,
    gctx: *zgpu.GraphicsContext,
    gpu_tex: *const GpuTexture,
    pixels: []const u8,
) !void {
    std.debug.assert(gpu_tex.width_px > 0);
    std.debug.assert(gpu_tex.height_px > 0);
    std.debug.assert(pixels.len >= @as(usize, gpu_tex.width_px) * @as(usize, gpu_tex.height_px) * 4);
    try uploadMipChain(gpa, gctx, gpu_tex, pixels);
}

pub fn createSolidRgba8(
    gpa: std.mem.Allocator,
    gctx: *zgpu.GraphicsContext,
    rgba: [4]u8,
    color_space: TextureColorSpace,
) !GpuTexture {
    return uploadRgba8(gpa, gctx, 1, 1, &rgba, color_space, false);
}

/// Loads a TextureSource from raw pixels, encoded bytes, or disk path.
/// Normalizes Windows backslashes and falls back to case-insensitive lookup.
pub fn loadFromSource(
    gpa: std.mem.Allocator,
    gctx: *zgpu.GraphicsContext,
    source: asset.TextureSource,
    generate_mips: bool,
) !GpuTexture {
    switch (source.data) {
        .rgba8 => |raw| {
            return uploadRgba8(
                gpa,
                gctx,
                raw.width_px,
                raw.height_px,
                raw.pixels,
                source.color_space,
                generate_mips,
            );
        },
        .encoded_bytes => |bytes| {
            var img = try zstbi.Image.loadFromMemory(bytes, 4);
            defer img.deinit();
            return uploadRgba8(
                gpa,
                gctx,
                img.width,
                img.height,
                img.data,
                source.color_space,
                generate_mips,
            );
        },
        .file_path => |raw_path| {
            const resolved = try resolveAssetPath(gpa, raw_path);
            defer gpa.free(resolved);

            const resolved_z = try gpa.dupeSentinel(u8, resolved, 0);
            defer gpa.free(resolved_z);

            var img = zstbi.Image.loadFromFile(resolved_z, 4) catch |err| blk: {
                if (resolveCaseInsensitivePath(gpa, resolved)) |ci_path| {
                    defer gpa.free(ci_path);
                    const ci_z = try gpa.dupeSentinel(u8, ci_path, 0);
                    defer gpa.free(ci_z);
                    break :blk try zstbi.Image.loadFromFile(ci_z, 4);
                }
                return err;
            };
            defer img.deinit();
            return uploadRgba8(
                gpa,
                gctx,
                img.width,
                img.height,
                img.data,
                source.color_space,
                generate_mips,
            );
        },
    }
}

fn uploadMipChain(
    gpa: std.mem.Allocator,
    gctx: *zgpu.GraphicsContext,
    gpu_tex: *const GpuTexture,
    base_pixels: []const u8,
) !void {
    const raw_tex = gctx.lookupResource(gpu_tex.texture) orelse return error.InvalidGpuTexture;
    const base_size = @as(usize, gpu_tex.width_px) * @as(usize, gpu_tex.height_px) * 4;
    writeMipLevel(gctx, raw_tex, 0, gpu_tex.width_px, gpu_tex.height_px, base_pixels[0..base_size]);

    if (gpu_tex.mip_levels <= 1) return;

    var cur_w = gpu_tex.width_px;
    var cur_h = gpu_tex.height_px;
    var owned_prev: ?[]u8 = null;
    defer if (owned_prev) |buf| gpa.free(buf);

    var cur_src: []const u8 = base_pixels[0..base_size];
    var level: u32 = 1;
    while (level < gpu_tex.mip_levels) : (level += 1) {
        const next_w = @max(1, cur_w >> 1);
        const next_h = @max(1, cur_h >> 1);
        const next_buf = try gpa.alloc(u8, @as(usize, next_w) * @as(usize, next_h) * 4);
        downsample2x(cur_src, cur_w, cur_h, next_buf, next_w, next_h, gpu_tex.color_space);
        writeMipLevel(gctx, raw_tex, level, next_w, next_h, next_buf);

        if (owned_prev) |old| gpa.free(old);
        owned_prev = next_buf;
        cur_src = next_buf;
        cur_w = next_w;
        cur_h = next_h;
    }
}

fn writeMipLevel(
    gctx: *zgpu.GraphicsContext,
    raw_tex: wgpu.Texture,
    mip_level: u32,
    width_px: u32,
    height_px: u32,
    pixels: []const u8,
) void {
    gctx.queue.writeTexture(
        .{
            .texture = raw_tex,
            .mip_level = mip_level,
            .origin = .{ .x = 0, .y = 0, .z = 0 },
            .aspect = .all,
        },
        .{
            .offset = 0,
            .bytes_per_row = width_px * 4,
            .rows_per_image = height_px,
        },
        .{
            .width = width_px,
            .height = height_px,
            .depth_or_array_layers = 1,
        },
        u8,
        pixels,
    );
}

pub fn downsample2x(
    src: []const u8,
    src_w: u32,
    src_h: u32,
    dst: []u8,
    dst_w: u32,
    dst_h: u32,
    color_space: TextureColorSpace,
) void {
    var y: u32 = 0;
    while (y < dst_h) : (y += 1) {
        const sy0 = y * 2;
        const sy1 = @min(sy0 + 1, src_h - 1);
        var x: u32 = 0;
        while (x < dst_w) : (x += 1) {
            const sx0 = x * 2;
            const sx1 = @min(sx0 + 1, src_w - 1);

            const p00 = (@as(usize, sy0) * @as(usize, src_w) + @as(usize, sx0)) * 4;
            const p10 = (@as(usize, sy0) * @as(usize, src_w) + @as(usize, sx1)) * 4;
            const p01 = (@as(usize, sy1) * @as(usize, src_w) + @as(usize, sx0)) * 4;
            const p11 = (@as(usize, sy1) * @as(usize, src_w) + @as(usize, sx1)) * 4;
            const dst_offset = (@as(usize, y) * @as(usize, dst_w) + @as(usize, x)) * 4;

            switch (color_space) {
                .srgb => {
                    inline for (0..3) |c| {
                        const avg = 0.25 * (color.srgb8ToLinear(src[p00 + c]) +
                            color.srgb8ToLinear(src[p10 + c]) +
                            color.srgb8ToLinear(src[p01 + c]) +
                            color.srgb8ToLinear(src[p11 + c]));
                        dst[dst_offset + c] = color.linearToSrgb8(avg);
                    }
                    const a_sum: u32 = @as(u32, src[p00 + 3]) + @as(u32, src[p10 + 3]) +
                        @as(u32, src[p01 + 3]) + @as(u32, src[p11 + 3]);
                    dst[dst_offset + 3] = @intCast((a_sum + 2) >> 2);
                },
                .linear => {
                    inline for (0..4) |c| {
                        const sum: u32 = @as(u32, src[p00 + c]) + @as(u32, src[p10 + c]) +
                            @as(u32, src[p01 + c]) + @as(u32, src[p11 + c]);
                        dst[dst_offset + c] = @intCast((sum + 2) >> 2);
                    }
                },
            }
        }
    }
}

fn resolveAssetPath(gpa: std.mem.Allocator, raw_path: []const u8) ![]u8 {
    const normalized = try gpa.dupe(u8, raw_path);
    for (normalized) |*ch| {
        if (ch.* == '\\') ch.* = '/';
    }
    return normalized;
}

fn resolveCaseInsensitivePath(gpa: std.mem.Allocator, path: []const u8) ?[]u8 {
    if (builtin.target.os.tag == .windows) return null;
    if (path.len == 0) return null;

    var current: std.ArrayList(u8) = .empty;
    defer current.deinit(gpa);

    var it = std.mem.splitScalar(u8, path, '/');
    if (path[0] == '/') {
        current.append(gpa, '/') catch return null;
        _ = it.next();
    }

    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        const dir_path = if (current.items.len == 0) "." else current.items;
        const dir_z = gpa.dupeSentinel(u8, dir_path, 0) catch return null;
        defer gpa.free(dir_z);

        const dir = std.c.opendir(dir_z) orelse return null;
        defer _ = std.c.closedir(dir);

        var matched: ?[]u8 = null;
        while (std.c.readdir(dir)) |entry| {
            const name_ptr: [*:0]const u8 = @ptrCast(&entry.name);
            const name = std.mem.span(name_ptr);
            if (std.ascii.eqlIgnoreCase(name, seg)) {
                matched = gpa.dupe(u8, name) catch return null;
                break;
            }
        }
        const m = matched orelse return null;
        defer gpa.free(m);

        if (current.items.len > 0 and current.items[current.items.len - 1] != '/') {
            current.append(gpa, '/') catch return null;
        }
        current.appendSlice(gpa, m) catch return null;
    }

    return current.toOwnedSlice(gpa) catch null;
}

test "srgb downsample preserves linear light average" {
    // Two black and two white sRGB pixels average to 0.5 linear (~188 sRGB), not 128.
    const src = [_]u8{
        0,   0,   0,   255, 255, 255, 255, 255,
        255, 255, 255, 255, 0,   0,   0,   255,
    };
    var dst_srgb: [4]u8 = undefined;
    downsample2x(&src, 2, 2, &dst_srgb, 1, 1, .srgb);
    try std.testing.expect(dst_srgb[0] >= 186 and dst_srgb[0] <= 190);
    try std.testing.expectEqual(@as(u8, 255), dst_srgb[3]);

    var dst_lin: [4]u8 = undefined;
    downsample2x(&src, 2, 2, &dst_lin, 1, 1, .linear);
    try std.testing.expectEqual(@as(u8, 128), dst_lin[0]);
}
