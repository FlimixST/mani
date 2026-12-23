const std = @import("std");
const atlas_mod = @import("atlas.zig");

extern fn z3d_svg_rasterize_memory(
    svg_bytes: [*]const u8,
    svg_len: usize,
    width: c_int,
    height: c_int,
    out_rgba: [*]u8,
) c_int;

extern fn z3d_svg_rasterize_file(
    path: [*:0]const u8,
    width: c_int,
    height: c_int,
    out_rgba: [*]u8,
) c_int;

const KeyKind = enum(u8) {
    memory = 0,
    file = 1,
    raw = 2,
};

const SvgKey = struct {
    kind: KeyKind,
    width: u16,
    height: u16,
    raw_id: u64 = 0,
    bytes: []const u8 = &.{},
};

const SvgKeyContext = struct {
    pub fn hash(_: SvgKeyContext, key: SvgKey) u64 {
        var hasher = std.hash.Wyhash.init(0x5356474B);
        const kind_byte: [1]u8 = .{@backingInt(key.kind)};
        hasher.update(&kind_byte);
        hasher.update(std.mem.asBytes(&key.width));
        hasher.update(std.mem.asBytes(&key.height));
        hasher.update(std.mem.asBytes(&key.raw_id));
        hasher.update(key.bytes);
        return hasher.final();
    }

    pub fn eql(_: SvgKeyContext, a: SvgKey, b: SvgKey) bool {
        if (a.kind != b.kind) return false;
        if (a.width != b.width or a.height != b.height) return false;
        if (a.raw_id != b.raw_id) return false;
        return std.mem.eql(u8, a.bytes, b.bytes);
    }
};

const EntryMap = std.HashMapUnmanaged(SvgKey, atlas_mod.AtlasRegion, SvgKeyContext, 80);

/// Rasterizes SVGs and raw RGBA icons into a shared RGBA8 atlas with exact key matching.
pub const SvgCache = struct {
    gpa: std.mem.Allocator,
    atlas: atlas_mod.Atlas,
    entries: EntryMap = .empty,

    pub fn init(gpa: std.mem.Allocator, atlas_size: u32) !SvgCache {
        const size = @max(atlas_size, 128);
        return .{
            .gpa = gpa,
            .atlas = try atlas_mod.Atlas.init(gpa, size, size, 4),
        };
    }

    pub fn deinit(self: *SvgCache) void {
        self.freeOwnedKeys();
        self.entries.deinit(self.gpa);
        self.atlas.deinit();
        self.* = undefined;
    }

    pub fn clear(self: *SvgCache) void {
        self.freeOwnedKeys();
        self.entries.clearRetainingCapacity();
        self.atlas.reset();
    }

    /// Rasterizes an SVG document in memory once per (content, width, height).
    pub fn getOrRasterizeMemory(
        self: *SvgCache,
        svg_bytes: []const u8,
        width: u16,
        height: u16,
    ) !atlas_mod.AtlasRegion {
        if (svg_bytes.len == 0 or width == 0 or height == 0) return error.InvalidSvg;
        const lookup_key: SvgKey = .{
            .kind = .memory,
            .width = width,
            .height = height,
            .bytes = svg_bytes,
        };
        if (self.entries.get(lookup_key)) |cached| return cached;

        const rgba = try self.gpa.alloc(u8, @as(usize, width) * @as(usize, height) * 4);
        defer self.gpa.free(rgba);
        const ok = z3d_svg_rasterize_memory(
            svg_bytes.ptr,
            svg_bytes.len,
            @intCast(width),
            @intCast(height),
            rgba.ptr,
        );
        if (ok == 0) return error.SvgRasterizeFailed;

        const owned_bytes = try self.gpa.dupe(u8, svg_bytes);
        errdefer self.gpa.free(owned_bytes);
        const stored_key: SvgKey = .{
            .kind = .memory,
            .width = width,
            .height = height,
            .bytes = owned_bytes,
        };
        return self.insertPixels(stored_key, width, height, rgba);
    }

    /// Rasterizes an SVG file from disk once per (path, width, height).
    pub fn getOrRasterizeFile(
        self: *SvgCache,
        path: []const u8,
        width: u16,
        height: u16,
    ) !atlas_mod.AtlasRegion {
        if (path.len == 0 or width == 0 or height == 0) return error.InvalidSvg;
        const lookup_key: SvgKey = .{
            .kind = .file,
            .width = width,
            .height = height,
            .bytes = path,
        };
        if (self.entries.get(lookup_key)) |cached| return cached;

        const path_z = try self.gpa.dupeSentinel(u8, path, 0);
        defer self.gpa.free(path_z);

        const rgba = try self.gpa.alloc(u8, @as(usize, width) * @as(usize, height) * 4);
        defer self.gpa.free(rgba);
        const ok = z3d_svg_rasterize_file(
            path_z.ptr,
            @intCast(width),
            @intCast(height),
            rgba.ptr,
        );
        if (ok == 0) return error.SvgRasterizeFailed;

        const owned_path = try self.gpa.dupe(u8, path);
        errdefer self.gpa.free(owned_path);
        const stored_key: SvgKey = .{
            .kind = .file,
            .width = width,
            .height = height,
            .bytes = owned_path,
        };
        return self.insertPixels(stored_key, width, height, rgba);
    }

    /// Uploads raw RGBA8 pixels into the icon atlas under an explicit caller key.
    pub fn insertRgba(
        self: *SvgCache,
        key_id: u64,
        width: u16,
        height: u16,
        rgba: []const u8,
    ) !atlas_mod.AtlasRegion {
        if (width == 0 or height == 0) return error.InvalidSvg;
        if (rgba.len < @as(usize, width) * @as(usize, height) * 4) return error.InvalidSvg;
        const key: SvgKey = .{
            .kind = .raw,
            .width = width,
            .height = height,
            .raw_id = key_id,
        };
        if (self.entries.get(key)) |cached| return cached;
        return self.insertPixels(key, width, height, rgba);
    }

    fn insertPixels(
        self: *SvgCache,
        key: SvgKey,
        width: u16,
        height: u16,
        rgba: []const u8,
    ) !atlas_mod.AtlasRegion {
        const region = self.atlas.allocate(width, height) orelse return error.AtlasFull;
        self.atlas.blit(region, rgba, @as(usize, width) * 4);
        try self.entries.put(self.gpa, key, region);
        return region;
    }

    fn freeOwnedKeys(self: *SvgCache) void {
        var it = self.entries.keyIterator();
        while (it.next()) |key| {
            if (key.bytes.len > 0) {
                self.gpa.free(key.bytes);
            }
        }
    }
};

test "svg cache rasterizes inline svg circle and distinguishes sizes" {
    var cache = try SvgCache.init(std.testing.allocator, 256);
    defer cache.deinit();

    const svg_red =
        \\<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">
        \\  <circle cx="12" cy="12" r="10" fill="#ff3366"/>
        \\</svg>
    ;
    const svg_blue =
        \\<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">
        \\  <circle cx="12" cy="12" r="10" fill="#3366ff"/>
        \\</svg>
    ;

    const r1 = try cache.getOrRasterizeMemory(svg_red, 24, 24);
    const r2 = try cache.getOrRasterizeMemory(svg_red, 24, 24);
    const r3 = try cache.getOrRasterizeMemory(svg_blue, 24, 24);
    const r4 = try cache.getOrRasterizeMemory(svg_red, 32, 32);

    try std.testing.expectEqual(r1.x, r2.x);
    try std.testing.expectEqual(r1.y, r2.y);
    try std.testing.expect(r1.x != r3.x or r1.y != r3.y);
    try std.testing.expectEqual(@as(u32, 32), r4.w);

    const cx = r1.x + 12;
    const cy = r1.y + 12;
    const off = (@as(usize, cy) * cache.atlas.width + cx) * 4;
    try std.testing.expect(cache.atlas.pixels[off + 3] > 200);

    cache.clear();
    try std.testing.expectEqual(@as(u32, 0), cache.entries.count());
}

test "svg cache supports css style rules and clipPath via lunasvg" {
    var cache = try SvgCache.init(std.testing.allocator, 256);
    defer cache.deinit();

    const svg_css_clip =
        \\<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">
        \\  <defs>
        \\    <style>.fill-accent { fill: #22cc88; }</style>
        \\    <clipPath id="half"><rect x="0" y="0" width="16" height="32"/></clipPath>
        \\  </defs>
        \\  <rect class="fill-accent" x="0" y="0" width="32" height="32" clip-path="url(#half)"/>
        \\</svg>
    ;

    const region = try cache.getOrRasterizeMemory(svg_css_clip, 32, 32);
    const left_off = (@as(usize, region.y + 16) * cache.atlas.width + (region.x + 8)) * 4;
    const right_off = (@as(usize, region.y + 16) * cache.atlas.width + (region.x + 24)) * 4;

    try std.testing.expect(cache.atlas.pixels[left_off + 1] > 180);
    try std.testing.expect(cache.atlas.pixels[left_off + 3] > 200);
    try std.testing.expectEqual(@as(u8, 0), cache.atlas.pixels[right_off + 3]);
}
