const std = @import("std");
const zgpu = @import("zgpu");
const wgpu = zgpu.wgpu;
const gpu_device = @import("device.zig");

const assert = std.debug.assert;

pub const Options = struct {
    budget_bytes_max: usize = 64 * 1024 * 1024,
    entries_max: usize = 256,
};

pub const CachedTexture = struct {
    view: wgpu.TextureView,
    width: u32,
    height: u32,
};

const Entry = struct {
    texture: wgpu.Texture,
    view: wgpu.TextureView,
    width: u32,
    height: u32,
    bytes: usize,
    last_used_tick: u64,
};

/// LRU cache of standalone RGBA8 GPU textures bounded by byte budget and entry count.
/// Call deinit() or clear() before destroying the owning WebGPU device.
pub const TextureCache = struct {
    gpa: std.mem.Allocator = undefined,
    budget_bytes_max: usize = 64 * 1024 * 1024,
    entries_max: usize = 256,
    used_bytes: usize = 0,
    tick: u64 = 0,
    entries: std.AutoHashMapUnmanaged(u64, Entry) = .empty,

    pub fn init(self: *TextureCache, gpa: std.mem.Allocator, options: Options) void {
        assert(options.budget_bytes_max > 0);
        assert(options.entries_max > 0);
        self.* = .{
            .gpa = gpa,
            .budget_bytes_max = options.budget_bytes_max,
            .entries_max = options.entries_max,
        };
    }

    pub fn deinit(self: *TextureCache) void {
        self.clear();
        self.entries.deinit(self.gpa);
        self.* = .{};
    }

    pub fn clear(self: *TextureCache) void {
        var it = self.entries.valueIterator();
        while (it.next()) |entry| {
            entry.view.release();
            entry.texture.release();
        }
        self.entries.clearRetainingCapacity();
        self.used_bytes = 0;
    }

    pub fn get(self: *TextureCache, key_hash: u64) ?CachedTexture {
        const entry = self.entries.getPtr(key_hash) orelse return null;
        self.tick += 1;
        entry.last_used_tick = self.tick;
        return .{
            .view = entry.view,
            .width = entry.width,
            .height = entry.height,
        };
    }

    pub fn contains(self: *const TextureCache, key_hash: u64) bool {
        return self.entries.contains(key_hash);
    }

    pub fn putRgba(
        self: *TextureCache,
        device: *gpu_device.Device,
        key_hash: u64,
        width: u32,
        height: u32,
        rgba: []const u8,
    ) !CachedTexture {
        assert(width > 0);
        assert(height > 0);
        const entry_bytes = @as(usize, width) * @as(usize, height) * 4;
        assert(rgba.len >= entry_bytes);

        if (self.entries.fetchRemove(key_hash)) |old| {
            old.value.view.release();
            old.value.texture.release();
            self.used_bytes -|= old.value.bytes;
        }

        self.evictFor(entry_bytes);

        const gctx = device.gctx;
        const texture = gctx.device.createTexture(.{
            .usage = .{ .texture_binding = true, .copy_dst = true },
            .dimension = .tdim_2d,
            .size = .{
                .width = width,
                .height = height,
                .depth_or_array_layers = 1,
            },
            .format = .rgba8_unorm,
            .mip_level_count = 1,
            .sample_count = 1,
        });
        errdefer texture.release();

        const view = texture.createView(.{
            .format = .rgba8_unorm,
            .dimension = .tvdim_2d,
            .mip_level_count = 1,
            .array_layer_count = 1,
        });
        errdefer view.release();

        gctx.queue.writeTexture(
            .{
                .texture = texture,
                .mip_level = 0,
                .origin = .{ .x = 0, .y = 0, .z = 0 },
                .aspect = .all,
            },
            .{
                .offset = 0,
                .bytes_per_row = width * 4,
                .rows_per_image = height,
            },
            .{
                .width = width,
                .height = height,
                .depth_or_array_layers = 1,
            },
            u8,
            rgba[0..entry_bytes],
        );

        self.tick += 1;
        try self.entries.put(self.gpa, key_hash, .{
            .texture = texture,
            .view = view,
            .width = width,
            .height = height,
            .bytes = entry_bytes,
            .last_used_tick = self.tick,
        });
        self.used_bytes += entry_bytes;

        return .{
            .view = view,
            .width = width,
            .height = height,
        };
    }

    fn evictFor(self: *TextureCache, incoming_bytes: usize) void {
        var evictions: usize = 0;
        while (evictions <= self.entries_max and self.entries.count() > 0) : (evictions += 1) {
            const over_count = self.entries.count() >= self.entries_max;
            const over_budget = self.used_bytes + incoming_bytes > self.budget_bytes_max;
            if (!over_count and !over_budget) break;
            if (!self.evictOldest()) break;
        }
    }

    fn evictOldest(self: *TextureCache) bool {
        var oldest_key: ?u64 = null;
        var oldest_tick: u64 = std.math.maxInt(u64);
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.last_used_tick < oldest_tick) {
                oldest_tick = kv.value_ptr.last_used_tick;
                oldest_key = kv.key_ptr.*;
            }
        }
        const key = oldest_key orelse return false;
        if (self.entries.fetchRemove(key)) |removed| {
            removed.value.view.release();
            removed.value.texture.release();
            self.used_bytes -|= removed.value.bytes;
            return true;
        }
        return false;
    }
};

test "texture cache initializes and clears empty state cleanly" {
    var cache: TextureCache = .{};
    cache.init(std.testing.allocator, .{
        .budget_bytes_max = 1024 * 1024,
        .entries_max = 16,
    });
    defer cache.deinit();

    try std.testing.expect(cache.get(123) == null);
    try std.testing.expectEqual(@as(usize, 0), cache.used_bytes);
}
