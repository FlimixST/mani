const std = @import("std");
const zgpu = @import("zgpu");
const wgpu = zgpu.wgpu;

/// Dynamically growing GPU buffer for per-frame vertex, instance, or storage uploads.
pub fn DynamicBuffer(comptime T: type) type {
    return struct {
        const Self = @This();

        handle: zgpu.BufferHandle = .{},
        capacity: u32 = 0,
        usage: wgpu.BufferUsage,
        label: ?[*:0]const u8 = null,

        pub fn init(usage: wgpu.BufferUsage, label: ?[*:0]const u8) Self {
            return .{
                .usage = .{
                    .vertex = usage.vertex,
                    .index = usage.index,
                    .uniform = usage.uniform,
                    .storage = usage.storage,
                    .indirect = usage.indirect,
                    .copy_src = usage.copy_src,
                    .copy_dst = true,
                },
                .label = label,
            };
        }

        pub fn deinit(self: *Self, gctx: *zgpu.GraphicsContext) void {
            gctx.releaseResource(self.handle);
            self.handle = .{};
            self.capacity = 0;
        }

        /// Ensures capacity for at least min_count elements. Returns true if reallocated.
        pub fn ensureCapacity(
            self: *Self,
            gctx: *zgpu.GraphicsContext,
            min_count: u32,
        ) bool {
            const target_min = @max(min_count, 1);
            if (self.capacity >= target_min and self.handle.id != 0) {
                return false;
            }

            var new_cap: u32 = if (self.capacity == 0) 64 else self.capacity;
            while (new_cap < target_min) {
                new_cap = new_cap *| 2;
                if (new_cap == std.math.maxInt(u32)) break;
            }

            gctx.releaseResource(self.handle);
            self.handle = gctx.createBuffer(.{
                .label = wgpu.StringView.fromSentinel(self.label),
                .usage = self.usage,
                .size = @as(u64, new_cap) * @sizeOf(T),
            });
            self.capacity = new_cap;
            return true;
        }

        /// Uploads items starting at element 0, growing the GPU buffer if needed.
        /// Returns true if the underlying buffer was reallocated.
        pub fn upload(
            self: *Self,
            gctx: *zgpu.GraphicsContext,
            items: []const T,
        ) bool {
            if (items.len == 0) return false;
            const count: u32 = @intCast(items.len);
            const reallocated = self.ensureCapacity(gctx, count);
            const raw = gctx.lookupResource(self.handle) orelse return reallocated;
            gctx.queue.writeBuffer(raw, 0, T, items);
            return reallocated;
        }
    };
}
