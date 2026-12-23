const std = @import("std");
const image_mod = @import("image.zig");

const assert = std.debug.assert;

pub const workers_max: usize = 4;
pub const queue_max: usize = 256;
pub const completed_max: usize = 256;

pub const Options = struct {
    worker_count: u8 = 2,
    on_ready: ?*const fn (?*anyopaque) void = null,
    on_ready_ctx: ?*anyopaque = null,
};

pub const CompletedImage = struct {
    key_hash: u64,
    image: ?image_mod.DecodedImage,
};

const DecodeJob = struct {
    key_hash: u64,
    path: []u8,
    max_dim_px: u32,
};

/// Background worker pool that decodes and downscales images off the main thread.
/// Initialize in-place via init() because worker threads hold a pointer to self.
pub const AsyncImageLoader = struct {
    gpa: std.mem.Allocator = undefined,
    io: std.Io = undefined,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    stopping: bool = false,
    started: bool = false,
    worker_count: usize = 0,
    workers: [workers_max]?std.Thread = @splat(null),
    on_ready: ?*const fn (?*anyopaque) void = null,
    on_ready_ctx: ?*anyopaque = null,
    pending: std.ArrayList(DecodeJob) = .empty,
    completed: std.ArrayList(CompletedImage) = .empty,
    in_flight: std.AutoHashMapUnmanaged(u64, void) = .empty,

    pub fn init(
        self: *AsyncImageLoader,
        gpa: std.mem.Allocator,
        io: std.Io,
        options: Options,
    ) !void {
        const count = std.math.clamp(@as(usize, options.worker_count), 1, workers_max);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .started = true,
            .on_ready = options.on_ready,
            .on_ready_ctx = options.on_ready_ctx,
        };
        errdefer self.deinit();

        for (0..count) |i| {
            self.workers[i] = try std.Thread.spawn(.{}, workerMain, .{self});
            self.worker_count = i + 1;
        }
    }

    pub fn deinit(self: *AsyncImageLoader) void {
        if (!self.started) return;

        self.mutex.lockUncancelable(self.io);
        self.stopping = true;
        self.cond.broadcast(self.io);
        self.mutex.unlock(self.io);

        for (0..self.worker_count) |i| {
            if (self.workers[i]) |thread| {
                thread.join();
                self.workers[i] = null;
            }
        }
        self.worker_count = 0;

        for (self.pending.items) |job| {
            self.gpa.free(job.path);
        }
        self.pending.deinit(self.gpa);

        for (self.completed.items) |*done| {
            if (done.image) |*img| img.deinit(self.gpa);
        }
        self.completed.deinit(self.gpa);
        self.in_flight.deinit(self.gpa);
        self.started = false;
    }

    /// Queues a file decode job if not already in flight. Returns true when enqueued.
    pub fn request(
        self: *AsyncImageLoader,
        key_hash: u64,
        path: []const u8,
        max_dim_px: u32,
    ) !bool {
        assert(self.started);
        if (path.len == 0) return false;

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        if (self.stopping) return false;
        if (self.in_flight.contains(key_hash)) return false;
        if (self.pending.items.len >= queue_max) return false;

        const owned_path = try self.gpa.dupe(u8, path);
        errdefer self.gpa.free(owned_path);

        try self.in_flight.put(self.gpa, key_hash, {});
        errdefer _ = self.in_flight.remove(key_hash);

        try self.pending.append(self.gpa, .{
            .key_hash = key_hash,
            .path = owned_path,
            .max_dim_px = max_dim_px,
        });
        self.cond.signal(self.io);
        return true;
    }

    /// Drains finished decode results without blocking. Caller owns each non-null DecodedImage.
    pub fn pollCompleted(self: *AsyncImageLoader, out: []CompletedImage) usize {
        if (!self.started or out.len == 0) return 0;

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const count = @min(out.len, self.completed.items.len);
        if (count == 0) return 0;

        for (0..count) |i| {
            const item = self.completed.items[i];
            out[i] = item;
            _ = self.in_flight.remove(item.key_hash);
        }

        const remaining = self.completed.items.len - count;
        if (remaining > 0) {
            std.mem.copyForwards(
                CompletedImage,
                self.completed.items[0..remaining],
                self.completed.items[count..],
            );
        }
        self.completed.items.len = remaining;
        return count;
    }

    pub fn pendingCount(self: *AsyncImageLoader) usize {
        if (!self.started) return 0;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.in_flight.count();
    }

    fn workerMain(self: *AsyncImageLoader) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (self.pending.items.len == 0 and !self.stopping) {
                self.cond.waitUncancelable(self.io, &self.mutex);
            }
            if (self.stopping and self.pending.items.len == 0) {
                self.mutex.unlock(self.io);
                return;
            }
            const job = self.pending.orderedRemove(0);
            self.mutex.unlock(self.io);

            var decoded: ?image_mod.DecodedImage = image_mod.decodeFile(
                self.gpa,
                self.io,
                job.path,
                job.max_dim_px,
            ) catch null;
            self.gpa.free(job.path);

            self.mutex.lockUncancelable(self.io);
            const notify_fn = self.on_ready;
            const notify_ctx = self.on_ready_ctx;
            if (self.stopping or self.completed.items.len >= completed_max) {
                if (decoded) |*img| img.deinit(self.gpa);
                _ = self.in_flight.remove(job.key_hash);
                self.mutex.unlock(self.io);
                continue;
            }
            self.completed.append(self.gpa, .{
                .key_hash = job.key_hash,
                .image = decoded,
            }) catch {
                if (decoded) |*img| img.deinit(self.gpa);
                _ = self.in_flight.remove(job.key_hash);
                self.mutex.unlock(self.io);
                continue;
            };
            self.mutex.unlock(self.io);

            if (notify_fn) |cb| cb(notify_ctx);
        }
    }
};

test "async image loader decodes webp file on worker thread and fires wake callback" {
    const webp_1x1 = [_]u8{
        0x52, 0x49, 0x46, 0x46, 0x1a, 0x00, 0x00, 0x00,
        0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x4c,
        0x0d, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00,
        0x10, 0x07, 0x10, 0x11, 0x11, 0x88, 0x88, 0xfe,
        0x07, 0x00,
    };
    const path = "/tmp/z3d_async_loader_test.webp";
    {
        const file = try std.Io.Dir.cwd().createFile(std.testing.io, path, .{});
        defer file.close(std.testing.io);
        try file.writeStreamingAll(std.testing.io, &webp_1x1);
    }
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, path) catch {};

    const WakeState = struct {
        woken: std.atomic.Value(bool) = .init(false),
        fn onReady(ctx: ?*anyopaque) void {
            const st: *@This() = @ptrCast(@alignCast(ctx.?));
            st.woken.store(true, .release);
        }
    };
    var wake: WakeState = .{};

    var loader: AsyncImageLoader = .{};
    try loader.init(std.testing.allocator, std.testing.io, .{
        .worker_count = 1,
        .on_ready = WakeState.onReady,
        .on_ready_ctx = &wake,
    });
    defer loader.deinit();

    const enqueued = try loader.request(42, path, 0);
    try std.testing.expect(enqueued);
    const dup = try loader.request(42, path, 0);
    try std.testing.expect(!dup);

    var done_buf: [4]CompletedImage = undefined;
    var count: usize = 0;
    var spins: usize = 0;
    while (count == 0 and spins < 200) : (spins += 1) {
        count = loader.pollCompleted(&done_buf);
        if (count == 0) {
            std.Io.sleep(std.testing.io, .fromMilliseconds(5), .awake) catch {};
        }
    }
    try std.testing.expectEqual(@as(usize, 1), count);
    try std.testing.expect(wake.woken.load(.acquire));
    try std.testing.expectEqual(@as(u64, 42), done_buf[0].key_hash);
    var img = done_buf[0].image orelse return error.DecodeFailed;
    defer img.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 1), img.width);
    try std.testing.expectEqual(@as(u32, 1), img.height);
}
