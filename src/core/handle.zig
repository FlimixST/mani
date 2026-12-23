const std = @import("std");

/// Typed generational handle. Generation 0 is reserved for the invalid sentinel.
pub fn Handle(comptime Tag: type) type {
    return packed struct(u64) {
        pub const tag = Tag;
        pub const invalid: @This() = .{ .index = 0, .generation = 0 };

        index: u32,
        generation: u32,

        pub fn isValid(self: @This()) bool {
            return self.generation != 0;
        }

        pub fn eql(self: @This(), other: @This()) bool {
            return self.index == other.index and self.generation == other.generation;
        }
    };
}

/// Generational slot pool with O(1) lookup, insert, and remove.
/// Slot indices are reused with bumped generations to prevent stale handle aliasing.
pub fn Pool(comptime T: type, comptime Tag: type) type {
    return struct {
        const Self = @This();
        pub const Id = Handle(Tag);

        const Slot = struct {
            generation: u32 = 1,
            occupied: bool = false,
            value: T = undefined,
        };

        slots: std.ArrayList(Slot) = .empty,
        free_list: std.ArrayList(u32) = .empty,
        alive_count: u32 = 0,

        pub const empty: Self = .{};

        pub fn deinit(self: *Self, gpa: std.mem.Allocator) void {
            self.slots.deinit(gpa);
            self.free_list.deinit(gpa);
            self.* = undefined;
        }

        pub fn insert(self: *Self, gpa: std.mem.Allocator, value: T) !Id {
            if (self.free_list.pop()) |idx| {
                const slot = &self.slots.items[idx];
                std.debug.assert(!slot.occupied);
                std.debug.assert(slot.generation != 0);
                slot.occupied = true;
                slot.value = value;
                self.alive_count += 1;
                return .{ .index = idx, .generation = slot.generation };
            }

            if (self.slots.items.len >= std.math.maxInt(u32)) {
                return error.OutOfMemory;
            }
            const idx: u32 = @intCast(self.slots.items.len);
            try self.slots.append(gpa, .{
                .generation = 1,
                .occupied = true,
                .value = value,
            });
            self.alive_count += 1;
            return .{ .index = idx, .generation = 1 };
        }

        pub fn remove(self: *Self, gpa: std.mem.Allocator, id: Id) ?T {
            const slot = self.slotPtr(id) orelse return null;
            const value = slot.value;
            slot.occupied = false;
            slot.value = undefined;
            slot.generation = nextGeneration(slot.generation);
            self.alive_count -= 1;
            self.free_list.append(gpa, id.index) catch {
                // Slot remains unoccupied and unreachable; leaked index is safe.
            };
            return value;
        }

        pub fn get(self: *Self, id: Id) ?*T {
            const slot = self.slotPtr(id) orelse return null;
            return &slot.value;
        }

        pub fn getConst(self: *const Self, id: Id) ?*const T {
            const slot = self.slotConstPtr(id) orelse return null;
            return &slot.value;
        }

        pub fn contains(self: *const Self, id: Id) bool {
            return self.slotConstPtr(id) != null;
        }

        pub fn count(self: *const Self) u32 {
            return self.alive_count;
        }

        pub fn clearRetainingCapacity(self: *Self) void {
            self.free_list.clearRetainingCapacity();
            for (self.slots.items, 0..) |*slot, idx| {
                if (slot.occupied) {
                    slot.occupied = false;
                    slot.value = undefined;
                    slot.generation = nextGeneration(slot.generation);
                }
                self.free_list.appendAssumeCapacity(@intCast(idx));
            }
            self.alive_count = 0;
        }

        pub const Entry = struct {
            id: Id,
            value: *T,
        };

        pub const ConstEntry = struct {
            id: Id,
            value: *const T,
        };

        pub const Iterator = struct {
            slots: []Slot,
            cursor: usize = 0,

            pub fn next(self: *Iterator) ?Entry {
                while (self.cursor < self.slots.len) {
                    const idx = self.cursor;
                    self.cursor += 1;
                    if (self.slots[idx].occupied) {
                        return .{
                            .id = .{
                                .index = @intCast(idx),
                                .generation = self.slots[idx].generation,
                            },
                            .value = &self.slots[idx].value,
                        };
                    }
                }
                return null;
            }
        };

        pub const ConstIterator = struct {
            slots: []const Slot,
            cursor: usize = 0,

            pub fn next(self: *ConstIterator) ?ConstEntry {
                while (self.cursor < self.slots.len) {
                    const idx = self.cursor;
                    self.cursor += 1;
                    if (self.slots[idx].occupied) {
                        return .{
                            .id = .{
                                .index = @intCast(idx),
                                .generation = self.slots[idx].generation,
                            },
                            .value = &self.slots[idx].value,
                        };
                    }
                }
                return null;
            }
        };

        pub fn iterator(self: *Self) Iterator {
            return .{ .slots = self.slots.items };
        }

        pub fn constIterator(self: *const Self) ConstIterator {
            return .{ .slots = self.slots.items };
        }

        fn slotPtr(self: *Self, id: Id) ?*Slot {
            if (!id.isValid()) return null;
            if (id.index >= self.slots.items.len) return null;
            const slot = &self.slots.items[id.index];
            if (!slot.occupied or slot.generation != id.generation) return null;
            return slot;
        }

        fn slotConstPtr(self: *const Self, id: Id) ?*const Slot {
            if (!id.isValid()) return null;
            if (id.index >= self.slots.items.len) return null;
            const slot = &self.slots.items[id.index];
            if (!slot.occupied or slot.generation != id.generation) return null;
            return slot;
        }

        fn nextGeneration(current: u32) u32 {
            const bumped = current +% 1;
            return if (bumped == 0) 1 else bumped;
        }
    };
}

test "pool rejects stale handles after remove and slot reuse" {
    const Tag = struct {};
    var pool: Pool(u32, Tag) = .empty;
    defer pool.deinit(std.testing.allocator);

    const a = try pool.insert(std.testing.allocator, 10);
    const b = try pool.insert(std.testing.allocator, 20);
    try std.testing.expectEqual(@as(u32, 2), pool.count());
    try std.testing.expectEqual(@as(u32, 10), pool.get(a).?.*);

    const removed = pool.remove(std.testing.allocator, a);
    try std.testing.expectEqual(@as(?u32, 10), removed);
    try std.testing.expect(!pool.contains(a));
    try std.testing.expectEqual(@as(?*u32, null), pool.get(a));

    const c = try pool.insert(std.testing.allocator, 30);
    try std.testing.expectEqual(a.index, c.index);
    try std.testing.expect(a.generation != c.generation);
    try std.testing.expectEqual(@as(?*u32, null), pool.get(a));
    try std.testing.expectEqual(@as(u32, 30), pool.get(c).?.*);
    try std.testing.expectEqual(@as(u32, 20), pool.get(b).?.*);

    var sum: u32 = 0;
    var it = pool.constIterator();
    while (it.next()) |entry| {
        sum += entry.value.*;
    }
    try std.testing.expectEqual(@as(u32, 50), sum);
}
