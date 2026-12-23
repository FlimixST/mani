const std = @import("std");

/// Linear-space RGBA color.
pub const LinearColor = extern struct {
    r: f32 = 1.0,
    g: f32 = 1.0,
    b: f32 = 1.0,
    a: f32 = 1.0,

    pub const white: LinearColor = .{ .r = 1, .g = 1, .b = 1, .a = 1 };
    pub const black: LinearColor = .{ .r = 0, .g = 0, .b = 0, .a = 1 };
    pub const transparent: LinearColor = .{ .r = 0, .g = 0, .b = 0, .a = 0 };

    pub fn toArray(self: LinearColor) [4]f32 {
        return .{ self.r, self.g, self.b, self.a };
    }

    pub fn fromSrgb(r: f32, g: f32, b: f32, a: f32) LinearColor {
        return .{
            .r = srgbChannelToLinear(r),
            .g = srgbChannelToLinear(g),
            .b = srgbChannelToLinear(b),
            .a = a,
        };
    }

    pub fn fromSrgb8(r: u8, g: u8, b: u8, a: u8) LinearColor {
        const inv = 1.0 / 255.0;
        return fromSrgb(
            @as(f32, @floatFromInt(r)) * inv,
            @as(f32, @floatFromInt(g)) * inv,
            @as(f32, @floatFromInt(b)) * inv,
            @as(f32, @floatFromInt(a)) * inv,
        );
    }

    pub fn premultiplied(self: LinearColor) LinearColor {
        return .{
            .r = self.r * self.a,
            .g = self.g * self.a,
            .b = self.b * self.a,
            .a = self.a,
        };
    }
};

/// IEC 61966-2-1 sRGB to linear transfer function.
pub fn srgbChannelToLinear(c: f32) f32 {
    const clamped = std.math.clamp(c, 0.0, 1.0);
    if (clamped <= 0.04045) {
        return clamped / 12.92;
    }
    return std.math.pow(f32, (clamped + 0.055) / 1.055, 2.4);
}

/// IEC 61966-2-1 linear to sRGB transfer function.
pub fn linearChannelToSrgb(c: f32) f32 {
    const clamped = std.math.clamp(c, 0.0, 1.0);
    if (clamped <= 0.0031308) {
        return clamped * 12.92;
    }
    return 1.055 * std.math.pow(f32, clamped, 1.0 / 2.4) - 0.055;
}

pub fn srgb8ToLinear(v: u8) f32 {
    return srgb_to_linear_lut[v];
}

pub fn linearToSrgb8(v: f32) u8 {
    const encoded = linearChannelToSrgb(v);
    return @intFromFloat(@round(encoded * 255.0));
}

const srgb_to_linear_lut: [256]f32 = blk: {
    @setEvalBranchQuota(20_000);
    var table: [256]f32 = undefined;
    for (0..256) |i| {
        const f: f32 = @as(f32, @floatFromInt(i)) / 255.0;
        table[i] = if (f <= 0.04045)
            f / 12.92
        else
            std.math.pow(f32, (f + 0.055) / 1.055, 2.4);
    }
    break :blk table;
};

comptime {
    std.debug.assert(@sizeOf(LinearColor) == 16);
}

test "srgb linear round trip preserves endpoints and midtone" {
    try std.testing.expectEqual(@as(u8, 0), linearToSrgb8(srgb8ToLinear(0)));
    try std.testing.expectEqual(@as(u8, 255), linearToSrgb8(srgb8ToLinear(255)));
    try std.testing.expectEqual(@as(u8, 128), linearToSrgb8(srgb8ToLinear(128)));
    try std.testing.expectApproxEqAbs(@as(f32, 0.21586), srgb8ToLinear(128), 1e-3);
}
