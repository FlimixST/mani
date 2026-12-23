const std = @import("std");

pub const NativeSurface = union(enum) {
    wayland: Wayland,
    x11: X11,
    win32: Win32,
    metal: Metal,

    pub const Wayland = struct {
        display: *anyopaque,
        surface: *anyopaque,
    };

    pub const X11 = struct {
        display: *anyopaque,
        window: u32,
    };

    pub const Win32 = struct {
        hinstance: *anyopaque,
        hwnd: *anyopaque,
    };

    pub const Metal = struct {
        layer: *anyopaque,
    };
};

pub const AlphaMode = enum(u8) {
    @"opaque",
    premultiplied,
};

pub const PresentMode = enum(u8) {
    fifo,
    mailbox,
    immediate,
};

pub const SurfaceConfig = struct {
    width_px: u32,
    height_px: u32,
    alpha_mode: AlphaMode = .@"opaque",
    present_mode: PresentMode = .mailbox,
    msaa_samples: u8 = 4,

    pub fn validate(self: SurfaceConfig) void {
        std.debug.assert(self.width_px > 0);
        std.debug.assert(self.height_px > 0);
        std.debug.assert(self.msaa_samples == 1 or self.msaa_samples == 4);
    }
};

test "surface config validates dimensions and msaa" {
    const cfg: SurfaceConfig = .{
        .width_px = 1280,
        .height_px = 720,
        .alpha_mode = .@"opaque",
        .present_mode = .fifo,
        .msaa_samples = 4,
    };
    cfg.validate();
    try std.testing.expectEqual(@as(u32, 1280), cfg.width_px);
}
