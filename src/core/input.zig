const std = @import("std");
const surface = @import("surface.zig");

pub const Key = enum(u8) {
    unknown = 0,
    a,
    b,
    c,
    d,
    e,
    f,
    g,
    h,
    i,
    j,
    k,
    l,
    m,
    n,
    o,
    p,
    q,
    r,
    s,
    t,
    u,
    v,
    w,
    x,
    y,
    z,
    num_0,
    num_1,
    num_2,
    num_3,
    num_4,
    num_5,
    num_6,
    num_7,
    num_8,
    num_9,
    escape,
    enter,
    tab,
    backspace,
    space,
    left,
    right,
    up,
    down,
    left_shift,
    right_shift,
    left_ctrl,
    right_ctrl,
    left_alt,
    right_alt,
    f1,
    f2,
    f3,
    f4,
    f5,
    f6,
    f7,
    f8,
    f9,
    f10,
    f11,
    f12,

    pub const count = @typeInfo(Key).@"enum".field_names.len;
};

pub const MouseButton = enum(u8) {
    left = 0,
    right = 1,
    middle = 2,
    x1 = 3,
    x2 = 4,

    pub const count = @typeInfo(MouseButton).@"enum".field_names.len;
};

pub const Modifiers = packed struct(u8) {
    shift: bool = false,
    ctrl: bool = false,
    alt: bool = false,
    super: bool = false,
    _pad: u4 = 0,
};

pub const Event = union(enum) {
    key: struct {
        key: Key,
        pressed: bool,
        repeat: bool = false,
        mods: Modifiers = .{},
    },
    mouse_move: struct {
        x: f32,
        y: f32,
    },
    mouse_button: struct {
        button: MouseButton,
        pressed: bool,
        mods: Modifiers = .{},
    },
    mouse_scroll: struct {
        dx: f32,
        dy: f32,
    },
    text_codepoint: u21,
    window_resize: struct {
        width_px: u32,
        height_px: u32,
    },
    window_focus: bool,
    window_close: void,
};

pub const max_text_codepoints_per_frame: usize = 64;

/// Windowing-agnostic input state fed by any host event loop via pushEvent.
pub const InputState = struct {
    keys_down: [Key.count]bool = @splat(false),
    keys_pressed: [Key.count]bool = @splat(false),
    keys_released: [Key.count]bool = @splat(false),
    mouse_down: [MouseButton.count]bool = @splat(false),
    mouse_pressed: [MouseButton.count]bool = @splat(false),
    mouse_released: [MouseButton.count]bool = @splat(false),
    mouse_pos: [2]f32 = .{ 0.0, 0.0 },
    mouse_delta: [2]f32 = .{ 0.0, 0.0 },
    has_mouse_pos: bool = false,
    scroll_delta: [2]f32 = .{ 0.0, 0.0 },
    mods: Modifiers = .{},
    focused: bool = true,
    close_requested: bool = false,
    resized_px: ?[2]u32 = null,
    text_buf: [max_text_codepoints_per_frame]u21 = @splat(0),
    text_len: usize = 0,

    pub fn beginFrame(self: *InputState) void {
        self.keys_pressed = @splat(false);
        self.keys_released = @splat(false);
        self.mouse_pressed = @splat(false);
        self.mouse_released = @splat(false);
        self.mouse_delta = .{ 0.0, 0.0 };
        self.scroll_delta = .{ 0.0, 0.0 };
        self.resized_px = null;
        self.text_len = 0;
    }

    pub fn pushEvent(self: *InputState, event: Event) void {
        switch (event) {
            .key => |ev| {
                const idx = @backingInt(ev.key);
                self.mods = ev.mods;
                if (ev.pressed) {
                    if (!self.keys_down[idx]) {
                        self.keys_pressed[idx] = true;
                    }
                    self.keys_down[idx] = true;
                } else {
                    if (self.keys_down[idx]) {
                        self.keys_released[idx] = true;
                    }
                    self.keys_down[idx] = false;
                }
            },
            .mouse_move => |ev| {
                if (self.has_mouse_pos) {
                    self.mouse_delta[0] += ev.x - self.mouse_pos[0];
                    self.mouse_delta[1] += ev.y - self.mouse_pos[1];
                }
                self.mouse_pos = .{ ev.x, ev.y };
                self.has_mouse_pos = true;
            },
            .mouse_button => |ev| {
                const idx = @backingInt(ev.button);
                self.mods = ev.mods;
                if (ev.pressed) {
                    if (!self.mouse_down[idx]) {
                        self.mouse_pressed[idx] = true;
                    }
                    self.mouse_down[idx] = true;
                } else {
                    if (self.mouse_down[idx]) {
                        self.mouse_released[idx] = true;
                    }
                    self.mouse_down[idx] = false;
                }
            },
            .mouse_scroll => |ev| {
                self.scroll_delta[0] += ev.dx;
                self.scroll_delta[1] += ev.dy;
            },
            .text_codepoint => |cp| {
                if (self.text_len < max_text_codepoints_per_frame) {
                    self.text_buf[self.text_len] = cp;
                    self.text_len += 1;
                }
            },
            .window_resize => |ev| {
                self.resized_px = .{ ev.width_px, ev.height_px };
            },
            .window_focus => |focused| {
                self.focused = focused;
                if (!focused) {
                    self.keys_down = @splat(false);
                    self.mouse_down = @splat(false);
                }
            },
            .window_close => {
                self.close_requested = true;
            },
        }
    }

    pub fn isKeyDown(self: *const InputState, key: Key) bool {
        return self.keys_down[@backingInt(key)];
    }

    pub fn isKeyPressed(self: *const InputState, key: Key) bool {
        return self.keys_pressed[@backingInt(key)];
    }

    pub fn isKeyReleased(self: *const InputState, key: Key) bool {
        return self.keys_released[@backingInt(key)];
    }

    pub fn isMouseDown(self: *const InputState, button: MouseButton) bool {
        return self.mouse_down[@backingInt(button)];
    }

    pub fn isMousePressed(self: *const InputState, button: MouseButton) bool {
        return self.mouse_pressed[@backingInt(button)];
    }

    pub fn isMouseReleased(self: *const InputState, button: MouseButton) bool {
        return self.mouse_released[@backingInt(button)];
    }

    pub fn textInput(self: *const InputState) []const u21 {
        return self.text_buf[0..self.text_len];
    }
};

/// Optional host window interface for adapters (GLFW, SDL3, Wayland shell).
pub const WindowHost = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        nativeSurface: *const fn (ptr: *anyopaque) surface.NativeSurface,
        framebufferSize: *const fn (ptr: *anyopaque) [2]u32,
        pollEvents: *const fn (ptr: *anyopaque, input: *InputState) void,
        shouldClose: *const fn (ptr: *anyopaque) bool,
    };

    pub fn nativeSurface(self: WindowHost) surface.NativeSurface {
        return self.vtable.nativeSurface(self.ptr);
    }

    pub fn framebufferSize(self: WindowHost) [2]u32 {
        return self.vtable.framebufferSize(self.ptr);
    }

    pub fn pollEvents(self: WindowHost, input: *InputState) void {
        self.vtable.pollEvents(self.ptr, input);
    }

    pub fn shouldClose(self: WindowHost) bool {
        return self.vtable.shouldClose(self.ptr);
    }
};

test "input state tracks edges, mouse delta, and focus loss" {
    var input: InputState = .{};
    input.beginFrame();
    input.pushEvent(.{ .key = .{ .key = .w, .pressed = true } });
    input.pushEvent(.{ .mouse_move = .{ .x = 10.0, .y = 20.0 } });
    input.pushEvent(.{ .mouse_move = .{ .x = 15.0, .y = 25.0 } });

    try std.testing.expect(input.isKeyDown(.w));
    try std.testing.expect(input.isKeyPressed(.w));
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), input.mouse_delta[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), input.mouse_delta[1], 1e-5);

    input.beginFrame();
    try std.testing.expect(input.isKeyDown(.w));
    try std.testing.expect(!input.isKeyPressed(.w));
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), input.mouse_delta[0], 1e-5);

    input.pushEvent(.{ .window_focus = false });
    try std.testing.expect(!input.isKeyDown(.w));
}
