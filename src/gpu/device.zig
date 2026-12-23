const std = @import("std");
const zgpu = @import("zgpu");
const wgpu = zgpu.wgpu;
const surface_mod = @import("../core/surface.zig");

pub const NativeSurface = surface_mod.NativeSurface;
pub const SurfaceConfig = surface_mod.SurfaceConfig;
pub const AlphaMode = surface_mod.AlphaMode;
pub const PresentMode = surface_mod.PresentMode;

const SurfaceBridge = struct {
    native: NativeSurface,
    width_px: u32,
    height_px: u32,
};

fn bridgeTime() f64 {
    return 0.0;
}

fn bridgeFramebufferSize(ptr: *const anyopaque) [2]u32 {
    const bridge: *const SurfaceBridge = @ptrCast(@alignCast(ptr));
    return .{ bridge.width_px, bridge.height_px };
}

fn bridgeWaylandDisplay(ptr: *const anyopaque) callconv(.c) *anyopaque {
    const bridge: *const SurfaceBridge = @ptrCast(@alignCast(ptr));
    return bridge.native.wayland.display;
}

fn bridgeWaylandSurface(ptr: *const anyopaque) callconv(.c) *anyopaque {
    const bridge: *const SurfaceBridge = @ptrCast(@alignCast(ptr));
    return bridge.native.wayland.surface;
}

fn bridgeX11Display(ptr: *const anyopaque) callconv(.c) *anyopaque {
    const bridge: *const SurfaceBridge = @ptrCast(@alignCast(ptr));
    return bridge.native.x11.display;
}

fn bridgeX11Window(ptr: *const anyopaque) callconv(.c) u32 {
    const bridge: *const SurfaceBridge = @ptrCast(@alignCast(ptr));
    return bridge.native.x11.window;
}

fn bridgeWin32Window(ptr: *const anyopaque) callconv(.c) *anyopaque {
    const bridge: *const SurfaceBridge = @ptrCast(@alignCast(ptr));
    return bridge.native.win32.hwnd;
}

fn bridgeCocoaWindow(ptr: *const anyopaque) callconv(.c) ?*anyopaque {
    const bridge: *const SurfaceBridge = @ptrCast(@alignCast(ptr));
    return bridge.native.metal.layer;
}

fn makeWindowProvider(bridge: *SurfaceBridge, native_surface: NativeSurface) zgpu.WindowProvider {
    var provider: zgpu.WindowProvider = .{
        .window = bridge,
        .fn_getTime = bridgeTime,
        .fn_getFramebufferSize = bridgeFramebufferSize,
    };
    switch (native_surface) {
        .wayland => {
            provider.fn_getWaylandDisplay = bridgeWaylandDisplay;
            provider.fn_getWaylandSurface = bridgeWaylandSurface;
        },
        .x11 => {
            provider.fn_getX11Display = bridgeX11Display;
            provider.fn_getX11Window = bridgeX11Window;
        },
        .win32 => {
            provider.fn_getWin32Window = bridgeWin32Window;
        },
        .metal => {
            provider.fn_getCocoaWindow = bridgeCocoaWindow;
        },
    }
    return provider;
}

fn toWgpuPresentMode(mode: PresentMode) wgpu.PresentMode {
    return switch (mode) {
        .fifo => .fifo,
        .mailbox => .mailbox,
        .immediate => .immediate,
    };
}

/// Shared WebGPU device created headless. All windows and offscreen targets
/// attach to a Device rather than owning separate GPU devices.
pub const Device = struct {
    gpa: std.mem.Allocator,
    gctx: *zgpu.GraphicsContext,
    active_children: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    lost: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    pub fn init(gpa: std.mem.Allocator) !*Device {
        const dev = try gpa.create(Device);
        errdefer gpa.destroy(dev);
        dev.* = .{
            .gpa = gpa,
            .gctx = undefined,
        };

        const gctx = try zgpu.GraphicsContext.createHeadless(gpa, .{
            .device_lost_callback = onDeviceLost,
            .device_lost_userdata = dev,
        });
        dev.gctx = gctx;
        return dev;
    }

    pub fn isLost(self: *const Device) bool {
        return self.lost.load(.acquire);
    }

    fn onDeviceLost(
        _: ?*const wgpu.Device,
        reason: wgpu.DeviceLostReason,
        message: wgpu.StringView,
        userdata1: ?*anyopaque,
        _: ?*anyopaque,
    ) callconv(.c) void {
        if (userdata1) |ptr| {
            const dev: *Device = @ptrCast(@alignCast(ptr));
            dev.lost.store(true, .release);
        }
        if (reason == .destroyed) return;
        const msg = message.toSlice();
        std.log.err("[z3d] GPU device lost ({s}): {s}", .{
            @tagName(reason),
            if (msg.len > 0) msg else "no message",
        });
    }

    pub fn deinit(self: *Device) void {
        std.debug.assert(self.active_children.load(.acquire) == 0);
        const gpa = self.gpa;
        self.gctx.device.tick();
        self.gctx.destroy(gpa);
        self.* = undefined;
        gpa.destroy(self);
    }

    pub fn tick(self: *Device) void {
        self.gctx.device.tick();
    }

    /// Waits for all submitted GPU queue work to finish before releasing swapchains or attachments.
    pub fn waitIdle(self: *Device) void {
        var done: bool = false;
        _ = self.gctx.queue.onSubmittedWorkDone(.{
            .mode = .allow_spontaneous,
            .callback = onWaitIdleDone,
            .userdata1 = @ptrCast(&done),
        });
        var spins: u32 = 0;
        while (!done and spins < 10_000) : (spins += 1) {
            self.gctx.device.tick();
        }
    }

    fn onWaitIdleDone(
        _: wgpu.QueueWorkDoneStatus,
        _: wgpu.StringView,
        userdata1: ?*anyopaque,
        _: ?*anyopaque,
    ) callconv(.c) void {
        const done: *bool = @ptrCast(@alignCast(userdata1));
        done.* = true;
    }

    pub fn swapchainFormat() wgpu.TextureFormat {
        return zgpu.GraphicsContext.swapchain_format;
    }

    fn retainChild(self: *Device) void {
        _ = self.active_children.fetchAdd(1, .acq_rel);
    }

    fn releaseChild(self: *Device) void {
        const prev = self.active_children.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
    }
};

/// Per-window presentation surface backed by a shared Device.
pub const SurfaceTarget = struct {
    device: *Device,
    surface: wgpu.Surface,
    current_tex: ?wgpu.Texture = null,
    width_px: u32,
    height_px: u32,
    present_mode: wgpu.PresentMode,
    alpha_mode: AlphaMode,

    pub fn init(
        device: *Device,
        native_surface: NativeSurface,
        config: SurfaceConfig,
    ) SurfaceTarget {
        config.validate();
        var bridge: SurfaceBridge = .{
            .native = native_surface,
            .width_px = config.width_px,
            .height_px = config.height_px,
        };
        const provider = makeWindowProvider(&bridge, native_surface);
        const surface = zgpu.createSurfaceForWindow(device.gctx.instance, provider);
        const present_mode = toWgpuPresentMode(config.present_mode);
        device.retainChild();
        var target: SurfaceTarget = .{
            .device = device,
            .surface = surface,
            .width_px = config.width_px,
            .height_px = config.height_px,
            .present_mode = present_mode,
            .alpha_mode = config.alpha_mode,
        };
        target.configureSurface();
        return target;
    }

    pub fn deinit(self: *SurfaceTarget) void {
        self.releaseCurrentTexture();
        self.device.waitIdle();
        self.surface.unconfigure();
        self.surface.release();
        self.device.releaseChild();
        self.* = undefined;
    }

    pub fn resize(self: *SurfaceTarget, width_px: u32, height_px: u32) void {
        if (width_px == 0 or height_px == 0) return;
        if (self.width_px == width_px and self.height_px == height_px) return;
        self.width_px = width_px;
        self.height_px = height_px;
        self.reconfigure();
    }

    pub fn setPresentMode(self: *SurfaceTarget, mode: PresentMode) void {
        const wgpu_mode = toWgpuPresentMode(mode);
        if (self.present_mode == wgpu_mode) return;
        self.present_mode = wgpu_mode;
        self.reconfigure();
    }

    fn reconfigure(self: *SurfaceTarget) void {
        self.releaseCurrentTexture();
        self.device.waitIdle();
        self.configureSurface();
    }

    fn releaseCurrentTexture(self: *SurfaceTarget) void {
        if (self.current_tex) |tex| {
            tex.release();
            self.current_tex = null;
        }
    }

    pub fn currentTextureView(self: *SurfaceTarget) wgpu.TextureView {
        self.releaseCurrentTexture();
        var st: wgpu.SurfaceTexture = .{};
        self.surface.getCurrentTexture(&st);
        if (st.status == .outdated or st.status == .lost or st.texture == null) {
            if (st.texture) |tex| tex.release();
            self.configureSurface();
            st = .{};
            self.surface.getCurrentTexture(&st);
        }
        const tex = st.texture.?;
        self.current_tex = tex;
        return tex.createView(.{});
    }

    pub fn present(self: *SurfaceTarget) void {
        _ = self.surface.present();
        self.releaseCurrentTexture();
    }

    fn configureSurface(self: *SurfaceTarget) void {
        self.surface.configure(.{
            .device = self.device.gctx.device,
            .format = zgpu.GraphicsContext.swapchain_format,
            .usage = .{ .render_attachment = true },
            .width = self.width_px,
            .height = self.height_px,
            .alpha_mode = switch (self.alpha_mode) {
                .@"opaque" => .opaq,
                .premultiplied => .premultiplied,
            },
            .present_mode = self.present_mode,
        });
    }
};

/// Offscreen HDR scene color, optional MSAA color, and depth attachments.
pub const RenderTarget = struct {
    pub const hdr_format: wgpu.TextureFormat = .rgba16_float;
    pub const depth_format: wgpu.TextureFormat = .depth32_float;

    device: *Device,
    width_px: u32,
    height_px: u32,
    msaa_samples: u8,
    generation: u64 = 0,
    color_tex: zgpu.TextureHandle = .{},
    color_view: zgpu.TextureViewHandle = .{},
    msaa_tex: zgpu.TextureHandle = .{},
    msaa_view: zgpu.TextureViewHandle = .{},
    depth_tex: zgpu.TextureHandle = .{},
    depth_view: zgpu.TextureViewHandle = .{},

    pub fn init(device: *Device, width_px: u32, height_px: u32, msaa_samples: u8) RenderTarget {
        std.debug.assert(width_px > 0);
        std.debug.assert(height_px > 0);
        std.debug.assert(msaa_samples == 1 or msaa_samples == 4);
        device.retainChild();
        var rt: RenderTarget = .{
            .device = device,
            .width_px = width_px,
            .height_px = height_px,
            .msaa_samples = msaa_samples,
        };
        rt.recreate();
        return rt;
    }

    pub fn deinit(self: *RenderTarget) void {
        self.releaseAttachments();
        self.device.releaseChild();
        self.* = undefined;
    }

    pub fn resize(self: *RenderTarget, width_px: u32, height_px: u32) void {
        if (width_px == 0 or height_px == 0) return;
        if (self.width_px == width_px and self.height_px == height_px) return;
        self.device.waitIdle();
        self.width_px = width_px;
        self.height_px = height_px;
        self.recreate();
    }

    pub fn setMsaaSamples(self: *RenderTarget, msaa_samples: u8) void {
        std.debug.assert(msaa_samples == 1 or msaa_samples == 4);
        if (self.msaa_samples == msaa_samples) return;
        self.device.waitIdle();
        self.msaa_samples = msaa_samples;
        self.recreate();
    }

    fn releaseAttachments(self: *RenderTarget) void {
        const gctx = self.device.gctx;
        gctx.releaseResource(self.color_view);
        gctx.releaseResource(self.color_tex);
        gctx.releaseResource(self.msaa_view);
        gctx.releaseResource(self.msaa_tex);
        gctx.releaseResource(self.depth_view);
        gctx.releaseResource(self.depth_tex);
        self.color_view = .{};
        self.color_tex = .{};
        self.msaa_view = .{};
        self.msaa_tex = .{};
        self.depth_view = .{};
        self.depth_tex = .{};
    }

    fn recreate(self: *RenderTarget) void {
        self.releaseAttachments();
        const gctx = self.device.gctx;

        self.color_tex = gctx.createTexture(.{
            .label = wgpu.StringView.fromSlice("z3d-hdr-color"),
            .usage = .{ .render_attachment = true, .texture_binding = true },
            .dimension = .tdim_2d,
            .size = .{
                .width = self.width_px,
                .height = self.height_px,
                .depth_or_array_layers = 1,
            },
            .format = hdr_format,
            .mip_level_count = 1,
            .sample_count = 1,
        });
        self.color_view = gctx.createTextureView(self.color_tex, .{
            .format = hdr_format,
            .dimension = .tvdim_2d,
            .mip_level_count = 1,
            .array_layer_count = 1,
        });

        if (self.msaa_samples > 1) {
            self.msaa_tex = gctx.createTexture(.{
                .label = wgpu.StringView.fromSlice("z3d-hdr-msaa"),
                .usage = .{ .render_attachment = true },
                .dimension = .tdim_2d,
                .size = .{
                    .width = self.width_px,
                    .height = self.height_px,
                    .depth_or_array_layers = 1,
                },
                .format = hdr_format,
                .mip_level_count = 1,
                .sample_count = self.msaa_samples,
            });
            self.msaa_view = gctx.createTextureView(self.msaa_tex, .{
                .format = hdr_format,
                .dimension = .tvdim_2d,
                .mip_level_count = 1,
                .array_layer_count = 1,
            });
        }

        self.depth_tex = gctx.createTexture(.{
            .label = wgpu.StringView.fromSlice("z3d-depth"),
            .usage = .{ .render_attachment = true, .texture_binding = true },
            .dimension = .tdim_2d,
            .size = .{
                .width = self.width_px,
                .height = self.height_px,
                .depth_or_array_layers = 1,
            },
            .format = depth_format,
            .mip_level_count = 1,
            .sample_count = self.msaa_samples,
        });
        self.depth_view = gctx.createTextureView(self.depth_tex, .{
            .format = depth_format,
            .dimension = .tvdim_2d,
            .mip_level_count = 1,
            .array_layer_count = 1,
            .aspect = .depth_only,
        });

        self.generation +%= 1;
    }
};
