const std = @import("std");
const zgpu = @import("zgpu");
const wgpu = zgpu.wgpu;
const core_color = @import("../core/color.zig");
const core_surface = @import("../core/surface.zig");
const gpu_buffer = @import("../gpu/buffer.zig");
const gpu_device = @import("../gpu/device.zig");
const gpu_texture = @import("../gpu/texture.zig");
const scene_camera = @import("../scene/camera.zig");

const wgsl_sprite2d = @embedFile("../shaders/sprite2d.wgsl");

pub const max_sprites_per_frame: u32 = 65536;

pub const SamplerFilter = enum(u8) {
    linear = 0,
    nearest = 1,
};

pub const SpriteDesc = struct {
    position: [2]f32,
    size: [2]f32,
    scale: [2]f32 = .{ 1.0, 1.0 },
    pivot: [2]f32 = .{ 0.0, 0.0 },
    rotation_rad: f32 = 0.0,
    uv_rect: [4]f32 = .{ 0.0, 0.0, 1.0, 1.0 },
    flip_x: bool = false,
    flip_y: bool = false,
    tint: core_color.LinearColor = .white,
    filter: SamplerFilter = .linear,
};

pub const SpriteInstance = extern struct {
    pos_size: [4]f32,
    pivot_rot_flip: [4]f32,
    uv_rect: [4]f32,
    color: [4]f32,
};

const SpriteUniforms = extern struct {
    view_proj: [16]f32,
    params: [4]f32,
};

comptime {
    std.debug.assert(@sizeOf(SpriteInstance) == 64);
    std.debug.assert(@sizeOf(SpriteUniforms) == 80);
}

pub const BatchRun = struct {
    texture_view: zgpu.TextureViewHandle,
    filter: SamplerFilter,
    first_instance: u32,
    instance_count: u32,
};

/// CPU-side sprite batch recorder that groups consecutive sprites sharing texture and sampler.
pub const SpriteList = struct {
    gpa: std.mem.Allocator,
    instances: std.ArrayList(SpriteInstance) = .empty,
    batches: std.ArrayList(BatchRun) = .empty,

    pub fn init(gpa: std.mem.Allocator) SpriteList {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *SpriteList) void {
        self.batches.deinit(self.gpa);
        self.instances.deinit(self.gpa);
        self.* = undefined;
    }

    pub fn clear(self: *SpriteList) void {
        self.instances.clearRetainingCapacity();
        self.batches.clearRetainingCapacity();
    }

    pub fn draw(
        self: *SpriteList,
        texture: *const gpu_texture.GpuTexture,
        desc: SpriteDesc,
    ) !void {
        try self.drawView(texture.view, desc);
    }

    pub fn drawView(
        self: *SpriteList,
        texture_view: zgpu.TextureViewHandle,
        desc: SpriteDesc,
    ) !void {
        if (self.instances.items.len >= max_sprites_per_frame) return;
        const scaled_w = desc.size[0] * desc.scale[0];
        const scaled_h = desc.size[1] * desc.scale[1];
        if (scaled_w == 0.0 or scaled_h == 0.0) return;

        var flip_bits: u32 = 0;
        if (desc.flip_x) flip_bits |= 1;
        if (desc.flip_y) flip_bits |= 2;

        const idx: u32 = @intCast(self.instances.items.len);
        try self.instances.append(self.gpa, .{
            .pos_size = .{ desc.position[0], desc.position[1], scaled_w, scaled_h },
            .pivot_rot_flip = .{
                desc.pivot[0],
                desc.pivot[1],
                desc.rotation_rad,
                @floatFromInt(flip_bits),
            },
            .uv_rect = desc.uv_rect,
            .color = desc.tint.toArray(),
        });

        if (self.batches.lastPtr()) |last_batch| {
            if (last_batch.texture_view.id == texture_view.id and
                last_batch.filter == desc.filter)
            {
                last_batch.instance_count += 1;
                return;
            }
        }
        try self.batches.append(self.gpa, .{
            .texture_view = texture_view,
            .filter = desc.filter,
            .first_instance = idx,
            .instance_count = 1,
        });
    }
};

/// Computes a column-major view-projection matrix matching scene.Camera2D.worldToScreen.
pub fn cameraViewProjMatrix(
    camera: scene_camera.Camera2D,
    viewport_w: f32,
    viewport_h: f32,
) [16]f32 {
    const safe_w = @max(viewport_w, 1.0);
    const safe_h = @max(viewport_h, 1.0);
    const c = @cos(-camera.rotation_rad);
    const s = @sin(-camera.rotation_rad);
    const sx = (2.0 * camera.zoom) / safe_w;
    const sy = (-2.0 * camera.zoom) / safe_h;
    const px = camera.position[0];
    const py = camera.position[1];

    return .{
        sx * c,                  sy * s,                  0.0, 0.0,
        -sx * s,                 sy * c,                  0.0, 0.0,
        0.0,                     0.0,                     1.0, 0.0,
        -sx * (c * px - s * py), -sy * (s * px + c * py), 0.0, 1.0,
    };
}

/// Evaluates the world-space position of a normalized sprite corner in [0, 1]^2.
pub fn transformSpriteCorner(desc: SpriteDesc, corner: [2]f32) [2]f32 {
    const local_x = (corner[0] - desc.pivot[0]) * (desc.size[0] * desc.scale[0]);
    const local_y = (corner[1] - desc.pivot[1]) * (desc.size[1] * desc.scale[1]);
    const cos_r = @cos(desc.rotation_rad);
    const sin_r = @sin(desc.rotation_rad);
    return .{
        desc.position[0] + local_x * cos_r - local_y * sin_r,
        desc.position[1] + local_x * sin_r + local_y * cos_r,
    };
}

const BindGroupKey = struct {
    view_id: u32,
    filter: SamplerFilter,
};

/// Instanced 2D sprite and tile batch renderer supporting arbitrary GpuTextures,
/// linear and nearest samplers, and Camera2D transforms.
pub const SpriteBatch = struct {
    gpa: std.mem.Allocator,
    device: *gpu_device.Device,
    list: SpriteList,

    sampler_linear: zgpu.SamplerHandle,
    sampler_nearest: zgpu.SamplerHandle,
    bgl: zgpu.BindGroupLayoutHandle,
    pipeline_layout: zgpu.PipelineLayoutHandle,
    pipe_straight: zgpu.RenderPipelineHandle,
    pipe_premul: zgpu.RenderPipelineHandle,

    instance_buffer: gpu_buffer.DynamicBuffer(SpriteInstance),
    bind_groups: std.AutoHashMapUnmanaged(BindGroupKey, zgpu.BindGroupHandle) = .empty,

    pub fn init(gpa: std.mem.Allocator, device: *gpu_device.Device) !*SpriteBatch {
        const gctx = device.gctx;

        const sampler_linear = gctx.createSampler(.{
            .address_mode_u = .clamp_to_edge,
            .address_mode_v = .clamp_to_edge,
            .mag_filter = .linear,
            .min_filter = .linear,
            .mipmap_filter = .linear,
        });
        const sampler_nearest = gctx.createSampler(.{
            .address_mode_u = .clamp_to_edge,
            .address_mode_v = .clamp_to_edge,
            .mag_filter = .nearest,
            .min_filter = .nearest,
            .mipmap_filter = .nearest,
        });

        const bgl = gctx.createBindGroupLayout(&.{
            zgpu.bufferEntry(0, .{ .vertex = true, .fragment = true }, .uniform, true, 0),
            zgpu.textureEntry(1, .{ .fragment = true }, .float, .tvdim_2d, false),
            zgpu.samplerEntry(2, .{ .fragment = true }, .filtering),
        });
        const pipeline_layout = gctx.createPipelineLayout(&.{bgl});
        const pipe_straight = createSpritePipeline(gctx, pipeline_layout, .@"opaque");
        const pipe_premul = createSpritePipeline(gctx, pipeline_layout, .premultiplied);

        var instance_buffer = gpu_buffer.DynamicBuffer(SpriteInstance).init(
            .{ .vertex = true },
            "z3d-sprite2d-instances",
        );
        _ = instance_buffer.ensureCapacity(gctx, 512);

        const self = try gpa.create(SpriteBatch);
        self.* = .{
            .gpa = gpa,
            .device = device,
            .list = SpriteList.init(gpa),
            .sampler_linear = sampler_linear,
            .sampler_nearest = sampler_nearest,
            .bgl = bgl,
            .pipeline_layout = pipeline_layout,
            .pipe_straight = pipe_straight,
            .pipe_premul = pipe_premul,
            .instance_buffer = instance_buffer,
        };
        return self;
    }

    pub fn deinit(self: *SpriteBatch) void {
        const gctx = self.device.gctx;
        self.invalidateBindGroups();
        self.bind_groups.deinit(self.gpa);
        self.list.deinit();
        self.instance_buffer.deinit(gctx);
        gctx.releaseResource(self.pipe_premul);
        gctx.releaseResource(self.pipe_straight);
        gctx.releaseResource(self.pipeline_layout);
        gctx.releaseResource(self.bgl);
        gctx.releaseResource(self.sampler_nearest);
        gctx.releaseResource(self.sampler_linear);
        const gpa = self.gpa;
        self.* = undefined;
        gpa.destroy(self);
    }

    /// Releases cached texture bind groups. Call after destroying textures that were drawn.
    pub fn invalidateBindGroups(self: *SpriteBatch) void {
        const gctx = self.device.gctx;
        var it = self.bind_groups.valueIterator();
        while (it.next()) |bg| {
            gctx.releaseResource(bg.*);
        }
        self.bind_groups.clearRetainingCapacity();
    }

    pub fn begin(self: *SpriteBatch) void {
        self.list.clear();
    }

    pub fn draw(
        self: *SpriteBatch,
        texture: *const gpu_texture.GpuTexture,
        desc: SpriteDesc,
    ) !void {
        try self.list.draw(texture, desc);
    }

    /// Uploads recorded sprite instances to the GPU buffer. Call before beginRenderPass.
    pub fn prepare(self: *SpriteBatch) u32 {
        const items = self.list.instances.items;
        if (items.len == 0) return 0;
        _ = self.instance_buffer.upload(self.device.gctx, items);
        return @intCast(items.len);
    }

    /// Draws all recorded sprite batches into an active render pass.
    pub fn drawPass(
        self: *SpriteBatch,
        pass: wgpu.RenderPassEncoder,
        width_px: u32,
        height_px: u32,
        camera: scene_camera.Camera2D,
        alpha_mode: core_surface.AlphaMode,
    ) !void {
        if (self.list.instances.items.len == 0) return;
        const gctx = self.device.gctx;
        const vbuf = gctx.lookupResource(self.instance_buffer.handle) orelse return;

        const premul_flag: f32 = if (alpha_mode == .premultiplied) 1.0 else 0.0;
        const uniform = gctx.uniformsAllocate(SpriteUniforms, 1);
        uniform.slice[0] = .{
            .view_proj = cameraViewProjMatrix(
                camera,
                @floatFromInt(@max(width_px, 1)),
                @floatFromInt(@max(height_px, 1)),
            ),
            .params = .{ premul_flag, 0.0, 0.0, 0.0 },
        };

        const pipe_handle = if (alpha_mode == .premultiplied)
            self.pipe_premul
        else
            self.pipe_straight;
        pass.setPipeline(gctx.lookupResource(pipe_handle).?);
        pass.setVertexBuffer(
            0,
            vbuf,
            0,
            @as(u64, self.list.instances.items.len) * @sizeOf(SpriteInstance),
        );

        for (self.list.batches.items) |batch| {
            const bg_handle = try self.getOrCreateBindGroup(batch.texture_view, batch.filter);
            const raw_bg = gctx.lookupResource(bg_handle) orelse continue;
            pass.setBindGroup(0, raw_bg, &.{uniform.offset});
            pass.draw(6, batch.instance_count, 0, batch.first_instance);
        }
    }

    pub fn renderToSurface(
        self: *SpriteBatch,
        target: *gpu_device.SurfaceTarget,
        camera: scene_camera.Camera2D,
        clear_color: [4]f32,
    ) !void {
        const back_buffer_view = target.currentTextureView();
        defer back_buffer_view.release();
        try self.renderToView(
            back_buffer_view,
            target.width_px,
            target.height_px,
            camera,
            clear_color,
            target.alpha_mode,
        );
        target.present();
    }

    pub fn renderToView(
        self: *SpriteBatch,
        back_buffer_view: wgpu.TextureView,
        width_px: u32,
        height_px: u32,
        camera: scene_camera.Camera2D,
        clear_color: [4]f32,
        alpha_mode: core_surface.AlphaMode,
    ) !void {
        const gctx = self.device.gctx;
        _ = self.prepare();

        const encoder = gctx.device.createCommandEncoder(null);
        defer encoder.release();

        const color_attachment = wgpu.RenderPassColorAttachment{
            .view = back_buffer_view,
            .load_op = .clear,
            .store_op = .store,
            .clear_value = .{
                .r = clear_color[0],
                .g = clear_color[1],
                .b = clear_color[2],
                .a = clear_color[3],
            },
        };
        const pass = encoder.beginRenderPass(.{
            .color_attachment_count = 1,
            .color_attachments = &.{color_attachment},
        });
        try self.drawPass(pass, width_px, height_px, camera, alpha_mode);
        pass.end();
        pass.release();

        const commands = encoder.finish(null);
        defer commands.release();
        gctx.submit(&.{commands});
    }

    fn getOrCreateBindGroup(
        self: *SpriteBatch,
        view: zgpu.TextureViewHandle,
        filter: SamplerFilter,
    ) !zgpu.BindGroupHandle {
        const key: BindGroupKey = .{ .view_id = view.id, .filter = filter };
        if (self.bind_groups.get(key)) |cached| return cached;

        const gctx = self.device.gctx;
        const sampler = switch (filter) {
            .linear => self.sampler_linear,
            .nearest => self.sampler_nearest,
        };
        const bg = gctx.createBindGroup(self.bgl, &.{
            .{
                .binding = 0,
                .buffer_handle = gctx.uniforms.buffer,
                .offset = 0,
                .size = @sizeOf(SpriteUniforms),
            },
            .{ .binding = 1, .texture_view_handle = view },
            .{ .binding = 2, .sampler_handle = sampler },
        });
        try self.bind_groups.put(self.gpa, key, bg);
        return bg;
    }
};

fn createSpritePipeline(
    gctx: *zgpu.GraphicsContext,
    layout: zgpu.PipelineLayoutHandle,
    alpha_mode: core_surface.AlphaMode,
) zgpu.RenderPipelineHandle {
    const shader = zgpu.createWgslShaderModule(gctx.device, wgsl_sprite2d, "z3d_sprite2d");
    defer shader.release();

    const attrs = [_]wgpu.VertexAttribute{
        .{
            .format = .float32x4,
            .offset = @offsetOf(SpriteInstance, "pos_size"),
            .shader_location = 0,
        },
        .{
            .format = .float32x4,
            .offset = @offsetOf(SpriteInstance, "pivot_rot_flip"),
            .shader_location = 1,
        },
        .{
            .format = .float32x4,
            .offset = @offsetOf(SpriteInstance, "uv_rect"),
            .shader_location = 2,
        },
        .{
            .format = .float32x4,
            .offset = @offsetOf(SpriteInstance, "color"),
            .shader_location = 3,
        },
    };
    const buffers = [_]wgpu.VertexBufferLayout{.{
        .array_stride = @sizeOf(SpriteInstance),
        .step_mode = .instance,
        .attribute_count = attrs.len,
        .attributes = &attrs,
    }};

    const blend_state: wgpu.BlendState = switch (alpha_mode) {
        .premultiplied => .{
            .color = .{ .operation = .add, .src_factor = .one, .dst_factor = .one_minus_src_alpha },
            .alpha = .{ .operation = .add, .src_factor = .one, .dst_factor = .one_minus_src_alpha },
        },
        .@"opaque" => .{
            .color = .{
                .operation = .add,
                .src_factor = .src_alpha,
                .dst_factor = .one_minus_src_alpha,
            },
            .alpha = .{ .operation = .add, .src_factor = .one, .dst_factor = .one_minus_src_alpha },
        },
    };
    const color_targets = [_]wgpu.ColorTargetState{.{
        .format = gpu_device.Device.swapchainFormat(),
        .blend = &blend_state,
    }};

    return gctx.createRenderPipeline(layout, .{
        .vertex = .{
            .module = shader,
            .entry_point = wgpu.StringView.fromSlice("vs_main"),
            .buffer_count = buffers.len,
            .buffers = &buffers,
        },
        .primitive = .{ .topology = .triangle_list, .front_face = .ccw, .cull_mode = .none },
        .depth_stencil = null,
        .multisample = .{ .count = 1 },
        .fragment = &.{
            .module = shader,
            .entry_point = wgpu.StringView.fromSlice("fs_main"),
            .target_count = color_targets.len,
            .targets = &color_targets,
        },
    });
}

test "sprite list merges consecutive batches and splits on texture or sampler change" {
    var list = SpriteList.init(std.testing.allocator);
    defer list.deinit();

    const tex_a: gpu_texture.GpuTexture = .{ .view = .{ .id = 1 } };
    const tex_b: gpu_texture.GpuTexture = .{ .view = .{ .id = 2 } };

    try list.draw(&tex_a, .{ .position = .{ 0, 0 }, .size = .{ 32, 32 }, .filter = .linear });
    try list.draw(&tex_a, .{ .position = .{ 32, 0 }, .size = .{ 32, 32 }, .filter = .linear });
    try list.draw(&tex_a, .{ .position = .{ 64, 0 }, .size = .{ 32, 32 }, .filter = .nearest });
    try list.draw(&tex_b, .{
        .position = .{ 96, 0 },
        .size = .{ 16, 16 },
        .scale = .{ 2.0, 2.0 },
        .flip_x = true,
        .flip_y = true,
        .filter = .nearest,
    });

    try std.testing.expectEqual(@as(usize, 4), list.instances.items.len);
    try std.testing.expectEqual(@as(usize, 3), list.batches.items.len);

    try std.testing.expectEqual(@as(u32, 0), list.batches.items[0].first_instance);
    try std.testing.expectEqual(@as(u32, 2), list.batches.items[0].instance_count);
    try std.testing.expectEqual(SamplerFilter.linear, list.batches.items[0].filter);

    try std.testing.expectEqual(@as(u32, 2), list.batches.items[1].first_instance);
    try std.testing.expectEqual(@as(u32, 1), list.batches.items[1].instance_count);
    try std.testing.expectEqual(SamplerFilter.nearest, list.batches.items[1].filter);

    try std.testing.expectEqual(@as(u32, 3), list.batches.items[2].first_instance);
    try std.testing.expectEqual(@as(u32, 1), list.batches.items[2].instance_count);

    // Verify scale and flip bits encoding on the last instance.
    const inst = list.instances.items[3];
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), inst.pos_size[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), inst.pos_size[3], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), inst.pivot_rot_flip[3], 1e-5);
}

test "camera2d view projection matrix matches worldToScreen NDC mapping" {
    const cam: scene_camera.Camera2D = .{
        .position = .{ 120.0, -40.0 },
        .zoom = 1.75,
        .rotation_rad = 0.4,
    };
    const vp_w: f32 = 800.0;
    const vp_h: f32 = 600.0;
    const mat = cameraViewProjMatrix(cam, vp_w, vp_h);

    const wx: f32 = 210.0;
    const wy: f32 = 55.0;
    const ndc_x = mat[0] * wx + mat[4] * wy + mat[12];
    const ndc_y = mat[1] * wx + mat[5] * wy + mat[13];

    const screen = cam.worldToScreen(wx, wy, vp_w, vp_h);
    const expected_x = (screen[0] / vp_w) * 2.0 - 1.0;
    const expected_y = 1.0 - (screen[1] / vp_h) * 2.0;

    try std.testing.expectApproxEqAbs(expected_x, ndc_x, 1e-4);
    try std.testing.expectApproxEqAbs(expected_y, ndc_y, 1e-4);
}

test "sprite corner transform rotates around pivot with scale" {
    const desc: SpriteDesc = .{
        .position = .{ 100.0, 200.0 },
        .size = .{ 20.0, 10.0 },
        .scale = .{ 2.0, 2.0 },
        .pivot = .{ 0.5, 0.5 },
        .rotation_rad = std.math.pi * 0.5,
    };
    // Unrotated top-right corner is (+20, -10) from pivot; rotated +90 deg -> (+10, +20).
    const p = transformSpriteCorner(desc, .{ 1.0, 0.0 });
    try std.testing.expectApproxEqAbs(@as(f32, 110.0), p[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 220.0), p[1], 1e-4);
}
