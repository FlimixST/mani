const std = @import("std");
const zgpu = @import("zgpu");
const wgpu = zgpu.wgpu;
const core_surface = @import("../core/surface.zig");
const gpu_buffer = @import("../gpu/buffer.zig");
const gpu_device = @import("../gpu/device.zig");
const ui_atlas = @import("../ui/atlas.zig");
const ui_draw = @import("../ui/draw_list.zig");

const wgsl_ui_quad = @embedFile("../shaders/ui_quad.wgsl");

const UiUniforms = extern struct {
    viewport: [4]f32,
};

comptime {
    std.debug.assert(@sizeOf(UiUniforms) == 16);
}

const AtlasGpuTex = struct {
    texture: zgpu.TextureHandle = .{},
    view: zgpu.TextureViewHandle = .{},
    width: u32 = 0,
    height: u32 = 0,
    source_ptr: usize = 0,
    uploaded_version: u64 = 0,

    fn release(self: *AtlasGpuTex, gctx: *zgpu.GraphicsContext) void {
        gctx.releaseResource(self.view);
        gctx.releaseResource(self.texture);
        self.view = .{};
        self.texture = .{};
        self.width = 0;
        self.height = 0;
        self.source_ptr = 0;
        self.uploaded_version = 0;
    }
};

const DrawRun = struct {
    start: u32,
    count: u32,
    external_view: ?wgpu.TextureView = null,
};

/// Standalone 2D UI renderer supporting straight and premultiplied alpha targets
/// and safe multi-window sharing of font/SVG atlases via monotonic version tracking.
pub const UiRenderer = struct {
    gpa: std.mem.Allocator,
    device: *gpu_device.Device,

    sampler: zgpu.SamplerHandle,
    glyph_tex: AtlasGpuTex,
    icon_tex: AtlasGpuTex,

    bgl: zgpu.BindGroupLayoutHandle,
    bg: zgpu.BindGroupHandle,
    pipeline_layout: zgpu.PipelineLayoutHandle,
    pipe_straight: zgpu.RenderPipelineHandle,
    pipe_premul: zgpu.RenderPipelineHandle,

    quad_buffer: gpu_buffer.DynamicBuffer(ui_draw.UiQuad),
    draw_runs: std.ArrayList(DrawRun) = .empty,

    pub fn init(gpa: std.mem.Allocator, device: *gpu_device.Device) !*UiRenderer {
        const gctx = device.gctx;

        const sampler = gctx.createSampler(.{
            .address_mode_u = .clamp_to_edge,
            .address_mode_v = .clamp_to_edge,
            .mag_filter = .linear,
            .min_filter = .linear,
            .mipmap_filter = .nearest,
        });

        const zero_r8 = [1]u8{0};
        const white_rgba = [4]u8{ 255, 255, 255, 255 };
        const glyph_tex = createAtlasTex(gctx, 1, 1, .r8_unorm, &zero_r8, 1);
        const icon_tex = createAtlasTex(gctx, 1, 1, .rgba8_unorm, &white_rgba, 4);

        const bgl = gctx.createBindGroupLayout(&.{
            zgpu.bufferEntry(0, .{ .vertex = true, .fragment = true }, .uniform, true, 0),
            zgpu.textureEntry(1, .{ .fragment = true }, .float, .tvdim_2d, false),
            zgpu.textureEntry(2, .{ .fragment = true }, .float, .tvdim_2d, false),
            zgpu.samplerEntry(3, .{ .fragment = true }, .filtering),
        });
        const pipeline_layout = gctx.createPipelineLayout(&.{bgl});
        const pipe_straight = createUiPipeline(gctx, pipeline_layout, .@"opaque");
        const pipe_premul = createUiPipeline(gctx, pipeline_layout, .premultiplied);

        var quad_buffer = gpu_buffer.DynamicBuffer(ui_draw.UiQuad).init(
            .{ .vertex = true },
            "z3d-ui-quads",
        );
        _ = quad_buffer.ensureCapacity(gctx, 512);

        const bg = createBindGroup(gctx, bgl, glyph_tex.view, icon_tex.view, sampler);

        const self = try gpa.create(UiRenderer);
        self.* = .{
            .gpa = gpa,
            .device = device,
            .sampler = sampler,
            .glyph_tex = glyph_tex,
            .icon_tex = icon_tex,
            .bgl = bgl,
            .bg = bg,
            .pipeline_layout = pipeline_layout,
            .pipe_straight = pipe_straight,
            .pipe_premul = pipe_premul,
            .quad_buffer = quad_buffer,
        };
        return self;
    }

    pub fn deinit(self: *UiRenderer) void {
        const gctx = self.device.gctx;
        self.draw_runs.deinit(self.gpa);
        self.quad_buffer.deinit(gctx);
        gctx.releaseResource(self.pipe_premul);
        gctx.releaseResource(self.pipe_straight);
        gctx.releaseResource(self.pipeline_layout);
        gctx.releaseResource(self.bg);
        gctx.releaseResource(self.bgl);
        self.icon_tex.release(gctx);
        self.glyph_tex.release(gctx);
        gctx.releaseResource(self.sampler);
        const gpa = self.gpa;
        self.* = undefined;
        gpa.destroy(self);
    }

    /// Uploads dirty atlas rows and quad vertex data. Returns the quad count to draw.
    pub fn prepare(self: *UiRenderer, ui_layer: ui_draw.UiLayer) u32 {
        self.syncAtlases(ui_layer);
        self.draw_runs.clearRetainingCapacity();
        const quads = ui_layer.draw_list.slice();
        const count: u32 = @intCast(@min(quads.len, ui_draw.max_ui_quads));
        if (count == 0) return 0;

        _ = self.quad_buffer.upload(self.device.gctx, quads[0..count]);
        const ext_views = ui_layer.draw_list.external_views.items;
        if (ext_views.len == 0) {
            self.draw_runs.append(self.gpa, .{
                .start = 0,
                .count = count,
                .external_view = null,
            }) catch {};
            return count;
        }

        var run_start: u32 = 0;
        var run_slot: u32 = quadTexSlot(quads[0]);
        for (1..count) |i| {
            const slot = quadTexSlot(quads[i]);
            if (slot != run_slot) {
                self.appendRun(run_start, @as(u32, @intCast(i)) - run_start, run_slot, ext_views);
                run_start = @intCast(i);
                run_slot = slot;
            }
        }
        self.appendRun(run_start, count - run_start, run_slot, ext_views);
        return count;
    }

    fn appendRun(
        self: *UiRenderer,
        start: u32,
        count: u32,
        slot: u32,
        ext_views: []const *anyopaque,
    ) void {
        const view: ?wgpu.TextureView = if (slot > 0 and slot <= ext_views.len)
            @ptrCast(ext_views[slot - 1])
        else
            null;
        self.draw_runs.append(self.gpa, .{
            .start = start,
            .count = count,
            .external_view = view,
        }) catch {};
    }

    /// Records UI draw commands into an active render pass. Call prepare() before beginRenderPass.
    pub fn drawPass(
        self: *UiRenderer,
        pass: wgpu.RenderPassEncoder,
        width_px: u32,
        height_px: u32,
        quad_count: u32,
        alpha_mode: core_surface.AlphaMode,
    ) void {
        if (quad_count == 0) return;
        const gctx = self.device.gctx;
        const premul_flag: f32 = if (alpha_mode == .premultiplied) 1.0 else 0.0;
        const ui_u = gctx.uniformsAllocate(UiUniforms, 1);
        ui_u.slice[0] = .{
            .viewport = .{
                @floatFromInt(@max(width_px, 1)),
                @floatFromInt(@max(height_px, 1)),
                premul_flag,
                0.0,
            },
        };
        const pipe_handle = if (alpha_mode == .premultiplied)
            self.pipe_premul
        else
            self.pipe_straight;
        const qbuf = gctx.lookupResource(self.quad_buffer.handle) orelse return;
        const default_bg = gctx.lookupResource(self.bg) orelse return;
        pass.setPipeline(gctx.lookupResource(pipe_handle).?);
        pass.setVertexBuffer(0, qbuf, 0, @as(u64, quad_count) * @sizeOf(ui_draw.UiQuad));

        if (self.draw_runs.items.len == 0) {
            pass.setBindGroup(0, default_bg, &.{ui_u.offset});
            pass.draw(6, quad_count, 0, 0);
            return;
        }

        const bgl = gctx.lookupResource(self.bgl);
        const uniform_buf = gctx.lookupResource(gctx.uniforms.buffer);
        const glyph_view = gctx.lookupResource(self.glyph_tex.view);
        const sampler = gctx.lookupResource(self.sampler);

        for (self.draw_runs.items) |run| {
            if (run.external_view) |ext_view| {
                if (bgl != null and uniform_buf != null and glyph_view != null and sampler != null) {
                    const entries = [_]wgpu.BindGroupEntry{
                        .{
                            .binding = 0,
                            .buffer = uniform_buf.?,
                            .offset = 0,
                            .size = @sizeOf(UiUniforms),
                        },
                        .{ .binding = 1, .size = 0, .texture_view = glyph_view.? },
                        .{ .binding = 2, .size = 0, .texture_view = ext_view },
                        .{ .binding = 3, .size = 0, .sampler = sampler.? },
                    };
                    const ext_bg = gctx.device.createBindGroup(.{
                        .layout = bgl.?,
                        .entry_count = entries.len,
                        .entries = &entries,
                    });
                    defer ext_bg.release();
                    pass.setBindGroup(0, ext_bg, &.{ui_u.offset});
                    pass.draw(6, run.count, 0, run.start);
                    continue;
                }
            }
            pass.setBindGroup(0, default_bg, &.{ui_u.offset});
            pass.draw(6, run.count, 0, run.start);
        }
    }

    pub fn renderToSurface(
        self: *UiRenderer,
        target: *gpu_device.SurfaceTarget,
        ui_layer: ui_draw.UiLayer,
        clear_color: [4]f32,
    ) void {
        const back_buffer_view = target.currentTextureView();
        defer back_buffer_view.release();
        self.renderToView(
            back_buffer_view,
            target.width_px,
            target.height_px,
            ui_layer,
            clear_color,
            target.alpha_mode,
        );
        target.present();
    }

    pub fn renderToView(
        self: *UiRenderer,
        back_buffer_view: wgpu.TextureView,
        width_px: u32,
        height_px: u32,
        ui_layer: ui_draw.UiLayer,
        clear_color: [4]f32,
        alpha_mode: core_surface.AlphaMode,
    ) void {
        const gctx = self.device.gctx;
        const count = self.prepare(ui_layer);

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
        self.drawPass(pass, width_px, height_px, count, alpha_mode);
        pass.end();
        pass.release();

        const commands = encoder.finish(null);
        defer commands.release();
        gctx.submit(&.{commands});
    }

    fn syncAtlases(self: *UiRenderer, ui_layer: ui_draw.UiLayer) void {
        const gctx = self.device.gctx;
        var rebuild_bg = false;

        if (ui_layer.fonts) |fonts| {
            if (syncSingleAtlas(gctx, &self.glyph_tex, &fonts.atlas, .r8_unorm)) {
                rebuild_bg = true;
            }
        }
        if (ui_layer.svgs) |svgs| {
            if (syncSingleAtlas(gctx, &self.icon_tex, &svgs.atlas, .rgba8_unorm)) {
                rebuild_bg = true;
            }
        }

        if (rebuild_bg) {
            gctx.releaseResource(self.bg);
            self.bg = createBindGroup(
                gctx,
                self.bgl,
                self.glyph_tex.view,
                self.icon_tex.view,
                self.sampler,
            );
        }
    }
};

fn quadTexSlot(quad: ui_draw.UiQuad) u32 {
    const raw = quad.params[3];
    if (raw <= 0.5) return 0;
    return @intFromFloat(raw + 0.5);
}

fn syncSingleAtlas(
    gctx: *zgpu.GraphicsContext,
    dst: *AtlasGpuTex,
    src: *const ui_atlas.Atlas,
    format: wgpu.TextureFormat,
) bool {
    const src_ptr = @intFromPtr(src);
    const need_recreate = dst.width != src.width or dst.height != src.height;
    if (need_recreate) {
        dst.release(gctx);
        dst.* = createAtlasTex(gctx, src.width, src.height, format, src.pixels, src.bytes_per_pixel);
        dst.source_ptr = src_ptr;
        dst.uploaded_version = src.version;
        return true;
    }

    const uploaded_ver: u64 = if (dst.source_ptr == src_ptr) dst.uploaded_version else 0;
    const band = src.dirtyBandSince(uploaded_ver) orelse return false;
    if (band.y_max > band.y_min) {
        const y0 = band.y_min;
        const rows = @min(band.y_max, src.height) - y0;
        const row_bytes: usize = @as(usize, src.width) * @as(usize, src.bytes_per_pixel);
        const start = @as(usize, y0) * row_bytes;
        const end = start + @as(usize, rows) * row_bytes;
        if (gctx.lookupResource(dst.texture)) |raw_tex| {
            gctx.queue.writeTexture(
                .{
                    .texture = raw_tex,
                    .mip_level = 0,
                    .origin = .{ .x = 0, .y = y0, .z = 0 },
                    .aspect = .all,
                },
                .{
                    .offset = 0,
                    .bytes_per_row = src.width * src.bytes_per_pixel,
                    .rows_per_image = rows,
                },
                .{
                    .width = src.width,
                    .height = rows,
                    .depth_or_array_layers = 1,
                },
                u8,
                src.pixels[start..end],
            );
        }
    }
    dst.source_ptr = src_ptr;
    dst.uploaded_version = src.version;
    return false;
}

fn createAtlasTex(
    gctx: *zgpu.GraphicsContext,
    width: u32,
    height: u32,
    format: wgpu.TextureFormat,
    pixels: []const u8,
    bytes_per_pixel: u32,
) AtlasGpuTex {
    const tex = gctx.createTexture(.{
        .usage = .{ .texture_binding = true, .copy_dst = true },
        .dimension = .tdim_2d,
        .size = .{
            .width = width,
            .height = height,
            .depth_or_array_layers = 1,
        },
        .format = format,
        .mip_level_count = 1,
        .sample_count = 1,
    });
    const view = gctx.createTextureView(tex, .{
        .format = format,
        .dimension = .tvdim_2d,
        .mip_level_count = 1,
        .array_layer_count = 1,
    });
    if (gctx.lookupResource(tex)) |raw_tex| {
        const expected = @as(usize, width) * @as(usize, height) * @as(usize, bytes_per_pixel);
        gctx.queue.writeTexture(
            .{
                .texture = raw_tex,
                .mip_level = 0,
                .origin = .{ .x = 0, .y = 0, .z = 0 },
                .aspect = .all,
            },
            .{
                .offset = 0,
                .bytes_per_row = width * bytes_per_pixel,
                .rows_per_image = height,
            },
            .{
                .width = width,
                .height = height,
                .depth_or_array_layers = 1,
            },
            u8,
            pixels[0..expected],
        );
    }
    return .{
        .texture = tex,
        .view = view,
        .width = width,
        .height = height,
    };
}

fn createBindGroup(
    gctx: *zgpu.GraphicsContext,
    bgl: zgpu.BindGroupLayoutHandle,
    glyph_view: zgpu.TextureViewHandle,
    icon_view: zgpu.TextureViewHandle,
    sampler: zgpu.SamplerHandle,
) zgpu.BindGroupHandle {
    return gctx.createBindGroup(bgl, &.{
        .{
            .binding = 0,
            .buffer_handle = gctx.uniforms.buffer,
            .offset = 0,
            .size = @sizeOf(UiUniforms),
        },
        .{ .binding = 1, .texture_view_handle = glyph_view },
        .{ .binding = 2, .texture_view_handle = icon_view },
        .{ .binding = 3, .sampler_handle = sampler },
    });
}

fn createUiPipeline(
    gctx: *zgpu.GraphicsContext,
    layout: zgpu.PipelineLayoutHandle,
    alpha_mode: core_surface.AlphaMode,
) zgpu.RenderPipelineHandle {
    const shader = zgpu.createWgslShaderModule(gctx.device, wgsl_ui_quad, "z3d_ui_quad");
    defer shader.release();

    const attrs = [_]wgpu.VertexAttribute{
        .{ .format = .float32x4, .offset = @offsetOf(ui_draw.UiQuad, "rect"), .shader_location = 0 },
        .{ .format = .float32x4, .offset = @offsetOf(ui_draw.UiQuad, "uv_rect"), .shader_location = 1 },
        .{ .format = .float32x4, .offset = @offsetOf(ui_draw.UiQuad, "color"), .shader_location = 2 },
        .{ .format = .float32x4, .offset = @offsetOf(ui_draw.UiQuad, "border_color"), .shader_location = 3 },
        .{ .format = .float32x4, .offset = @offsetOf(ui_draw.UiQuad, "radii"), .shader_location = 4 },
        .{ .format = .float32x4, .offset = @offsetOf(ui_draw.UiQuad, "clip_rect"), .shader_location = 5 },
        .{ .format = .float32x4, .offset = @offsetOf(ui_draw.UiQuad, "params"), .shader_location = 6 },
        .{ .format = .float32x4, .offset = @offsetOf(ui_draw.UiQuad, "clip_radii"), .shader_location = 7 },
    };
    const buffers = [_]wgpu.VertexBufferLayout{.{
        .array_stride = @sizeOf(ui_draw.UiQuad),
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
