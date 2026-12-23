const std = @import("std");
const zgpu = @import("zgpu");
const wgpu = zgpu.wgpu;
const device_mod = @import("../gpu/device.zig");
const shader_mod = @import("../gpu/shader.zig");
const particles_mod = @import("../scene/particles.zig");
const uniforms = @import("uniforms.zig");

pub const wgsl_common = @embedFile("../shaders/common.wgsl");
pub const wgsl_mmd_toon = @embedFile("../shaders/mmd_toon.wgsl");
pub const wgsl_mmd_edge = @embedFile("../shaders/mmd_edge.wgsl");
pub const wgsl_pbr = @embedFile("../shaders/pbr.wgsl");
pub const wgsl_shadow = @embedFile("../shaders/shadow.wgsl");
pub const wgsl_post = @embedFile("../shaders/post.wgsl");
pub const wgsl_skin_morph = @embedFile("../shaders/skin_morph.wgsl");
pub const wgsl_light_cull = @embedFile("../shaders/light_cull.wgsl");
pub const wgsl_skybox = @embedFile("../shaders/skybox.wgsl");
pub const wgsl_particle = @embedFile("../shaders/particle.wgsl");
pub const wgsl_kawase_blur = @embedFile("../shaders/kawase_blur.wgsl");

const common_includes = [_]shader_mod.IncludeEntry{
    .{ .name = "common.wgsl", .source = wgsl_common },
};

const post_prefix_msaa = "@group(0) @binding(4) var depth_tex: texture_depth_multisampled_2d;";
const post_prefix_single = "@group(0) @binding(4) var depth_tex: texture_depth_2d;";

pub const BlendKind = enum {
    none,
    straight,
    premultiplied,
};

pub const MeshPipelineOptions = struct {
    cull_mode: wgpu.CullMode,
    blend_kind: BlendKind,
    depth_write: bool,
    msaa_samples: u32,
};

pub const CustomShaderOptions = struct {
    wgsl_source: []const u8,
    cull_mode: wgpu.CullMode = .back,
    blend_kind: BlendKind = .none,
    depth_write: bool = true,
};

pub const PipelineLayouts = struct {
    mesh: zgpu.PipelineLayoutHandle,
    shadow_opaque: zgpu.PipelineLayoutHandle,
    shadow_mask: zgpu.PipelineLayoutHandle,
    frame_only: zgpu.PipelineLayoutHandle,
    blur: zgpu.PipelineLayoutHandle,
    post: zgpu.PipelineLayoutHandle,
    skin: zgpu.PipelineLayoutHandle,
    light_cull: zgpu.PipelineLayoutHandle,
};

/// Owns all compiled 3D compute and render pipelines. Each WGSL module is compiled once.
pub const PipelineSet = struct {
    pipe_skin_morph: zgpu.ComputePipelineHandle,
    pipe_light_cull: zgpu.ComputePipelineHandle,
    pipe_shadow_opaque: zgpu.RenderPipelineHandle,
    pipe_shadow_mask: zgpu.RenderPipelineHandle,
    pipe_skybox: zgpu.RenderPipelineHandle,
    pipe_particle_alpha: zgpu.RenderPipelineHandle,
    pipe_particle_additive: zgpu.RenderPipelineHandle,
    pipe_blur: zgpu.RenderPipelineHandle,
    pipe_post: zgpu.RenderPipelineHandle,

    pipe_mmd_opaque_cull: zgpu.RenderPipelineHandle,
    pipe_mmd_opaque_double: zgpu.RenderPipelineHandle,
    pipe_mmd_blend_straight: zgpu.RenderPipelineHandle,
    pipe_mmd_blend_premul: zgpu.RenderPipelineHandle,
    pipe_mmd_edge_straight: zgpu.RenderPipelineHandle,
    pipe_mmd_edge_premul: zgpu.RenderPipelineHandle,

    pipe_pbr_opaque_cull: zgpu.RenderPipelineHandle,
    pipe_pbr_opaque_double: zgpu.RenderPipelineHandle,
    pipe_pbr_blend_straight: zgpu.RenderPipelineHandle,
    pipe_pbr_blend_premul: zgpu.RenderPipelineHandle,

    pub fn init(
        gpa: std.mem.Allocator,
        gctx: *zgpu.GraphicsContext,
        layouts: PipelineLayouts,
        msaa_samples: u32,
    ) !PipelineSet {
        const pipe_skin_morph = createSkinComputePipeline(gctx, layouts.skin);
        errdefer gctx.releaseResource(pipe_skin_morph);

        const pipe_light_cull = try createLightCullPipeline(gpa, gctx, layouts.light_cull);
        errdefer gctx.releaseResource(pipe_light_cull);

        const shadow_mod = try compileShader(gpa, gctx.device, wgsl_shadow, &.{}, "z3d_shadow");
        defer shadow_mod.release();
        const pipe_shadow_opaque = createShadowOpaquePipeline(gctx, layouts.shadow_opaque, shadow_mod);
        errdefer gctx.releaseResource(pipe_shadow_opaque);
        const pipe_shadow_mask = createShadowMaskPipeline(gctx, layouts.shadow_mask, shadow_mod);
        errdefer gctx.releaseResource(pipe_shadow_mask);

        const pipe_skybox = try createSkyboxPipeline(gpa, gctx, layouts.frame_only, msaa_samples);
        errdefer gctx.releaseResource(pipe_skybox);

        const particle_mod = try compileShader(gpa, gctx.device, wgsl_particle, &.{}, "z3d_particle");
        defer particle_mod.release();
        const pipe_particle_alpha = createParticlePipelineFromModule(
            gctx,
            layouts.frame_only,
            particle_mod,
            false,
            msaa_samples,
        );
        errdefer gctx.releaseResource(pipe_particle_alpha);
        const pipe_particle_additive = createParticlePipelineFromModule(
            gctx,
            layouts.frame_only,
            particle_mod,
            true,
            msaa_samples,
        );
        errdefer gctx.releaseResource(pipe_particle_additive);

        const pipe_blur = createBlurPipeline(gctx, layouts.blur);
        errdefer gctx.releaseResource(pipe_blur);

        const pipe_post = try createPostPipeline(gpa, gctx, layouts.post, msaa_samples);
        errdefer gctx.releaseResource(pipe_post);

        const mmd_mod = try compileShader(gpa, gctx.device, wgsl_mmd_toon, &.{}, "z3d_mmd_toon");
        defer mmd_mod.release();
        const pipe_mmd_opaque_cull = createMeshPipelineFromModule(gctx, layouts.mesh, mmd_mod, .{
            .cull_mode = .back,
            .blend_kind = .none,
            .depth_write = true,
            .msaa_samples = msaa_samples,
        });
        errdefer gctx.releaseResource(pipe_mmd_opaque_cull);
        const pipe_mmd_opaque_double = createMeshPipelineFromModule(gctx, layouts.mesh, mmd_mod, .{
            .cull_mode = .none,
            .blend_kind = .none,
            .depth_write = true,
            .msaa_samples = msaa_samples,
        });
        errdefer gctx.releaseResource(pipe_mmd_opaque_double);
        const pipe_mmd_blend_straight = createMeshPipelineFromModule(gctx, layouts.mesh, mmd_mod, .{
            .cull_mode = .none,
            .blend_kind = .straight,
            .depth_write = false,
            .msaa_samples = msaa_samples,
        });
        errdefer gctx.releaseResource(pipe_mmd_blend_straight);
        const pipe_mmd_blend_premul = createMeshPipelineFromModule(gctx, layouts.mesh, mmd_mod, .{
            .cull_mode = .none,
            .blend_kind = .premultiplied,
            .depth_write = false,
            .msaa_samples = msaa_samples,
        });
        errdefer gctx.releaseResource(pipe_mmd_blend_premul);

        const edge_mod = try compileShader(gpa, gctx.device, wgsl_mmd_edge, &.{}, "z3d_mmd_edge");
        defer edge_mod.release();
        const pipe_mmd_edge_straight = createMeshPipelineFromModule(gctx, layouts.mesh, edge_mod, .{
            .cull_mode = .front,
            .blend_kind = .straight,
            .depth_write = true,
            .msaa_samples = msaa_samples,
        });
        errdefer gctx.releaseResource(pipe_mmd_edge_straight);
        const pipe_mmd_edge_premul = createMeshPipelineFromModule(gctx, layouts.mesh, edge_mod, .{
            .cull_mode = .front,
            .blend_kind = .premultiplied,
            .depth_write = true,
            .msaa_samples = msaa_samples,
        });
        errdefer gctx.releaseResource(pipe_mmd_edge_premul);

        const pbr_mod = try compileShader(gpa, gctx.device, wgsl_pbr, &.{}, "z3d_pbr");
        defer pbr_mod.release();
        const pipe_pbr_opaque_cull = createMeshPipelineFromModule(gctx, layouts.mesh, pbr_mod, .{
            .cull_mode = .back,
            .blend_kind = .none,
            .depth_write = true,
            .msaa_samples = msaa_samples,
        });
        errdefer gctx.releaseResource(pipe_pbr_opaque_cull);
        const pipe_pbr_opaque_double = createMeshPipelineFromModule(gctx, layouts.mesh, pbr_mod, .{
            .cull_mode = .none,
            .blend_kind = .none,
            .depth_write = true,
            .msaa_samples = msaa_samples,
        });
        errdefer gctx.releaseResource(pipe_pbr_opaque_double);
        const pipe_pbr_blend_straight = createMeshPipelineFromModule(gctx, layouts.mesh, pbr_mod, .{
            .cull_mode = .none,
            .blend_kind = .straight,
            .depth_write = false,
            .msaa_samples = msaa_samples,
        });
        errdefer gctx.releaseResource(pipe_pbr_blend_straight);
        const pipe_pbr_blend_premul = createMeshPipelineFromModule(gctx, layouts.mesh, pbr_mod, .{
            .cull_mode = .none,
            .blend_kind = .premultiplied,
            .depth_write = false,
            .msaa_samples = msaa_samples,
        });

        return .{
            .pipe_skin_morph = pipe_skin_morph,
            .pipe_light_cull = pipe_light_cull,
            .pipe_shadow_opaque = pipe_shadow_opaque,
            .pipe_shadow_mask = pipe_shadow_mask,
            .pipe_skybox = pipe_skybox,
            .pipe_particle_alpha = pipe_particle_alpha,
            .pipe_particle_additive = pipe_particle_additive,
            .pipe_blur = pipe_blur,
            .pipe_post = pipe_post,
            .pipe_mmd_opaque_cull = pipe_mmd_opaque_cull,
            .pipe_mmd_opaque_double = pipe_mmd_opaque_double,
            .pipe_mmd_blend_straight = pipe_mmd_blend_straight,
            .pipe_mmd_blend_premul = pipe_mmd_blend_premul,
            .pipe_mmd_edge_straight = pipe_mmd_edge_straight,
            .pipe_mmd_edge_premul = pipe_mmd_edge_premul,
            .pipe_pbr_opaque_cull = pipe_pbr_opaque_cull,
            .pipe_pbr_opaque_double = pipe_pbr_opaque_double,
            .pipe_pbr_blend_straight = pipe_pbr_blend_straight,
            .pipe_pbr_blend_premul = pipe_pbr_blend_premul,
        };
    }

    pub fn deinit(self: *PipelineSet, gctx: *zgpu.GraphicsContext) void {
        gctx.releaseResource(self.pipe_pbr_blend_premul);
        gctx.releaseResource(self.pipe_pbr_blend_straight);
        gctx.releaseResource(self.pipe_pbr_opaque_double);
        gctx.releaseResource(self.pipe_pbr_opaque_cull);
        gctx.releaseResource(self.pipe_mmd_edge_premul);
        gctx.releaseResource(self.pipe_mmd_edge_straight);
        gctx.releaseResource(self.pipe_mmd_blend_premul);
        gctx.releaseResource(self.pipe_mmd_blend_straight);
        gctx.releaseResource(self.pipe_mmd_opaque_double);
        gctx.releaseResource(self.pipe_mmd_opaque_cull);
        gctx.releaseResource(self.pipe_post);
        gctx.releaseResource(self.pipe_blur);
        gctx.releaseResource(self.pipe_particle_additive);
        gctx.releaseResource(self.pipe_particle_alpha);
        gctx.releaseResource(self.pipe_skybox);
        gctx.releaseResource(self.pipe_shadow_mask);
        gctx.releaseResource(self.pipe_shadow_opaque);
        gctx.releaseResource(self.pipe_light_cull);
        gctx.releaseResource(self.pipe_skin_morph);
        self.* = undefined;
    }
};

pub fn compose3dShader(
    gpa: std.mem.Allocator,
    source: []const u8,
    prefixes: []const []const u8,
) ![:0]u8 {
    return shader_mod.compose(gpa, source, &common_includes, prefixes);
}

pub fn createCustomMeshPipeline(
    gpa: std.mem.Allocator,
    gctx: *zgpu.GraphicsContext,
    layout: zgpu.PipelineLayoutHandle,
    options: CustomShaderOptions,
    msaa_samples: u32,
) !zgpu.RenderPipelineHandle {
    const shader = try compileShader(gpa, gctx.device, options.wgsl_source, &.{}, "z3d_custom");
    defer shader.release();
    return createMeshPipelineFromModule(gctx, layout, shader, .{
        .cull_mode = options.cull_mode,
        .blend_kind = options.blend_kind,
        .depth_write = options.depth_write,
        .msaa_samples = msaa_samples,
    });
}

fn compileShader(
    gpa: std.mem.Allocator,
    wgpu_device: wgpu.Device,
    source: []const u8,
    prefixes: []const []const u8,
    label: [*:0]const u8,
) !wgpu.ShaderModule {
    const composed = try compose3dShader(gpa, source, prefixes);
    defer gpa.free(composed);
    return zgpu.createWgslShaderModule(wgpu_device, composed, label);
}

fn createSkinComputePipeline(
    gctx: *zgpu.GraphicsContext,
    layout: zgpu.PipelineLayoutHandle,
) zgpu.ComputePipelineHandle {
    const shader = zgpu.createWgslShaderModule(gctx.device, wgsl_skin_morph, "z3d_skin_morph");
    defer shader.release();
    return gctx.createComputePipeline(layout, .{
        .compute = .{ .module = shader, .entry_point = wgpu.StringView.fromSlice("cs_main") },
    });
}

fn createLightCullPipeline(
    gpa: std.mem.Allocator,
    gctx: *zgpu.GraphicsContext,
    layout: zgpu.PipelineLayoutHandle,
) !zgpu.ComputePipelineHandle {
    const shader = try compileShader(gpa, gctx.device, wgsl_light_cull, &.{}, "z3d_light_cull");
    defer shader.release();
    return gctx.createComputePipeline(layout, .{
        .compute = .{ .module = shader, .entry_point = wgpu.StringView.fromSlice("cs_main") },
    });
}

fn createBlurPipeline(
    gctx: *zgpu.GraphicsContext,
    layout: zgpu.PipelineLayoutHandle,
) zgpu.RenderPipelineHandle {
    const shader = zgpu.createWgslShaderModule(gctx.device, wgsl_kawase_blur, "z3d_kawase_blur");
    defer shader.release();

    const color_targets = [_]wgpu.ColorTargetState{.{
        .format = device_mod.RenderTarget.hdr_format,
        .blend = null,
    }};
    return gctx.createRenderPipeline(layout, .{
        .vertex = .{ .module = shader, .entry_point = wgpu.StringView.fromSlice("vs_main") },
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

fn createPostPipeline(
    gpa: std.mem.Allocator,
    gctx: *zgpu.GraphicsContext,
    layout: zgpu.PipelineLayoutHandle,
    msaa_samples: u32,
) !zgpu.RenderPipelineHandle {
    const depth_prefix: []const u8 = if (msaa_samples > 1)
        post_prefix_msaa
    else
        post_prefix_single;
    const shader = try compileShader(
        gpa,
        gctx.device,
        wgsl_post,
        &.{depth_prefix},
        "z3d_post",
    );
    defer shader.release();

    const color_targets = [_]wgpu.ColorTargetState{.{
        .format = device_mod.Device.swapchainFormat(),
        .blend = null,
    }};
    return gctx.createRenderPipeline(layout, .{
        .vertex = .{ .module = shader, .entry_point = wgpu.StringView.fromSlice("vs_main") },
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

fn createSkyboxPipeline(
    gpa: std.mem.Allocator,
    gctx: *zgpu.GraphicsContext,
    layout: zgpu.PipelineLayoutHandle,
    msaa_samples: u32,
) !zgpu.RenderPipelineHandle {
    const shader = try compileShader(gpa, gctx.device, wgsl_skybox, &.{}, "z3d_skybox");
    defer shader.release();

    const color_targets = [_]wgpu.ColorTargetState{.{
        .format = device_mod.RenderTarget.hdr_format,
        .blend = null,
    }};
    return gctx.createRenderPipeline(layout, .{
        .vertex = .{ .module = shader, .entry_point = wgpu.StringView.fromSlice("vs_main") },
        .primitive = .{ .topology = .triangle_list, .front_face = .ccw, .cull_mode = .none },
        .depth_stencil = &.{
            .format = device_mod.RenderTarget.depth_format,
            .depth_write_enabled = .false,
            .depth_compare = .less_equal,
        },
        .multisample = .{ .count = msaa_samples },
        .fragment = &.{
            .module = shader,
            .entry_point = wgpu.StringView.fromSlice("fs_main"),
            .target_count = color_targets.len,
            .targets = &color_targets,
        },
    });
}

fn createParticlePipelineFromModule(
    gctx: *zgpu.GraphicsContext,
    layout: zgpu.PipelineLayoutHandle,
    shader: wgpu.ShaderModule,
    additive: bool,
    msaa_samples: u32,
) zgpu.RenderPipelineHandle {
    const attrs = [_]wgpu.VertexAttribute{
        .{
            .format = .float32x4,
            .offset = @offsetOf(particles_mod.GpuParticle, "pos_size"),
            .shader_location = 0,
        },
        .{
            .format = .float32x4,
            .offset = @offsetOf(particles_mod.GpuParticle, "color"),
            .shader_location = 1,
        },
        .{
            .format = .float32x4,
            .offset = @offsetOf(particles_mod.GpuParticle, "params"),
            .shader_location = 2,
        },
    };
    const buffers = [_]wgpu.VertexBufferLayout{.{
        .array_stride = @sizeOf(particles_mod.GpuParticle),
        .step_mode = .instance,
        .attribute_count = attrs.len,
        .attributes = &attrs,
    }};
    const blend_state: wgpu.BlendState = .{
        .color = .{
            .operation = .add,
            .src_factor = .one,
            .dst_factor = if (additive) .one else .one_minus_src_alpha,
        },
        .alpha = .{
            .operation = .add,
            .src_factor = .one,
            .dst_factor = .one_minus_src_alpha,
        },
    };
    const color_targets = [_]wgpu.ColorTargetState{.{
        .format = device_mod.RenderTarget.hdr_format,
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
        .depth_stencil = &.{
            .format = device_mod.RenderTarget.depth_format,
            .depth_write_enabled = .false,
            .depth_compare = .less,
        },
        .multisample = .{ .count = msaa_samples },
        .fragment = &.{
            .module = shader,
            .entry_point = wgpu.StringView.fromSlice("fs_main"),
            .target_count = color_targets.len,
            .targets = &color_targets,
        },
    });
}

fn createShadowOpaquePipeline(
    gctx: *zgpu.GraphicsContext,
    layout: zgpu.PipelineLayoutHandle,
    shader: wgpu.ShaderModule,
) zgpu.RenderPipelineHandle {
    const vertex_buffers = skinnedInstanceVertexBuffers();
    return gctx.createRenderPipeline(layout, .{
        .vertex = .{
            .module = shader,
            .entry_point = wgpu.StringView.fromSlice("vs_main"),
            .buffer_count = vertex_buffers.len,
            .buffers = &vertex_buffers,
        },
        .primitive = .{ .topology = .triangle_list, .front_face = .ccw, .cull_mode = .back },
        .depth_stencil = &.{
            .format = device_mod.RenderTarget.depth_format,
            .depth_write_enabled = .true,
            .depth_compare = .less,
            .depth_bias = 2,
            .depth_bias_slope_scale = 2.0,
        },
        .multisample = .{ .count = 1 },
        .fragment = null,
    });
}

fn createShadowMaskPipeline(
    gctx: *zgpu.GraphicsContext,
    layout: zgpu.PipelineLayoutHandle,
    shader: wgpu.ShaderModule,
) zgpu.RenderPipelineHandle {
    const vertex_buffers = skinnedInstanceVertexBuffers();
    return gctx.createRenderPipeline(layout, .{
        .vertex = .{
            .module = shader,
            .entry_point = wgpu.StringView.fromSlice("vs_mask"),
            .buffer_count = vertex_buffers.len,
            .buffers = &vertex_buffers,
        },
        .primitive = .{ .topology = .triangle_list, .front_face = .ccw, .cull_mode = .none },
        .depth_stencil = &.{
            .format = device_mod.RenderTarget.depth_format,
            .depth_write_enabled = .true,
            .depth_compare = .less,
            .depth_bias = 2,
            .depth_bias_slope_scale = 2.0,
        },
        .multisample = .{ .count = 1 },
        .fragment = &.{
            .module = shader,
            .entry_point = wgpu.StringView.fromSlice("fs_mask"),
            .target_count = 0,
            .targets = null,
        },
    });
}

fn createMeshPipelineFromModule(
    gctx: *zgpu.GraphicsContext,
    layout: zgpu.PipelineLayoutHandle,
    shader: wgpu.ShaderModule,
    options: MeshPipelineOptions,
) zgpu.RenderPipelineHandle {
    const vertex_buffers = skinnedInstanceVertexBuffers();
    const straight_blend = straightBlend();
    const premul_blend = premulBlend();
    const blend_ptr: ?*const wgpu.BlendState = switch (options.blend_kind) {
        .none => null,
        .straight => &straight_blend,
        .premultiplied => &premul_blend,
    };
    const color_targets = [_]wgpu.ColorTargetState{.{
        .format = device_mod.RenderTarget.hdr_format,
        .blend = blend_ptr,
    }};

    return gctx.createRenderPipeline(layout, .{
        .vertex = .{
            .module = shader,
            .entry_point = wgpu.StringView.fromSlice("vs_main"),
            .buffer_count = vertex_buffers.len,
            .buffers = &vertex_buffers,
        },
        .primitive = .{
            .topology = .triangle_list,
            .front_face = .ccw,
            .cull_mode = options.cull_mode,
        },
        .depth_stencil = &.{
            .format = device_mod.RenderTarget.depth_format,
            .depth_write_enabled = wgpu.OptionalBool.fromBool(options.depth_write),
            .depth_compare = .less,
        },
        .multisample = .{ .count = options.msaa_samples },
        .fragment = &.{
            .module = shader,
            .entry_point = wgpu.StringView.fromSlice("fs_main"),
            .target_count = color_targets.len,
            .targets = &color_targets,
        },
    });
}

const skinned_vertex_attrs = [_]wgpu.VertexAttribute{
    .{
        .format = .float32x3,
        .offset = @offsetOf(uniforms.SkinnedVertex, "position"),
        .shader_location = 0,
    },
    .{
        .format = .float32x3,
        .offset = @offsetOf(uniforms.SkinnedVertex, "normal"),
        .shader_location = 1,
    },
    .{
        .format = .float32x2,
        .offset = @offsetOf(uniforms.SkinnedVertex, "uv"),
        .shader_location = 2,
    },
    .{
        .format = .float32,
        .offset = @offsetOf(uniforms.SkinnedVertex, "edge_scale"),
        .shader_location = 3,
    },
    .{
        .format = .float32x4,
        .offset = @offsetOf(uniforms.SkinnedVertex, "tangent"),
        .shader_location = 8,
    },
};

const instance_matrix_attrs = [_]wgpu.VertexAttribute{
    .{ .format = .float32x4, .offset = 0, .shader_location = 4 },
    .{ .format = .float32x4, .offset = 16, .shader_location = 5 },
    .{ .format = .float32x4, .offset = 32, .shader_location = 6 },
    .{ .format = .float32x4, .offset = 48, .shader_location = 7 },
};

fn skinnedInstanceVertexBuffers() [2]wgpu.VertexBufferLayout {
    return .{
        .{
            .array_stride = @sizeOf(uniforms.SkinnedVertex),
            .step_mode = .vertex,
            .attribute_count = skinned_vertex_attrs.len,
            .attributes = &skinned_vertex_attrs,
        },
        .{
            .array_stride = @sizeOf([16]f32),
            .step_mode = .instance,
            .attribute_count = instance_matrix_attrs.len,
            .attributes = &instance_matrix_attrs,
        },
    };
}

fn straightBlend() wgpu.BlendState {
    return .{
        .color = .{
            .operation = .add,
            .src_factor = .src_alpha,
            .dst_factor = .one_minus_src_alpha,
        },
        .alpha = .{
            .operation = .add,
            .src_factor = .one,
            .dst_factor = .one_minus_src_alpha,
        },
    };
}

fn premulBlend() wgpu.BlendState {
    return .{
        .color = .{
            .operation = .add,
            .src_factor = .one,
            .dst_factor = .one_minus_src_alpha,
        },
        .alpha = .{
            .operation = .add,
            .src_factor = .one,
            .dst_factor = .one_minus_src_alpha,
        },
    };
}

test "all 3d shaders compose cleanly with common.wgsl and post prefixes" {
    const gpa = std.testing.allocator;

    const included_shaders = [_][]const u8{
        wgsl_light_cull,
        wgsl_shadow,
        wgsl_pbr,
        wgsl_mmd_toon,
        wgsl_mmd_edge,
        wgsl_skybox,
        wgsl_particle,
    };
    for (included_shaders) |src| {
        const composed = try compose3dShader(gpa, src, &.{});
        defer gpa.free(composed);
        try std.testing.expect(std.mem.indexOf(u8, composed, "struct FrameUniforms") != null);
        try std.testing.expect(std.mem.indexOf(u8, composed, "// #include") == null);
    }

    const post_msaa = try compose3dShader(gpa, wgsl_post, &.{post_prefix_msaa});
    defer gpa.free(post_msaa);
    try std.testing.expect(std.mem.indexOf(u8, post_msaa, "texture_depth_multisampled_2d") != null);
    try std.testing.expect(std.mem.indexOf(u8, post_msaa, "fn agxToneMap") != null);

    const post_single = try compose3dShader(gpa, wgsl_post, &.{post_prefix_single});
    defer gpa.free(post_single);
    try std.testing.expect(std.mem.indexOf(u8, post_single, "texture_depth_2d;") != null);
}
