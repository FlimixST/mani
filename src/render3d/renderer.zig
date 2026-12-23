const std = @import("std");
const zgpu = @import("zgpu");
const wgpu = zgpu.wgpu;
const zmath = @import("zmath");
const asset = @import("../core/asset.zig");
const surface_mod = @import("../core/surface.zig");
const device_mod = @import("../gpu/device.zig");
const buffer_mod = @import("../gpu/buffer.zig");
const frustum_mod = @import("../scene/frustum.zig");
const particles_mod = @import("../scene/particles.zig");
const world_mod = @import("../scene/world.zig");
const ibl_mod = @import("ibl.zig");
const model_store_mod = @import("model_store.zig");
const pipelines_mod = @import("pipelines.zig");
const uniforms = @import("uniforms.zig");

const shadow_map_size = uniforms.shadow_map_size;
const shadow_cascade_count = uniforms.shadow_cascade_count;
const max_gpu_instances: u32 = 65536;

pub const TransparentDraw = struct {
    model_id: world_mod.ModelId,
    submesh_index: u32,
    first_instance: u32,
    instance_count: u32,
    sort_dist_sq: f32,
};

const PendingInstance = struct {
    model_id: world_mod.ModelId,
    culled: bool,
    matrix: [16]f32,
    world_center: [3]f32,
};

const DrawItem = struct {
    model_id: world_mod.ModelId,
    first_instance: u32,
    visible_count: u32,
    total_count: u32,
};

const BlurTarget = struct {
    texture: zgpu.TextureHandle = .{},
    view: zgpu.TextureViewHandle = .{},
    width_px: u32 = 0,
    height_px: u32 = 0,

    fn init(gctx: *zgpu.GraphicsContext, width_px: u32, height_px: u32) BlurTarget {
        const tex = gctx.createTexture(.{
            .usage = .{ .render_attachment = true, .texture_binding = true },
            .dimension = .tdim_2d,
            .size = .{
                .width = width_px,
                .height = height_px,
                .depth_or_array_layers = 1,
            },
            .format = device_mod.RenderTarget.hdr_format,
            .mip_level_count = 1,
            .sample_count = 1,
        });
        const view = gctx.createTextureView(tex, .{
            .format = device_mod.RenderTarget.hdr_format,
            .dimension = .tvdim_2d,
            .mip_level_count = 1,
            .array_layer_count = 1,
        });
        return .{
            .texture = tex,
            .view = view,
            .width_px = width_px,
            .height_px = height_px,
        };
    }

    fn deinit(self: *BlurTarget, gctx: *zgpu.GraphicsContext) void {
        gctx.releaseResource(self.view);
        gctx.releaseResource(self.texture);
        self.* = .{};
    }
};

/// 3D scene renderer coordinating skinning, CSM shadows, clustered lighting, PBR/MMD shading,
/// sorted transparency, particles, Dual Kawase blur/bloom, and post-processing.
pub const Renderer = struct {
    gpa: std.mem.Allocator,
    device: *device_mod.Device,
    render_target: *device_mod.RenderTarget,
    msaa_samples: u8,

    sampler: zgpu.SamplerHandle,
    clamp_sampler: zgpu.SamplerHandle,
    shadow_sampler: zgpu.SamplerHandle,

    models: model_store_mod.ModelStore,
    ibl: ibl_mod.IblBaker,

    shadow_tex: zgpu.TextureHandle,
    shadow_view: zgpu.TextureViewHandle,
    shadow_layer_views: [shadow_cascade_count]zgpu.TextureViewHandle,

    blur_half: BlurTarget = .{},
    blur_quarter: BlurTarget = .{},
    bloom_half: BlurTarget = .{},
    bloom_quarter: BlurTarget = .{},
    blur_from_scene_bg: zgpu.BindGroupHandle = .{},
    blur_from_half_bg: zgpu.BindGroupHandle = .{},
    blur_from_quarter_bg: zgpu.BindGroupHandle = .{},
    bloom_from_half_bg: zgpu.BindGroupHandle = .{},
    bloom_from_quarter_bg: zgpu.BindGroupHandle = .{},
    blur_generation: u64 = 0,

    frame_bgl: zgpu.BindGroupLayoutHandle,
    shadow_frame_bgl: zgpu.BindGroupLayoutHandle,
    blur_bgl: zgpu.BindGroupLayoutHandle,
    post_bgl: zgpu.BindGroupLayoutHandle,
    material_bgl: zgpu.BindGroupLayoutHandle,
    skin_bgl: zgpu.BindGroupLayoutHandle,
    light_cull_bgl: zgpu.BindGroupLayoutHandle,

    frame_bg: zgpu.BindGroupHandle,
    shadow_frame_bg: zgpu.BindGroupHandle,
    post_bg: zgpu.BindGroupHandle,
    light_cull_bg: zgpu.BindGroupHandle,
    post_bg_generation: u64 = 0,

    layouts: pipelines_mod.PipelineLayouts,
    pipelines: pipelines_mod.PipelineSet,

    instance_buffer: buffer_mod.DynamicBuffer([16]f32),
    particle_buffer: buffer_mod.DynamicBuffer(particles_mod.GpuParticle),
    lights_buffer: zgpu.BufferHandle,
    cluster_ranges_buffer: zgpu.BufferHandle,
    cluster_indices_buffer: zgpu.BufferHandle,

    pending_instances: std.ArrayList(PendingInstance) = .empty,
    instance_scratch: std.ArrayList([16]f32) = .empty,
    draw_items: std.ArrayList(DrawItem) = .empty,
    transparent_draws: std.ArrayList(TransparentDraw) = .empty,
    custom_shaders: std.ArrayList(zgpu.RenderPipelineHandle) = .empty,

    shadows_enabled: bool = true,
    last_has_blur: bool = false,
    last_has_bloom: bool = false,

    pub fn init(
        gpa: std.mem.Allocator,
        device: *device_mod.Device,
        render_target: *device_mod.RenderTarget,
    ) !*Renderer {
        const gctx = device.gctx;

        const sampler = gctx.createSampler(.{
            .address_mode_u = .repeat,
            .address_mode_v = .repeat,
            .mag_filter = .linear,
            .min_filter = .linear,
            .mipmap_filter = .linear,
            .max_anisotropy = 8,
        });
        errdefer gctx.releaseResource(sampler);

        const clamp_sampler = gctx.createSampler(.{
            .address_mode_u = .clamp_to_edge,
            .address_mode_v = .clamp_to_edge,
            .mag_filter = .linear,
            .min_filter = .linear,
            .mipmap_filter = .linear,
        });
        errdefer gctx.releaseResource(clamp_sampler);

        const shadow_sampler = gctx.createSampler(.{
            .address_mode_u = .clamp_to_edge,
            .address_mode_v = .clamp_to_edge,
            .mag_filter = .linear,
            .min_filter = .linear,
            .compare = .less,
        });
        errdefer gctx.releaseResource(shadow_sampler);

        const skin_bgl = gctx.createBindGroupLayout(&.{
            zgpu.bufferEntry(0, .{ .compute = true }, .uniform, false, 0),
            zgpu.bufferEntry(1, .{ .compute = true }, .read_only_storage, false, 0),
            zgpu.bufferEntry(2, .{ .compute = true }, .read_only_storage, false, 0),
            zgpu.bufferEntry(3, .{ .compute = true }, .read_only_storage, false, 0),
            zgpu.bufferEntry(4, .{ .compute = true }, .read_only_storage, false, 0),
            zgpu.bufferEntry(5, .{ .compute = true }, .read_only_storage, false, 0),
            zgpu.bufferEntry(6, .{ .compute = true }, .storage, false, 0),
            zgpu.bufferEntry(7, .{ .compute = true }, .read_only_storage, false, 0),
        });
        errdefer gctx.releaseResource(skin_bgl);

        const material_bgl = gctx.createBindGroupLayout(&.{
            zgpu.bufferEntry(0, .{ .vertex = true, .fragment = true }, .uniform, false, 0),
            zgpu.textureEntry(1, .{ .fragment = true }, .float, .tvdim_2d, false),
            zgpu.textureEntry(2, .{ .fragment = true }, .float, .tvdim_2d, false),
            zgpu.textureEntry(3, .{ .fragment = true }, .float, .tvdim_2d, false),
            zgpu.textureEntry(4, .{ .fragment = true }, .float, .tvdim_2d, false),
            zgpu.samplerEntry(5, .{ .fragment = true }, .filtering),
        });
        errdefer gctx.releaseResource(material_bgl);

        var models = try model_store_mod.ModelStore.init(gpa, gctx, sampler, skin_bgl, material_bgl);
        errdefer models.deinit();

        var ibl = ibl_mod.IblBaker.init(gctx);
        errdefer ibl.deinit(gctx);

        const shadow_tex = gctx.createTexture(.{
            .usage = .{ .render_attachment = true, .texture_binding = true },
            .dimension = .tdim_2d,
            .size = .{
                .width = shadow_map_size,
                .height = shadow_map_size,
                .depth_or_array_layers = shadow_cascade_count,
            },
            .format = device_mod.RenderTarget.depth_format,
            .mip_level_count = 1,
            .sample_count = 1,
        });
        errdefer gctx.releaseResource(shadow_tex);

        const shadow_view = gctx.createTextureView(shadow_tex, .{
            .dimension = .tvdim_2d_array,
            .base_array_layer = 0,
            .array_layer_count = shadow_cascade_count,
        });
        errdefer gctx.releaseResource(shadow_view);

        var shadow_layer_views: [shadow_cascade_count]zgpu.TextureViewHandle = undefined;
        var built_shadow_views: usize = 0;
        errdefer for (0..built_shadow_views) |c| {
            gctx.releaseResource(shadow_layer_views[c]);
        };
        for (0..shadow_cascade_count) |c| {
            shadow_layer_views[c] = gctx.createTextureView(shadow_tex, .{
                .dimension = .tvdim_2d,
                .base_array_layer = @intCast(c),
                .array_layer_count = 1,
            });
            built_shadow_views = c + 1;
        }

        const lights_buf_size: usize = world_mod.max_scene_lights * @sizeOf(uniforms.GpuLight);
        const cluster_ranges_size: usize = uniforms.cluster_count * @sizeOf(uniforms.ClusterRange);
        const cluster_indices_size: usize =
            uniforms.cluster_count * uniforms.max_lights_per_cluster * @sizeOf(u32);

        const lights_buffer = gctx.createBuffer(.{
            .usage = .{ .storage = true, .copy_dst = true },
            .size = lights_buf_size,
        });
        errdefer gctx.releaseResource(lights_buffer);

        const cluster_ranges_buffer = gctx.createBuffer(.{
            .usage = .{ .storage = true, .copy_dst = true },
            .size = cluster_ranges_size,
        });
        errdefer gctx.releaseResource(cluster_ranges_buffer);

        const cluster_indices_buffer = gctx.createBuffer(.{
            .usage = .{ .storage = true },
            .size = cluster_indices_size,
        });
        errdefer gctx.releaseResource(cluster_indices_buffer);

        const frame_bgl = gctx.createBindGroupLayout(&.{
            zgpu.bufferEntry(0, .{ .vertex = true, .fragment = true }, .uniform, true, 0),
            zgpu.textureEntry(1, .{ .fragment = true }, .depth, .tvdim_2d_array, false),
            zgpu.samplerEntry(2, .{ .fragment = true }, .comparison),
            zgpu.textureEntry(3, .{ .fragment = true }, .float, .tvdim_cube, false),
            zgpu.textureEntry(4, .{ .fragment = true }, .float, .tvdim_cube, false),
            zgpu.textureEntry(5, .{ .fragment = true }, .float, .tvdim_2d, false),
            zgpu.samplerEntry(6, .{ .fragment = true }, .filtering),
            zgpu.bufferEntry(7, .{ .fragment = true }, .read_only_storage, false, 0),
            zgpu.bufferEntry(8, .{ .fragment = true }, .read_only_storage, false, 0),
            zgpu.bufferEntry(9, .{ .fragment = true }, .read_only_storage, false, 0),
            zgpu.textureEntry(10, .{ .fragment = true }, .float, .tvdim_cube, false),
        });
        errdefer gctx.releaseResource(frame_bgl);

        const light_cull_bgl = gctx.createBindGroupLayout(&.{
            zgpu.bufferEntry(0, .{ .compute = true }, .uniform, true, 0),
            zgpu.bufferEntry(1, .{ .compute = true }, .read_only_storage, false, 0),
            zgpu.bufferEntry(2, .{ .compute = true }, .storage, false, 0),
            zgpu.bufferEntry(3, .{ .compute = true }, .storage, false, 0),
        });
        errdefer gctx.releaseResource(light_cull_bgl);

        const shadow_frame_bgl = gctx.createBindGroupLayout(&.{
            zgpu.bufferEntry(0, .{ .vertex = true }, .uniform, true, 0),
        });
        errdefer gctx.releaseResource(shadow_frame_bgl);

        const blur_bgl = gctx.createBindGroupLayout(&.{
            zgpu.bufferEntry(0, .{ .fragment = true }, .uniform, true, 0),
            zgpu.textureEntry(1, .{ .fragment = true }, .float, .tvdim_2d, false),
            zgpu.samplerEntry(2, .{ .fragment = true }, .filtering),
        });
        errdefer gctx.releaseResource(blur_bgl);

        const post_bgl = gctx.createBindGroupLayout(&.{
            zgpu.bufferEntry(0, .{ .fragment = true }, .uniform, true, 0),
            zgpu.textureEntry(1, .{ .fragment = true }, .float, .tvdim_2d, false),
            zgpu.samplerEntry(2, .{ .fragment = true }, .filtering),
            zgpu.textureEntry(3, .{ .fragment = true }, .float, .tvdim_2d, false),
            zgpu.textureEntry(
                4,
                .{ .fragment = true },
                .depth,
                .tvdim_2d,
                render_target.msaa_samples > 1,
            ),
            zgpu.textureEntry(5, .{ .fragment = true }, .float, .tvdim_2d, false),
        });
        errdefer gctx.releaseResource(post_bgl);

        const frame_bg = gctx.createBindGroup(frame_bgl, &.{
            .{
                .binding = 0,
                .buffer_handle = gctx.uniforms.buffer,
                .offset = 0,
                .size = @sizeOf(uniforms.FrameUniforms),
            },
            .{ .binding = 1, .texture_view_handle = shadow_view },
            .{ .binding = 2, .sampler_handle = shadow_sampler },
            .{ .binding = 3, .texture_view_handle = ibl.irradiance_view },
            .{ .binding = 4, .texture_view_handle = ibl.prefilter_view },
            .{ .binding = 5, .texture_view_handle = ibl.brdf_lut_view },
            .{ .binding = 6, .sampler_handle = ibl.sampler },
            .{ .binding = 7, .buffer_handle = lights_buffer, .offset = 0, .size = lights_buf_size },
            .{
                .binding = 8,
                .buffer_handle = cluster_ranges_buffer,
                .offset = 0,
                .size = cluster_ranges_size,
            },
            .{
                .binding = 9,
                .buffer_handle = cluster_indices_buffer,
                .offset = 0,
                .size = cluster_indices_size,
            },
            .{ .binding = 10, .texture_view_handle = ibl.env_cube_view },
        });
        errdefer gctx.releaseResource(frame_bg);

        const light_cull_bg = gctx.createBindGroup(light_cull_bgl, &.{
            .{
                .binding = 0,
                .buffer_handle = gctx.uniforms.buffer,
                .offset = 0,
                .size = @sizeOf(uniforms.ClusterCullUniforms),
            },
            .{ .binding = 1, .buffer_handle = lights_buffer, .offset = 0, .size = lights_buf_size },
            .{
                .binding = 2,
                .buffer_handle = cluster_ranges_buffer,
                .offset = 0,
                .size = cluster_ranges_size,
            },
            .{
                .binding = 3,
                .buffer_handle = cluster_indices_buffer,
                .offset = 0,
                .size = cluster_indices_size,
            },
        });
        errdefer gctx.releaseResource(light_cull_bg);

        const shadow_frame_bg = gctx.createBindGroup(shadow_frame_bgl, &.{
            .{
                .binding = 0,
                .buffer_handle = gctx.uniforms.buffer,
                .offset = 0,
                .size = @sizeOf(uniforms.ShadowCascadeUniforms),
            },
        });
        errdefer gctx.releaseResource(shadow_frame_bg);

        const post_bg = gctx.createBindGroup(post_bgl, &.{
            .{
                .binding = 0,
                .buffer_handle = gctx.uniforms.buffer,
                .offset = 0,
                .size = @sizeOf(uniforms.PostUniforms),
            },
            .{ .binding = 1, .texture_view_handle = render_target.color_view },
            .{ .binding = 2, .sampler_handle = clamp_sampler },
            .{ .binding = 3, .texture_view_handle = models.black_tex.view },
            .{ .binding = 4, .texture_view_handle = render_target.depth_view },
            .{ .binding = 5, .texture_view_handle = models.black_tex.view },
        });
        errdefer gctx.releaseResource(post_bg);

        const layouts: pipelines_mod.PipelineLayouts = .{
            .mesh = gctx.createPipelineLayout(&.{ frame_bgl, material_bgl }),
            .shadow_opaque = gctx.createPipelineLayout(&.{shadow_frame_bgl}),
            .shadow_mask = gctx.createPipelineLayout(&.{ shadow_frame_bgl, material_bgl }),
            .frame_only = gctx.createPipelineLayout(&.{frame_bgl}),
            .blur = gctx.createPipelineLayout(&.{blur_bgl}),
            .post = gctx.createPipelineLayout(&.{post_bgl}),
            .skin = gctx.createPipelineLayout(&.{skin_bgl}),
            .light_cull = gctx.createPipelineLayout(&.{light_cull_bgl}),
        };
        errdefer {
            gctx.releaseResource(layouts.light_cull);
            gctx.releaseResource(layouts.skin);
            gctx.releaseResource(layouts.post);
            gctx.releaseResource(layouts.blur);
            gctx.releaseResource(layouts.frame_only);
            gctx.releaseResource(layouts.shadow_mask);
            gctx.releaseResource(layouts.shadow_opaque);
            gctx.releaseResource(layouts.mesh);
        }

        var pipe_set = try pipelines_mod.PipelineSet.init(
            gpa,
            gctx,
            layouts,
            render_target.msaa_samples,
        );
        errdefer pipe_set.deinit(gctx);

        var instance_buffer = buffer_mod.DynamicBuffer([16]f32).init(
            .{ .vertex = true },
            "z3d-instances",
        );
        errdefer instance_buffer.deinit(gctx);
        _ = instance_buffer.ensureCapacity(gctx, 256);

        var particle_buffer = buffer_mod.DynamicBuffer(particles_mod.GpuParticle).init(
            .{ .vertex = true },
            "z3d-particles",
        );
        errdefer particle_buffer.deinit(gctx);
        _ = particle_buffer.ensureCapacity(gctx, 256);

        const r = try gpa.create(Renderer);
        r.* = .{
            .gpa = gpa,
            .device = device,
            .render_target = render_target,
            .msaa_samples = render_target.msaa_samples,
            .sampler = sampler,
            .clamp_sampler = clamp_sampler,
            .shadow_sampler = shadow_sampler,
            .models = models,
            .ibl = ibl,
            .shadow_tex = shadow_tex,
            .shadow_view = shadow_view,
            .shadow_layer_views = shadow_layer_views,
            .frame_bgl = frame_bgl,
            .shadow_frame_bgl = shadow_frame_bgl,
            .blur_bgl = blur_bgl,
            .post_bgl = post_bgl,
            .material_bgl = material_bgl,
            .skin_bgl = skin_bgl,
            .light_cull_bgl = light_cull_bgl,
            .frame_bg = frame_bg,
            .shadow_frame_bg = shadow_frame_bg,
            .post_bg = post_bg,
            .light_cull_bg = light_cull_bg,
            .post_bg_generation = render_target.generation,
            .layouts = layouts,
            .pipelines = pipe_set,
            .instance_buffer = instance_buffer,
            .particle_buffer = particle_buffer,
            .lights_buffer = lights_buffer,
            .cluster_ranges_buffer = cluster_ranges_buffer,
            .cluster_indices_buffer = cluster_indices_buffer,
        };
        return r;
    }

    pub fn deinit(self: *Renderer) void {
        const gctx = self.device.gctx;
        for (self.custom_shaders.items) |pipe| {
            gctx.releaseResource(pipe);
        }
        self.custom_shaders.deinit(self.gpa);
        self.transparent_draws.deinit(self.gpa);
        self.draw_items.deinit(self.gpa);
        self.pending_instances.deinit(self.gpa);
        self.instance_scratch.deinit(self.gpa);

        self.particle_buffer.deinit(gctx);
        self.instance_buffer.deinit(gctx);
        self.pipelines.deinit(gctx);

        gctx.releaseResource(self.layouts.light_cull);
        gctx.releaseResource(self.layouts.skin);
        gctx.releaseResource(self.layouts.post);
        gctx.releaseResource(self.layouts.blur);
        gctx.releaseResource(self.layouts.frame_only);
        gctx.releaseResource(self.layouts.shadow_mask);
        gctx.releaseResource(self.layouts.shadow_opaque);
        gctx.releaseResource(self.layouts.mesh);

        gctx.releaseResource(self.post_bg);
        gctx.releaseResource(self.shadow_frame_bg);
        gctx.releaseResource(self.light_cull_bg);
        gctx.releaseResource(self.frame_bg);

        gctx.releaseResource(self.post_bgl);
        gctx.releaseResource(self.blur_bgl);
        gctx.releaseResource(self.shadow_frame_bgl);
        gctx.releaseResource(self.light_cull_bgl);
        gctx.releaseResource(self.frame_bgl);

        self.releaseBlurResources();
        gctx.releaseResource(self.cluster_indices_buffer);
        gctx.releaseResource(self.cluster_ranges_buffer);
        gctx.releaseResource(self.lights_buffer);

        for (self.shadow_layer_views) |v| gctx.releaseResource(v);
        gctx.releaseResource(self.shadow_view);
        gctx.releaseResource(self.shadow_tex);

        self.ibl.deinit(gctx);
        self.models.deinit();

        gctx.releaseResource(self.material_bgl);
        gctx.releaseResource(self.skin_bgl);
        gctx.releaseResource(self.shadow_sampler);
        gctx.releaseResource(self.clamp_sampler);
        gctx.releaseResource(self.sampler);

        const gpa = self.gpa;
        self.* = undefined;
        gpa.destroy(self);
    }

    pub fn uploadModel(self: *Renderer, data: *const asset.AssetData) !world_mod.ModelId {
        return self.models.upload(data);
    }

    pub fn unloadModel(self: *Renderer, id: world_mod.ModelId) bool {
        return self.models.unload(id);
    }

    pub fn updateModelBones(self: *Renderer, id: world_mod.ModelId, matrices: []const [16]f32) void {
        self.models.updateBones(id, matrices);
    }

    pub fn updateModelMorphWeights(self: *Renderer, id: world_mod.ModelId, weights: []const f32) void {
        self.models.updateMorphWeights(id, weights);
    }

    pub fn updateModelTexture(
        self: *Renderer,
        id: world_mod.ModelId,
        tex_idx: usize,
        width_px: u32,
        height_px: u32,
        rgba: []const u8,
    ) !void {
        try self.models.updateModelTexture(id, tex_idx, width_px, height_px, rgba);
    }

    pub fn updateMaterial(
        self: *Renderer,
        id: world_mod.ModelId,
        mat_idx: usize,
        mat: asset.Material,
    ) void {
        self.models.updateMaterial(id, mat_idx, mat);
    }

    pub fn registerCustomShader(self: *Renderer, options: pipelines_mod.CustomShaderOptions) !u32 {
        const pipe = try pipelines_mod.createCustomMeshPipeline(
            self.gpa,
            self.device.gctx,
            self.layouts.mesh,
            options,
            self.msaa_samples,
        );
        errdefer self.device.gctx.releaseResource(pipe);
        const id: u32 = @intCast(self.custom_shaders.items.len);
        try self.custom_shaders.append(self.gpa, pipe);
        return id;
    }

    pub fn setEnvironmentHdr(self: *Renderer, path: []const u8) !void {
        try self.ibl.loadEquirectHdr(self.gpa, self.device.gctx, path);
    }

    pub fn bakeProceduralSkyIbl(self: *Renderer, sky: world_mod.SkySettings) void {
        self.ibl.bakeProceduralSky(self.device.gctx, sky);
    }

    /// Returns the half-resolution blurred scene view for external UI frosted-glass effects.
    pub fn blurredSceneView(self: *const Renderer) zgpu.TextureViewHandle {
        if (self.blur_half.view.id != 0) return self.blur_half.view;
        return self.models.black_tex.view;
    }

    /// Switches MSAA sample count (1 or 4) at runtime, rebuilding render target and pipelines.
    pub fn setMsaaSamples(self: *Renderer, msaa_samples: u8) !void {
        std.debug.assert(msaa_samples == 1 or msaa_samples == 4);
        if (self.msaa_samples == msaa_samples) return;

        const gctx = self.device.gctx;
        self.device.waitIdle();
        self.render_target.setMsaaSamples(msaa_samples);

        const new_post_bgl = gctx.createBindGroupLayout(&.{
            zgpu.bufferEntry(0, .{ .fragment = true }, .uniform, true, 0),
            zgpu.textureEntry(1, .{ .fragment = true }, .float, .tvdim_2d, false),
            zgpu.samplerEntry(2, .{ .fragment = true }, .filtering),
            zgpu.textureEntry(3, .{ .fragment = true }, .float, .tvdim_2d, false),
            zgpu.textureEntry(4, .{ .fragment = true }, .depth, .tvdim_2d, msaa_samples > 1),
            zgpu.textureEntry(5, .{ .fragment = true }, .float, .tvdim_2d, false),
        });
        errdefer gctx.releaseResource(new_post_bgl);

        const new_post_layout = gctx.createPipelineLayout(&.{new_post_bgl});
        errdefer gctx.releaseResource(new_post_layout);

        var next_layouts = self.layouts;
        next_layouts.post = new_post_layout;

        const new_pipelines = try pipelines_mod.PipelineSet.init(
            self.gpa,
            gctx,
            next_layouts,
            msaa_samples,
        );

        self.pipelines.deinit(gctx);
        gctx.releaseResource(self.layouts.post);
        gctx.releaseResource(self.post_bgl);

        self.post_bgl = new_post_bgl;
        self.layouts = next_layouts;
        self.pipelines = new_pipelines;
        self.msaa_samples = msaa_samples;
        self.rebuildPostBindGroup();
        self.post_bg_generation = self.render_target.generation;
    }

    /// Renders the 3D scene to the offscreen HDR RenderTarget and presents post-processed output
    /// to swap. Uses swap.alpha_mode to select straight vs premultiplied blending.
    pub fn renderToSurface(
        self: *Renderer,
        swap: *device_mod.SurfaceTarget,
        world: *const world_mod.World,
        particle_systems: []const *const particles_mod.ParticleSystem,
        extra_blur: bool,
    ) !void {
        const gctx = self.device.gctx;
        const back_view = swap.currentTextureView();
        defer back_view.release();

        const encoder = gctx.device.createCommandEncoder(null);
        defer encoder.release();

        const premul = swap.alpha_mode == .premultiplied;
        try self.encodeScenePasses(encoder, world, particle_systems, premul, extra_blur);
        self.encodePostPass(
            encoder,
            back_view,
            swap.width_px,
            swap.height_px,
            world,
            premul,
        );

        const commands = encoder.finish(null);
        defer commands.release();
        gctx.submit(&.{commands});
        swap.present();
    }

    /// Encodes both offscreen 3D passes and post-processing into a caller-owned CommandEncoder
    /// targeting back_view, allowing 2D/UI passes to composite before presenting.
    pub fn encodeToView(
        self: *Renderer,
        encoder: wgpu.CommandEncoder,
        back_view: wgpu.TextureView,
        width_px: u32,
        height_px: u32,
        world: *const world_mod.World,
        particle_systems: []const *const particles_mod.ParticleSystem,
        premul: bool,
        extra_blur: bool,
    ) !void {
        try self.encodeScenePasses(encoder, world, particle_systems, premul, extra_blur);
        self.encodePostPass(encoder, back_view, width_px, height_px, world, premul);
    }

    /// Encodes all offscreen 3D passes (skinning, light cull, CSM, main HDR, blur/bloom).
    pub fn renderOffscreen(
        self: *Renderer,
        world: *const world_mod.World,
        particle_systems: []const *const particles_mod.ParticleSystem,
        premul: bool,
        extra_blur: bool,
    ) !void {
        const gctx = self.device.gctx;
        const encoder = gctx.device.createCommandEncoder(null);
        defer encoder.release();

        try self.encodeScenePasses(encoder, world, particle_systems, premul, extra_blur);

        const commands = encoder.finish(null);
        defer commands.release();
        gctx.submit(&.{commands});
    }

    /// Presents the previously rendered offscreen HDR scene to swap with post-processing.
    pub fn presentToSurface(
        self: *Renderer,
        swap: *device_mod.SurfaceTarget,
        world: *const world_mod.World,
    ) void {
        const gctx = self.device.gctx;
        const back_view = swap.currentTextureView();
        defer back_view.release();

        const encoder = gctx.device.createCommandEncoder(null);
        defer encoder.release();

        self.encodePostPass(
            encoder,
            back_view,
            swap.width_px,
            swap.height_px,
            world,
            swap.alpha_mode == .premultiplied,
        );

        const commands = encoder.finish(null);
        defer commands.release();
        gctx.submit(&.{commands});
        swap.present();
    }

    fn encodeScenePasses(
        self: *Renderer,
        encoder: wgpu.CommandEncoder,
        world: *const world_mod.World,
        particle_systems: []const *const particles_mod.ParticleSystem,
        premul: bool,
        extra_blur: bool,
    ) !void {
        const gctx = self.device.gctx;
        const rt = self.render_target;
        const rt_w = @max(rt.width_px, 1);
        const rt_h = @max(rt.height_px, 1);
        const aspect = @as(f32, @floatFromInt(rt_w)) / @as(f32, @floatFromInt(rt_h));

        const view_mat = world.camera.viewMatrix();
        const proj_mat = world.camera.projMatrix(aspect);
        const vp_mat = zmath.mul(view_mat, proj_mat);
        const inv_vp_mat = zmath.inverse(vp_mat);
        const frustum = frustum_mod.Frustum.fromViewProj(vp_mat);
        const cascades = computeCascades(world, aspect);

        try self.prepareInstances(world, frustum);

        const light_count = self.uploadLights(world);
        const near_far = cameraNearFar(world.camera);
        const near_p = @max(near_far[0], 1e-3);
        const far_p = @max(near_far[1], near_p + 0.1);
        const log_ratio = @log(far_p / near_p);

        const sky_mode: f32 = if (!world.sky.enabled)
            0.0
        else if (self.ibl.has_hdr_env)
            2.0
        else
            1.0;

        const frame_u = gctx.uniformsAllocate(uniforms.FrameUniforms, 1);
        frame_u.slice[0] = .{
            .view_proj = zmath.matToArr(vp_mat),
            .inv_view_proj = zmath.matToArr(inv_vp_mat),
            .view = zmath.matToArr(view_mat),
            .light_view_proj = .{
                zmath.matToArr(cascades[0]),
                zmath.matToArr(cascades[1]),
                zmath.matToArr(cascades[2]),
            },
            .cascade_splits = .{
                world.shadow_splits[0],
                world.shadow_splits[1],
                world.shadow_splits[2],
                0.0,
            },
            .camera_pos = .{
                world.camera.position[0],
                world.camera.position[1],
                world.camera.position[2],
                1.0,
            },
            .light_dir = .{
                world.sun.direction[0],
                world.sun.direction[1],
                world.sun.direction[2],
                0.0,
            },
            .light_color = .{
                world.sun.color[0] * world.sun.intensity,
                world.sun.color[1] * world.sun.intensity,
                world.sun.color[2] * world.sun.intensity,
                1.0,
            },
            .ambient_color = .{
                world.sun.ambient_color[0],
                world.sun.ambient_color[1],
                world.sun.ambient_color[2],
                1.0,
            },
            .sky_zenith = .{
                world.sky.zenith_color[0],
                world.sky.zenith_color[1],
                world.sky.zenith_color[2],
                world.sky.ibl_intensity,
            },
            .sky_horizon = .{
                world.sky.horizon_color[0],
                world.sky.horizon_color[1],
                world.sky.horizon_color[2],
                world.sky.sun_disk_size,
            },
            .sky_ground = .{
                world.sky.ground_color[0],
                world.sky.ground_color[1],
                world.sky.ground_color[2],
                sky_mode,
            },
            .flags = .{
                if (premul) 1.0 else 0.0,
                if (self.shadows_enabled) 1.0 else 0.0,
                @floatFromInt(light_count),
                0.0,
            },
            .inv_viewport = .{
                1.0 / @as(f32, @floatFromInt(rt_w)),
                1.0 / @as(f32, @floatFromInt(rt_h)),
                @floatFromInt(rt_w),
                @floatFromInt(rt_h),
            },
            .cluster_params = .{ near_p, far_p, log_ratio, 0.0 },
        };

        self.encodeSkinningPass(encoder);
        if (light_count > 0) {
            self.encodeLightCullPass(encoder, view_mat, zmath.inverse(proj_mat), .{
                near_p,
                far_p,
                @floatFromInt(light_count),
                log_ratio,
            });
        }

        const inst_buf_bytes: u64 =
            @as(u64, @max(self.instance_scratch.items.len, 1)) * @sizeOf([16]f32);
        const inst_buf = gctx.lookupResource(self.instance_buffer.handle).?;

        if (self.shadows_enabled and self.draw_items.items.len > 0) {
            self.encodeShadowPasses(encoder, cascades, inst_buf, inst_buf_bytes);
        }

        if (self.post_bg_generation != rt.generation) {
            self.rebuildPostBindGroup();
            self.post_bg_generation = rt.generation;
        }

        const scene_view = gctx.lookupResource(rt.color_view).?;
        const use_msaa = rt.msaa_samples > 1 and gctx.lookupResource(rt.msaa_view) != null;
        const color_attachment: wgpu.RenderPassColorAttachment = .{
            .view = if (use_msaa) gctx.lookupResource(rt.msaa_view).? else scene_view,
            .resolve_target = if (use_msaa) scene_view else null,
            .load_op = .clear,
            .store_op = .store,
            .clear_value = .{
                .r = world.clear_color[0],
                .g = world.clear_color[1],
                .b = world.clear_color[2],
                .a = if (premul) world.clear_color[3] else 1.0,
            },
        };
        const depth_attachment: wgpu.RenderPassDepthStencilAttachment = .{
            .view = gctx.lookupResource(rt.depth_view).?,
            .depth_load_op = .clear,
            .depth_store_op = .store,
            .depth_clear_value = 1.0,
        };

        const pass = encoder.beginRenderPass(.{
            .color_attachment_count = 1,
            .color_attachments = &.{color_attachment},
            .depth_stencil_attachment = &depth_attachment,
        });

        const frame_bg = gctx.lookupResource(self.frame_bg).?;
        pass.setBindGroup(0, frame_bg, &.{frame_u.offset});
        pass.setVertexBuffer(1, inst_buf, 0, inst_buf_bytes);

        self.drawOpaqueAndMaskPass(pass);
        self.drawOutlinePass(pass, premul);

        if (world.sky.enabled) {
            pass.setPipeline(gctx.lookupResource(self.pipelines.pipe_skybox).?);
            pass.draw(3, 1, 0, 0);
        }

        try self.drawSortedTransparentPass(pass, world.camera.position, premul);
        for (particle_systems) |ps| {
            if (ps.visible) {
                self.drawParticles(pass, ps);
            }
        }
        pass.end();
        pass.release();

        const needs_blur = extra_blur or world.post.dof_strength > 0.001;
        const needs_bloom = world.post.bloom_intensity > 0.001;
        if (needs_blur or needs_bloom) {
            self.ensureBlurResources();
        }
        if (needs_blur) {
            self.runSceneBlur(encoder);
        }
        if (needs_bloom) {
            self.runBloomBlur(encoder, world.post.bloom_threshold, premul);
        }
        self.last_has_blur = needs_blur;
        self.last_has_bloom = needs_bloom;
    }

    fn encodePostPass(
        self: *Renderer,
        encoder: wgpu.CommandEncoder,
        back_view: wgpu.TextureView,
        target_w: u32,
        target_h: u32,
        world: *const world_mod.World,
        premul: bool,
    ) void {
        const gctx = self.device.gctx;
        const near_far = cameraNearFar(world.camera);
        const post_u = gctx.uniformsAllocate(uniforms.PostUniforms, 1);
        post_u.slice[0] = .{
            .params = .{
                world.post.bloom_threshold,
                world.post.bloom_intensity,
                world.post.exposure,
                if (premul) 1.0 else 0.0,
            },
            .texel_size = .{
                1.0 / @as(f32, @floatFromInt(@max(target_w, 1))),
                1.0 / @as(f32, @floatFromInt(@max(target_h, 1))),
                @max(near_far[0], 1e-3),
                @max(near_far[1], near_far[0] + 0.1),
            },
            .tint_sat = .{
                world.post.tint[0],
                world.post.tint[1],
                world.post.tint[2],
                world.post.saturation,
            },
            .grade_vig = .{
                world.post.contrast,
                world.post.vignette_strength,
                world.post.vignette_softness,
                if (self.last_has_blur) 1.0 else 0.0,
            },
            .dof_params = .{
                world.post.dof_focus,
                world.post.dof_range,
                world.post.dof_strength,
                world.post.time_seconds,
            },
            .mme_params = .{
                world.post.ssao_strength,
                world.post.ssao_radius,
                world.post.chromatic_aberration,
                world.post.glitch,
            },
            .extra_params = .{
                world.post.grain,
                @floatFromInt(@backingInt(world.post.tone_mapper)),
                if (self.last_has_bloom) 1.0 else 0.0,
                0.0,
            },
        };

        const post_color: wgpu.RenderPassColorAttachment = .{
            .view = back_view,
            .resolve_target = null,
            .load_op = .clear,
            .store_op = .store,
            .clear_value = .{ .r = 0.0, .g = 0.0, .b = 0.0, .a = 0.0 },
        };
        const post_pass = encoder.beginRenderPass(.{
            .color_attachment_count = 1,
            .color_attachments = &.{post_color},
            .depth_stencil_attachment = null,
        });
        post_pass.setViewport(
            0.0,
            0.0,
            @floatFromInt(@max(target_w, 1)),
            @floatFromInt(@max(target_h, 1)),
            0.0,
            1.0,
        );
        post_pass.setPipeline(gctx.lookupResource(self.pipelines.pipe_post).?);
        post_pass.setBindGroup(0, gctx.lookupResource(self.post_bg).?, &.{post_u.offset});
        post_pass.draw(3, 1, 0, 0);
        post_pass.end();
        post_pass.release();
    }

    fn uploadLights(self: *Renderer, world: *const world_mod.World) u32 {
        var gpu_lights: [world_mod.max_scene_lights]uniforms.GpuLight = undefined;
        var count: u32 = 0;
        var it = world.lights.constIterator();
        while (it.next()) |entry| {
            if (!entry.value.visible) continue;
            if (count >= world_mod.max_scene_lights) break;
            gpu_lights[count] = uniforms.packLight(entry.value.*);
            count += 1;
        }
        if (count > 0) {
            const gctx = self.device.gctx;
            gctx.queue.writeBuffer(
                gctx.lookupResource(self.lights_buffer).?,
                0,
                uniforms.GpuLight,
                gpu_lights[0..count],
            );
        }
        return count;
    }

    fn encodeSkinningPass(self: *Renderer, encoder: wgpu.CommandEncoder) void {
        var any_dirty = false;
        var scan_it = self.models.models.constIterator();
        while (scan_it.next()) |entry| {
            if (entry.value.skin_dirty and entry.value.vertex_count > 0) {
                any_dirty = true;
                break;
            }
        }
        if (!any_dirty) return;

        const gctx = self.device.gctx;
        const cpass = encoder.beginComputePass(null);
        cpass.setPipeline(gctx.lookupResource(self.pipelines.pipe_skin_morph).?);
        var it = self.models.models.iterator();
        while (it.next()) |entry| {
            const m = entry.value;
            if (!m.skin_dirty or m.vertex_count == 0) continue;
            cpass.setBindGroup(0, gctx.lookupResource(m.skin_bg).?, null);
            cpass.dispatchWorkgroups(@divCeil(m.vertex_count, 64), 1, 1);
            m.skin_dirty = false;
        }
        cpass.end();
        cpass.release();
    }

    fn encodeLightCullPass(
        self: *Renderer,
        encoder: wgpu.CommandEncoder,
        view_mat: zmath.Mat,
        inv_proj: zmath.Mat,
        params: [4]f32,
    ) void {
        const gctx = self.device.gctx;
        const cull_u = gctx.uniformsAllocate(uniforms.ClusterCullUniforms, 1);
        cull_u.slice[0] = .{
            .view = zmath.matToArr(view_mat),
            .inv_proj = zmath.matToArr(inv_proj),
            .params = params,
            .grid = .{
                uniforms.cluster_x,
                uniforms.cluster_y,
                uniforms.cluster_z,
                uniforms.max_lights_per_cluster,
            },
        };
        const cpass = encoder.beginComputePass(null);
        cpass.setPipeline(gctx.lookupResource(self.pipelines.pipe_light_cull).?);
        cpass.setBindGroup(0, gctx.lookupResource(self.light_cull_bg).?, &.{cull_u.offset});
        cpass.dispatchWorkgroups(
            @divCeil(uniforms.cluster_x, 4),
            @divCeil(uniforms.cluster_y, 4),
            @divCeil(uniforms.cluster_z, 4),
        );
        cpass.end();
        cpass.release();
    }

    fn encodeShadowPasses(
        self: *Renderer,
        encoder: wgpu.CommandEncoder,
        cascades: [shadow_cascade_count]zmath.Mat,
        inst_buf: wgpu.Buffer,
        inst_buf_bytes: u64,
    ) void {
        const gctx = self.device.gctx;
        const pipe_opaque = gctx.lookupResource(self.pipelines.pipe_shadow_opaque).?;
        const pipe_mask = gctx.lookupResource(self.pipelines.pipe_shadow_mask).?;

        for (0..shadow_cascade_count) |c| {
            const shadow_u = gctx.uniformsAllocate(uniforms.ShadowCascadeUniforms, 1);
            shadow_u.slice[0] = .{ .light_view_proj = zmath.matToArr(cascades[c]) };

            const shadow_depth: wgpu.RenderPassDepthStencilAttachment = .{
                .view = gctx.lookupResource(self.shadow_layer_views[c]).?,
                .depth_load_op = .clear,
                .depth_store_op = .store,
                .depth_clear_value = 1.0,
            };
            const pass = encoder.beginRenderPass(.{
                .color_attachment_count = 0,
                .color_attachments = null,
                .depth_stencil_attachment = &shadow_depth,
            });
            pass.setBindGroup(0, gctx.lookupResource(self.shadow_frame_bg).?, &.{shadow_u.offset});
            pass.setVertexBuffer(1, inst_buf, 0, inst_buf_bytes);

            var bound_mask = false;
            var has_pipeline = false;

            for (self.draw_items.items) |item| {
                const model = self.models.getConst(item.model_id) orelse continue;
                pass.setVertexBuffer(
                    0,
                    gctx.lookupResource(model.skinned_vertex_buffer).?,
                    0,
                    @as(u64, model.vertex_count) * @sizeOf(uniforms.SkinnedVertex),
                );
                pass.setIndexBuffer(
                    gctx.lookupResource(model.index_buffer).?,
                    .uint32,
                    0,
                    @as(u64, model.index_count) * @sizeOf(u32),
                );
                for (model.submeshes) |sub| {
                    if (sub.index_count == 0) continue;
                    const mat = &model.materials[sub.material_index];
                    if (mat.alpha_mode == .blend or !mat.cast_shadow) continue;

                    const is_mask = mat.alpha_mode == .mask;
                    if (!has_pipeline or bound_mask != is_mask) {
                        pass.setPipeline(if (is_mask) pipe_mask else pipe_opaque);
                        bound_mask = is_mask;
                        has_pipeline = true;
                    }
                    if (is_mask) {
                        pass.setBindGroup(1, gctx.lookupResource(mat.bind_group).?, null);
                    }
                    pass.drawIndexed(
                        sub.index_count,
                        item.total_count,
                        sub.first_index,
                        0,
                        item.first_instance,
                    );
                }
            }
            pass.end();
            pass.release();
        }
    }

    fn prepareInstances(
        self: *Renderer,
        world: *const world_mod.World,
        frustum: frustum_mod.Frustum,
    ) !void {
        self.pending_instances.clearRetainingCapacity();
        self.instance_scratch.clearRetainingCapacity();
        self.draw_items.clearRetainingCapacity();

        var it = world.nodes.constIterator();
        while (it.next()) |entry| {
            const node = entry.value;
            if (!node.world_visible) continue;
            const model = self.models.getConst(node.model) orelse continue;
            if (self.pending_instances.items.len >= max_gpu_instances) break;

            const c = model.bounds.center();
            const wc = zmath.mul(zmath.f32x4(c[0], c[1], c[2], 1.0), node.world_matrix);
            const world_center: [3]f32 = .{ wc[0], wc[1], wc[2] };

            var culled = false;
            if (world.frustum_culling and node.cull_enabled) {
                const max_s = maxMatrixScale(node.world_matrix);
                if (!frustum.intersectsSphere(world_center, model.bounds.radius() * max_s)) {
                    culled = true;
                }
            }

            try self.pending_instances.append(self.gpa, .{
                .model_id = node.model,
                .culled = culled,
                .matrix = zmath.matToArr(node.world_matrix),
                .world_center = world_center,
            });
        }

        if (self.pending_instances.items.len == 0) return;

        // Sort by (model_id, culled) so visible instances are contiguous per model and
        // followed immediately by shadow-only culled instances of the same model.
        std.mem.sort(PendingInstance, self.pending_instances.items, {}, struct {
            fn lessThan(_: void, a: PendingInstance, b: PendingInstance) bool {
                if (a.model_id.index != b.model_id.index) return a.model_id.index < b.model_id.index;
                if (a.model_id.generation != b.model_id.generation) {
                    return a.model_id.generation < b.model_id.generation;
                }
                return !a.culled and b.culled;
            }
        }.lessThan);

        try self.instance_scratch.ensureTotalCapacity(self.gpa, self.pending_instances.items.len);
        for (self.pending_instances.items) |inst| {
            self.instance_scratch.appendAssumeCapacity(inst.matrix);
        }

        var cursor: usize = 0;
        while (cursor < self.pending_instances.items.len) {
            const model_id = self.pending_instances.items[cursor].model_id;
            const first: u32 = @intCast(cursor);
            var vis_count: u32 = 0;
            var total_count: u32 = 0;
            while (cursor < self.pending_instances.items.len and
                self.pending_instances.items[cursor].model_id.eql(model_id)) : (cursor += 1)
            {
                if (!self.pending_instances.items[cursor].culled) {
                    vis_count += 1;
                }
                total_count += 1;
            }
            try self.draw_items.append(self.gpa, .{
                .model_id = model_id,
                .first_instance = first,
                .visible_count = vis_count,
                .total_count = total_count,
            });
        }

        _ = self.instance_buffer.upload(self.device.gctx, self.instance_scratch.items);
    }

    fn drawOpaqueAndMaskPass(self: *Renderer, pass: wgpu.RenderPassEncoder) void {
        const gctx = self.device.gctx;
        var last_pipe: ?zgpu.RenderPipelineHandle = null;

        for (self.draw_items.items) |item| {
            if (item.visible_count == 0) continue;
            const model = self.models.getConst(item.model_id) orelse continue;
            bindModelBuffers(gctx, pass, model);

            for (model.submeshes) |sub| {
                if (sub.index_count == 0) continue;
                const mat = &model.materials[sub.material_index];
                if (mat.alpha_mode == .blend) continue;

                const pipe_handle = self.selectOpaquePipeline(mat);
                if (last_pipe == null or !std.meta.eql(last_pipe.?, pipe_handle)) {
                    pass.setPipeline(gctx.lookupResource(pipe_handle).?);
                    last_pipe = pipe_handle;
                }
                pass.setBindGroup(1, gctx.lookupResource(mat.bind_group).?, null);
                pass.drawIndexed(
                    sub.index_count,
                    item.visible_count,
                    sub.first_index,
                    0,
                    item.first_instance,
                );
            }
        }
    }

    fn drawOutlinePass(self: *Renderer, pass: wgpu.RenderPassEncoder, premul: bool) void {
        const gctx = self.device.gctx;
        const edge_pipe = if (premul)
            self.pipelines.pipe_mmd_edge_premul
        else
            self.pipelines.pipe_mmd_edge_straight;
        var bound_pipe = false;

        for (self.draw_items.items) |item| {
            if (item.visible_count == 0) continue;
            const model = self.models.getConst(item.model_id) orelse continue;
            var bound_model = false;

            for (model.submeshes) |sub| {
                if (sub.index_count == 0) continue;
                const mat = &model.materials[sub.material_index];
                if (!mat.draw_edge) continue;

                if (!bound_pipe) {
                    pass.setPipeline(gctx.lookupResource(edge_pipe).?);
                    bound_pipe = true;
                }
                if (!bound_model) {
                    bindModelBuffers(gctx, pass, model);
                    bound_model = true;
                }
                pass.setBindGroup(1, gctx.lookupResource(mat.bind_group).?, null);
                pass.drawIndexed(
                    sub.index_count,
                    item.visible_count,
                    sub.first_index,
                    0,
                    item.first_instance,
                );
            }
        }
    }

    fn drawSortedTransparentPass(
        self: *Renderer,
        pass: wgpu.RenderPassEncoder,
        camera_pos: [3]f32,
        premul: bool,
    ) !void {
        self.transparent_draws.clearRetainingCapacity();

        for (self.draw_items.items) |item| {
            if (item.visible_count == 0) continue;
            const model = self.models.getConst(item.model_id) orelse continue;
            var has_blend = false;
            for (model.submeshes) |sub| {
                if (sub.index_count > 0 and model.materials[sub.material_index].alpha_mode == .blend) {
                    has_blend = true;
                    break;
                }
            }
            if (!has_blend) continue;

            const start: usize = item.first_instance;
            const end: usize = start + item.visible_count;
            for (start..end) |inst_idx| {
                const inst = self.pending_instances.items[inst_idx];
                const dx = inst.world_center[0] - camera_pos[0];
                const dy = inst.world_center[1] - camera_pos[1];
                const dz = inst.world_center[2] - camera_pos[2];
                const dist_sq = dx * dx + dy * dy + dz * dz;

                for (model.submeshes, 0..) |sub, sub_idx| {
                    if (sub.index_count == 0) continue;
                    const mat = &model.materials[sub.material_index];
                    if (mat.alpha_mode != .blend) continue;
                    try self.transparent_draws.append(self.gpa, .{
                        .model_id = item.model_id,
                        .submesh_index = @intCast(sub_idx),
                        .first_instance = @intCast(inst_idx),
                        .instance_count = 1,
                        .sort_dist_sq = dist_sq,
                    });
                }
            }
        }

        if (self.transparent_draws.items.len == 0) return;
        sortTransparentBackToFront(self.transparent_draws.items);

        const gctx = self.device.gctx;
        var last_pipe: ?zgpu.RenderPipelineHandle = null;
        var last_model: world_mod.ModelId = .invalid;

        for (self.transparent_draws.items) |td| {
            const model = self.models.getConst(td.model_id) orelse continue;
            const sub = model.submeshes[td.submesh_index];
            const mat = &model.materials[sub.material_index];

            if (!last_model.eql(td.model_id)) {
                bindModelBuffers(gctx, pass, model);
                last_model = td.model_id;
            }
            const pipe_handle = self.selectBlendPipeline(mat, premul);
            if (last_pipe == null or !std.meta.eql(last_pipe.?, pipe_handle)) {
                pass.setPipeline(gctx.lookupResource(pipe_handle).?);
                last_pipe = pipe_handle;
            }
            pass.setBindGroup(1, gctx.lookupResource(mat.bind_group).?, null);
            pass.drawIndexed(
                sub.index_count,
                td.instance_count,
                sub.first_index,
                0,
                td.first_instance,
            );
        }
    }

    fn selectOpaquePipeline(
        self: *const Renderer,
        mat: *const model_store_mod.GpuMaterial,
    ) zgpu.RenderPipelineHandle {
        if (mat.custom_shader) |sid| {
            if (sid < self.custom_shaders.items.len) return self.custom_shaders.items[sid];
        }
        if (mat.shading == .mmd_toon) {
            return if (mat.double_sided)
                self.pipelines.pipe_mmd_opaque_double
            else
                self.pipelines.pipe_mmd_opaque_cull;
        }
        return if (mat.double_sided)
            self.pipelines.pipe_pbr_opaque_double
        else
            self.pipelines.pipe_pbr_opaque_cull;
    }

    fn selectBlendPipeline(
        self: *const Renderer,
        mat: *const model_store_mod.GpuMaterial,
        premul: bool,
    ) zgpu.RenderPipelineHandle {
        if (mat.custom_shader) |sid| {
            if (sid < self.custom_shaders.items.len) return self.custom_shaders.items[sid];
        }
        if (mat.shading == .mmd_toon) {
            return if (premul)
                self.pipelines.pipe_mmd_blend_premul
            else
                self.pipelines.pipe_mmd_blend_straight;
        }
        return if (premul)
            self.pipelines.pipe_pbr_blend_premul
        else
            self.pipelines.pipe_pbr_blend_straight;
    }

    fn drawParticles(
        self: *Renderer,
        pass: wgpu.RenderPassEncoder,
        ps: *const particles_mod.ParticleSystem,
    ) void {
        const data = ps.slice();
        if (data.len == 0) return;
        const count: u32 = @intCast(@min(data.len, particles_mod.max_particles_limit));
        const gctx = self.device.gctx;
        _ = self.particle_buffer.upload(gctx, data[0..count]);
        const pbuf = gctx.lookupResource(self.particle_buffer.handle) orelse return;

        const pipe = if (ps.additive)
            self.pipelines.pipe_particle_additive
        else
            self.pipelines.pipe_particle_alpha;
        pass.setPipeline(gctx.lookupResource(pipe).?);
        pass.setVertexBuffer(0, pbuf, 0, @as(u64, count) * @sizeOf(particles_mod.GpuParticle));
        pass.draw(6, count, 0, 0);
    }

    fn rebuildPostBindGroup(self: *Renderer) void {
        const gctx = self.device.gctx;
        gctx.releaseResource(self.post_bg);
        const blur_view = if (self.blur_half.view.id != 0)
            self.blur_half.view
        else
            self.models.black_tex.view;
        const bloom_view = if (self.bloom_half.view.id != 0)
            self.bloom_half.view
        else
            self.models.black_tex.view;
        self.post_bg = gctx.createBindGroup(self.post_bgl, &.{
            .{
                .binding = 0,
                .buffer_handle = gctx.uniforms.buffer,
                .offset = 0,
                .size = @sizeOf(uniforms.PostUniforms),
            },
            .{ .binding = 1, .texture_view_handle = self.render_target.color_view },
            .{ .binding = 2, .sampler_handle = self.clamp_sampler },
            .{ .binding = 3, .texture_view_handle = blur_view },
            .{ .binding = 4, .texture_view_handle = self.render_target.depth_view },
            .{ .binding = 5, .texture_view_handle = bloom_view },
        });
    }

    fn releaseBlurResources(self: *Renderer) void {
        const gctx = self.device.gctx;
        gctx.releaseResource(self.bloom_from_quarter_bg);
        gctx.releaseResource(self.bloom_from_half_bg);
        gctx.releaseResource(self.blur_from_quarter_bg);
        gctx.releaseResource(self.blur_from_half_bg);
        gctx.releaseResource(self.blur_from_scene_bg);
        self.bloom_quarter.deinit(gctx);
        self.bloom_half.deinit(gctx);
        self.blur_quarter.deinit(gctx);
        self.blur_half.deinit(gctx);
        self.bloom_from_quarter_bg = .{};
        self.bloom_from_half_bg = .{};
        self.blur_from_quarter_bg = .{};
        self.blur_from_half_bg = .{};
        self.blur_from_scene_bg = .{};
    }

    fn ensureBlurResources(self: *Renderer) void {
        const rt = self.render_target;
        if (self.blur_half.view.id != 0 and self.blur_generation == rt.generation) return;
        self.releaseBlurResources();

        const gctx = self.device.gctx;
        const hw = @max(rt.width_px / 2, 1);
        const hh = @max(rt.height_px / 2, 1);
        const qw = @max(hw / 2, 1);
        const qh = @max(hh / 2, 1);

        self.blur_half = BlurTarget.init(gctx, hw, hh);
        self.blur_quarter = BlurTarget.init(gctx, qw, qh);
        self.bloom_half = BlurTarget.init(gctx, hw, hh);
        self.bloom_quarter = BlurTarget.init(gctx, qw, qh);

        self.blur_from_scene_bg = self.createBlurBindGroup(rt.color_view);
        self.blur_from_half_bg = self.createBlurBindGroup(self.blur_half.view);
        self.blur_from_quarter_bg = self.createBlurBindGroup(self.blur_quarter.view);
        self.bloom_from_half_bg = self.createBlurBindGroup(self.bloom_half.view);
        self.bloom_from_quarter_bg = self.createBlurBindGroup(self.bloom_quarter.view);
        self.blur_generation = rt.generation;
        self.rebuildPostBindGroup();
    }

    fn createBlurBindGroup(self: *Renderer, src_view: zgpu.TextureViewHandle) zgpu.BindGroupHandle {
        const gctx = self.device.gctx;
        return gctx.createBindGroup(self.blur_bgl, &.{
            .{
                .binding = 0,
                .buffer_handle = gctx.uniforms.buffer,
                .offset = 0,
                .size = @sizeOf(uniforms.BlurUniforms),
            },
            .{ .binding = 1, .texture_view_handle = src_view },
            .{ .binding = 2, .sampler_handle = self.clamp_sampler },
        });
    }

    fn runSceneBlur(self: *Renderer, encoder: wgpu.CommandEncoder) void {
        const pipe = self.device.gctx.lookupResource(self.pipelines.pipe_blur).?;
        const rt = self.render_target;
        self.encodeBlurStep(
            encoder,
            pipe,
            self.blur_from_scene_bg,
            self.blur_half.view,
            rt.width_px,
            rt.height_px,
            1.5,
            0.0,
            0.0,
            false,
        );
        self.encodeBlurStep(
            encoder,
            pipe,
            self.blur_from_half_bg,
            self.blur_quarter.view,
            self.blur_half.width_px,
            self.blur_half.height_px,
            2.0,
            0.0,
            0.0,
            false,
        );
        self.encodeBlurStep(
            encoder,
            pipe,
            self.blur_from_quarter_bg,
            self.blur_half.view,
            self.blur_quarter.width_px,
            self.blur_quarter.height_px,
            1.5,
            1.0,
            0.0,
            false,
        );
    }

    fn runBloomBlur(
        self: *Renderer,
        encoder: wgpu.CommandEncoder,
        threshold: f32,
        premul: bool,
    ) void {
        const pipe = self.device.gctx.lookupResource(self.pipelines.pipe_blur).?;
        const rt = self.render_target;
        // Mode 2 extracts bright pixels above threshold before Kawase downsampling.
        self.encodeBlurStep(
            encoder,
            pipe,
            self.blur_from_scene_bg,
            self.bloom_half.view,
            rt.width_px,
            rt.height_px,
            1.5,
            2.0,
            threshold,
            premul,
        );
        self.encodeBlurStep(
            encoder,
            pipe,
            self.bloom_from_half_bg,
            self.bloom_quarter.view,
            self.bloom_half.width_px,
            self.bloom_half.height_px,
            2.0,
            0.0,
            threshold,
            premul,
        );
        self.encodeBlurStep(
            encoder,
            pipe,
            self.bloom_from_quarter_bg,
            self.bloom_half.view,
            self.bloom_quarter.width_px,
            self.bloom_quarter.height_px,
            1.5,
            1.0,
            threshold,
            premul,
        );
    }

    fn encodeBlurStep(
        self: *Renderer,
        encoder: wgpu.CommandEncoder,
        pipe: wgpu.RenderPipeline,
        bg_handle: zgpu.BindGroupHandle,
        dst_view_handle: zgpu.TextureViewHandle,
        src_w: u32,
        src_h: u32,
        offset: f32,
        mode: f32,
        threshold: f32,
        premul: bool,
    ) void {
        const gctx = self.device.gctx;
        const u_alloc = gctx.uniformsAllocate(uniforms.BlurUniforms, 1);
        u_alloc.slice[0] = .{
            .texel_size = .{
                1.0 / @as(f32, @floatFromInt(@max(src_w, 1))),
                1.0 / @as(f32, @floatFromInt(@max(src_h, 1))),
                offset,
                mode,
            },
            .bloom_params = .{
                threshold,
                if (premul) 1.0 else 0.0,
                0.0,
                0.0,
            },
        };
        const color: wgpu.RenderPassColorAttachment = .{
            .view = gctx.lookupResource(dst_view_handle).?,
            .resolve_target = null,
            .load_op = .clear,
            .store_op = .store,
            .clear_value = .{ .r = 0.0, .g = 0.0, .b = 0.0, .a = 0.0 },
        };
        const bpass = encoder.beginRenderPass(.{
            .color_attachment_count = 1,
            .color_attachments = &.{color},
            .depth_stencil_attachment = null,
        });
        bpass.setPipeline(pipe);
        bpass.setBindGroup(0, gctx.lookupResource(bg_handle).?, &.{u_alloc.offset});
        bpass.draw(3, 1, 0, 0);
        bpass.end();
        bpass.release();
    }
};

fn bindModelBuffers(
    gctx: *zgpu.GraphicsContext,
    pass: wgpu.RenderPassEncoder,
    model: *const model_store_mod.GpuModel,
) void {
    pass.setVertexBuffer(
        0,
        gctx.lookupResource(model.skinned_vertex_buffer).?,
        0,
        @as(u64, model.vertex_count) * @sizeOf(uniforms.SkinnedVertex),
    );
    pass.setIndexBuffer(
        gctx.lookupResource(model.index_buffer).?,
        .uint32,
        0,
        @as(u64, model.index_count) * @sizeOf(u32),
    );
}

fn cameraNearFar(cam: world_mod.Camera) [2]f32 {
    return switch (cam.projection) {
        .perspective => |p| .{ p.near, p.far },
        .orthographic => |o| .{ @max(o.near, 0.05), @max(o.far, 1.0) },
    };
}

fn maxMatrixScale(m: zmath.Mat) f32 {
    const sx = zmath.length3(m[0])[0];
    const sy = zmath.length3(m[1])[0];
    const sz = zmath.length3(m[2])[0];
    return @max(sx, @max(sy, sz));
}

pub fn sortTransparentBackToFront(draws: []TransparentDraw) void {
    std.mem.sort(TransparentDraw, draws, {}, struct {
        fn lessThan(_: void, a: TransparentDraw, b: TransparentDraw) bool {
            return a.sort_dist_sq > b.sort_dist_sq;
        }
    }.lessThan);
}

pub fn computeCascades(
    world: *const world_mod.World,
    aspect: f32,
) [shadow_cascade_count]zmath.Mat {
    const dir = zmath.normalize3(zmath.f32x4(
        world.sun.direction[0],
        world.sun.direction[1],
        world.sun.direction[2],
        0.0,
    ));
    const up = if (@abs(dir[1]) > 0.95)
        zmath.f32x4(0.0, 0.0, 1.0, 0.0)
    else
        zmath.f32x4(0.0, 1.0, 0.0, 0.0);

    const view_mat = world.camera.viewMatrix();
    const safe_aspect = @max(aspect, 0.01);
    const ndc_corners = [_]zmath.Vec{
        zmath.f32x4(-1.0, -1.0, 0.0, 1.0),
        zmath.f32x4(1.0, -1.0, 0.0, 1.0),
        zmath.f32x4(1.0, 1.0, 0.0, 1.0),
        zmath.f32x4(-1.0, 1.0, 0.0, 1.0),
        zmath.f32x4(-1.0, -1.0, 1.0, 1.0),
        zmath.f32x4(1.0, -1.0, 1.0, 1.0),
        zmath.f32x4(1.0, 1.0, 1.0, 1.0),
        zmath.f32x4(-1.0, 1.0, 1.0, 1.0),
    };

    const near_far = cameraNearFar(world.camera);
    var out: [shadow_cascade_count]zmath.Mat = undefined;
    var split_near = @max(near_far[0], 0.05);

    for (0..shadow_cascade_count) |c| {
        const split_far = @max(world.shadow_splits[c], split_near + 0.5);
        const sub_proj = switch (world.camera.projection) {
            .perspective => |p| zmath.perspectiveFovRh(
                p.fov_y_rad,
                safe_aspect,
                split_near,
                split_far,
            ),
            .orthographic => |o| zmath.orthographicRh(
                o.half_height * 2.0 * safe_aspect,
                o.half_height * 2.0,
                split_near,
                split_far,
            ),
        };
        const inv_vp = zmath.inverse(zmath.mul(view_mat, sub_proj));

        var corners: [8]zmath.Vec = undefined;
        var center = zmath.f32x4s(0.0);
        for (ndc_corners, 0..) |nc, i| {
            const h = zmath.mul(nc, inv_vp);
            const p = h / zmath.f32x4s(h[3]);
            corners[i] = zmath.f32x4(p[0], p[1], p[2], 1.0);
            center += corners[i];
        }
        center = center / zmath.f32x4s(8.0);
        center[3] = 1.0;

        var radius: f32 = 1.0;
        for (corners) |p| {
            const d = zmath.length3(p - center)[0];
            if (d > radius) radius = d;
        }
        radius = @ceil(radius * 4.0) * 0.25;

        const pull_back = radius * 2.0 + 20.0;
        const eye = center - dir * zmath.f32x4s(pull_back);
        const light_view = zmath.lookAtRh(eye, center, up);

        // Snap cascade origin to shadow texel grid to prevent shimmering on camera movement.
        const texel_world = (radius * 2.0) / @as(f32, @floatFromInt(shadow_map_size));
        const origin_ls = zmath.mul(zmath.f32x4(0.0, 0.0, 0.0, 1.0), light_view);
        const snap_x = (@round(origin_ls[0] / texel_world) * texel_world) - origin_ls[0];
        const snap_y = (@round(origin_ls[1] / texel_world) * texel_world) - origin_ls[1];

        const light_proj = zmath.orthographicRh(
            radius * 2.0,
            radius * 2.0,
            0.5,
            pull_back + radius * 2.0,
        );
        const snap_mat = zmath.translation(snap_x, snap_y, 0.0);
        out[c] = zmath.mul(zmath.mul(light_view, snap_mat), light_proj);
        split_near = split_far;
    }
    return out;
}

test "computeCascades produces finite light matrices for perspective and orthographic cameras" {
    var world = world_mod.World.init(std.testing.allocator);
    defer world.deinit();
    world.camera.setOrbit(.{ 0.0, 1.0, 0.0 }, 5.0, 0.4, 0.3);

    const persp = computeCascades(&world, 16.0 / 9.0);
    for (persp) |m| {
        for (zmath.matToArr(m)) |v| {
            try std.testing.expect(std.math.isFinite(v));
        }
    }

    world.camera.projection = .{ .orthographic = .{ .half_height = 8.0, .near = 0.1, .far = 200.0 } };
    const ortho = computeCascades(&world, 16.0 / 9.0);
    for (ortho) |m| {
        for (zmath.matToArr(m)) |v| {
            try std.testing.expect(std.math.isFinite(v));
        }
    }
}

test "sortTransparentBackToFront orders farther draws before nearer draws" {
    var draws = [_]TransparentDraw{
        .{ .model_id = .invalid, .submesh_index = 0, .first_instance = 0, .instance_count = 1, .sort_dist_sq = 4.0 },
        .{ .model_id = .invalid, .submesh_index = 1, .first_instance = 1, .instance_count = 1, .sort_dist_sq = 25.0 },
        .{ .model_id = .invalid, .submesh_index = 2, .first_instance = 2, .instance_count = 1, .sort_dist_sq = 9.0 },
    };
    sortTransparentBackToFront(&draws);
    try std.testing.expectEqual(@as(u32, 1), draws[0].submesh_index);
    try std.testing.expectEqual(@as(u32, 2), draws[1].submesh_index);
    try std.testing.expectEqual(@as(u32, 0), draws[2].submesh_index);
}
