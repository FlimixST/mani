const std = @import("std");
const zgpu = @import("zgpu");
const wgpu = zgpu.wgpu;
const zstbi = @import("zstbi");
const world_mod = @import("../scene/world.zig");

const wgsl_brdf_lut = @embedFile("../shaders/brdf_lut.wgsl");
const wgsl_ibl_bake = @embedFile("../shaders/ibl_bake.wgsl");

pub const env_size: u32 = 128;
pub const irradiance_size: u32 = 32;
pub const prefilter_size: u32 = 128;
pub const prefilter_mips: u32 = 5;
pub const brdf_lut_size: u32 = 256;

const BakeParams = extern struct {
    zenith: [4]f32,
    horizon: [4]f32,
    ground: [4]f32,
    extra: [4]f32, // x = roughness, y = face_size, z = use_equirect, w = unused
};

comptime {
    std.debug.assert(@sizeOf(BakeParams) == 64);
}

/// GPU baker for split-sum IBL: BRDF LUT, diffuse irradiance, and GGX specular prefilter.
pub const IblBaker = struct {
    sampler: zgpu.SamplerHandle,
    brdf_lut_tex: zgpu.TextureHandle,
    brdf_lut_view: zgpu.TextureViewHandle,
    env_cube_tex: zgpu.TextureHandle,
    env_cube_view: zgpu.TextureViewHandle,
    env_storage_view: zgpu.TextureViewHandle,
    irradiance_tex: zgpu.TextureHandle,
    irradiance_view: zgpu.TextureViewHandle,
    irradiance_storage_view: zgpu.TextureViewHandle,
    prefilter_tex: zgpu.TextureHandle,
    prefilter_view: zgpu.TextureViewHandle,
    prefilter_mip_views: [prefilter_mips]zgpu.TextureViewHandle,
    dummy_equirect_tex: zgpu.TextureHandle,
    dummy_equirect_view: zgpu.TextureViewHandle,
    dummy_cube_tex: zgpu.TextureHandle,
    dummy_cube_view: zgpu.TextureViewHandle,

    bake_bgl: zgpu.BindGroupLayoutHandle,
    bake_layout: zgpu.PipelineLayoutHandle,
    pipe_env_cube: zgpu.ComputePipelineHandle,
    pipe_irradiance: zgpu.ComputePipelineHandle,
    pipe_prefilter: zgpu.ComputePipelineHandle,
    has_hdr_env: bool = false,

    pub fn init(gctx: *zgpu.GraphicsContext) IblBaker {
        const sampler = gctx.createSampler(.{
            .address_mode_u = .clamp_to_edge,
            .address_mode_v = .clamp_to_edge,
            .address_mode_w = .clamp_to_edge,
            .mag_filter = .linear,
            .min_filter = .linear,
            .mipmap_filter = .linear,
        });

        const brdf_lut_tex = gctx.createTexture(.{
            .usage = .{ .texture_binding = true, .storage_binding = true },
            .dimension = .tdim_2d,
            .size = .{
                .width = brdf_lut_size,
                .height = brdf_lut_size,
                .depth_or_array_layers = 1,
            },
            .format = .rgba16_float,
            .mip_level_count = 1,
            .sample_count = 1,
        });
        const brdf_lut_view = gctx.createTextureView(brdf_lut_tex, .{});

        const env_cube_tex = gctx.createTexture(.{
            .usage = .{ .texture_binding = true, .storage_binding = true },
            .dimension = .tdim_2d,
            .size = .{ .width = env_size, .height = env_size, .depth_or_array_layers = 6 },
            .format = .rgba16_float,
            .mip_level_count = 1,
            .sample_count = 1,
        });
        const env_cube_view = gctx.createTextureView(env_cube_tex, .{
            .dimension = .tvdim_cube,
            .base_array_layer = 0,
            .array_layer_count = 6,
        });
        const env_storage_view = gctx.createTextureView(env_cube_tex, .{
            .dimension = .tvdim_2d_array,
            .base_array_layer = 0,
            .array_layer_count = 6,
        });

        const irradiance_tex = gctx.createTexture(.{
            .usage = .{ .texture_binding = true, .storage_binding = true },
            .dimension = .tdim_2d,
            .size = .{
                .width = irradiance_size,
                .height = irradiance_size,
                .depth_or_array_layers = 6,
            },
            .format = .rgba16_float,
            .mip_level_count = 1,
            .sample_count = 1,
        });
        const irradiance_view = gctx.createTextureView(irradiance_tex, .{
            .dimension = .tvdim_cube,
            .base_array_layer = 0,
            .array_layer_count = 6,
        });
        const irradiance_storage_view = gctx.createTextureView(irradiance_tex, .{
            .dimension = .tvdim_2d_array,
            .base_array_layer = 0,
            .array_layer_count = 6,
        });

        const prefilter_tex = gctx.createTexture(.{
            .usage = .{ .texture_binding = true, .storage_binding = true },
            .dimension = .tdim_2d,
            .size = .{
                .width = prefilter_size,
                .height = prefilter_size,
                .depth_or_array_layers = 6,
            },
            .format = .rgba16_float,
            .mip_level_count = prefilter_mips,
            .sample_count = 1,
        });
        const prefilter_view = gctx.createTextureView(prefilter_tex, .{
            .dimension = .tvdim_cube,
            .base_mip_level = 0,
            .mip_level_count = prefilter_mips,
            .base_array_layer = 0,
            .array_layer_count = 6,
        });
        var prefilter_mip_views: [prefilter_mips]zgpu.TextureViewHandle = undefined;
        for (0..prefilter_mips) |mip| {
            prefilter_mip_views[mip] = gctx.createTextureView(prefilter_tex, .{
                .dimension = .tvdim_2d_array,
                .base_mip_level = @intCast(mip),
                .mip_level_count = 1,
                .base_array_layer = 0,
                .array_layer_count = 6,
            });
        }

        const dummy_equirect_tex = gctx.createTexture(.{
            .usage = .{ .texture_binding = true, .copy_dst = true },
            .dimension = .tdim_2d,
            .size = .{ .width = 1, .height = 1, .depth_or_array_layers = 1 },
            .format = .rgba16_float,
            .mip_level_count = 1,
            .sample_count = 1,
        });
        const dummy_equirect_view = gctx.createTextureView(dummy_equirect_tex, .{});

        // Separate 1x1x6 cube avoids binding env_cube_tex for both read and write in pass 1.
        const dummy_cube_tex = gctx.createTexture(.{
            .usage = .{ .texture_binding = true },
            .dimension = .tdim_2d,
            .size = .{ .width = 1, .height = 1, .depth_or_array_layers = 6 },
            .format = .rgba16_float,
            .mip_level_count = 1,
            .sample_count = 1,
        });
        const dummy_cube_view = gctx.createTextureView(dummy_cube_tex, .{
            .dimension = .tvdim_cube,
            .base_array_layer = 0,
            .array_layer_count = 6,
        });

        const bake_bgl = gctx.createBindGroupLayout(&.{
            zgpu.bufferEntry(0, .{ .compute = true }, .uniform, false, 0),
            zgpu.textureEntry(1, .{ .compute = true }, .float, .tvdim_2d, false),
            zgpu.textureEntry(2, .{ .compute = true }, .float, .tvdim_cube, false),
            zgpu.samplerEntry(3, .{ .compute = true }, .filtering),
            zgpu.storageTextureEntry(
                4,
                .{ .compute = true },
                .write_only,
                .rgba16_float,
                .tvdim_2d_array,
            ),
        });
        const bake_layout = gctx.createPipelineLayout(&.{bake_bgl});

        const bake_shader = zgpu.createWgslShaderModule(gctx.device, wgsl_ibl_bake, "z3d_ibl_bake");
        defer bake_shader.release();
        const pipe_env_cube = gctx.createComputePipeline(bake_layout, .{
            .compute = .{ .module = bake_shader, .entry_point = wgpu.StringView.fromSlice("cs_env_cube") },
        });
        const pipe_irradiance = gctx.createComputePipeline(bake_layout, .{
            .compute = .{ .module = bake_shader, .entry_point = wgpu.StringView.fromSlice("cs_irradiance") },
        });
        const pipe_prefilter = gctx.createComputePipeline(bake_layout, .{
            .compute = .{ .module = bake_shader, .entry_point = wgpu.StringView.fromSlice("cs_prefilter") },
        });

        generateBrdfLut(gctx, brdf_lut_view);

        var baker: IblBaker = .{
            .sampler = sampler,
            .brdf_lut_tex = brdf_lut_tex,
            .brdf_lut_view = brdf_lut_view,
            .env_cube_tex = env_cube_tex,
            .env_cube_view = env_cube_view,
            .env_storage_view = env_storage_view,
            .irradiance_tex = irradiance_tex,
            .irradiance_view = irradiance_view,
            .irradiance_storage_view = irradiance_storage_view,
            .prefilter_tex = prefilter_tex,
            .prefilter_view = prefilter_view,
            .prefilter_mip_views = prefilter_mip_views,
            .dummy_equirect_tex = dummy_equirect_tex,
            .dummy_equirect_view = dummy_equirect_view,
            .dummy_cube_tex = dummy_cube_tex,
            .dummy_cube_view = dummy_cube_view,
            .bake_bgl = bake_bgl,
            .bake_layout = bake_layout,
            .pipe_env_cube = pipe_env_cube,
            .pipe_irradiance = pipe_irradiance,
            .pipe_prefilter = pipe_prefilter,
        };
        baker.bakeProceduralSky(gctx, .{});
        return baker;
    }

    pub fn deinit(self: *IblBaker, gctx: *zgpu.GraphicsContext) void {
        gctx.releaseResource(self.pipe_prefilter);
        gctx.releaseResource(self.pipe_irradiance);
        gctx.releaseResource(self.pipe_env_cube);
        gctx.releaseResource(self.bake_layout);
        gctx.releaseResource(self.bake_bgl);
        gctx.releaseResource(self.dummy_cube_view);
        gctx.releaseResource(self.dummy_cube_tex);
        gctx.releaseResource(self.dummy_equirect_view);
        gctx.releaseResource(self.dummy_equirect_tex);
        for (self.prefilter_mip_views) |v| gctx.releaseResource(v);
        gctx.releaseResource(self.prefilter_view);
        gctx.releaseResource(self.prefilter_tex);
        gctx.releaseResource(self.irradiance_storage_view);
        gctx.releaseResource(self.irradiance_view);
        gctx.releaseResource(self.irradiance_tex);
        gctx.releaseResource(self.env_storage_view);
        gctx.releaseResource(self.env_cube_view);
        gctx.releaseResource(self.env_cube_tex);
        gctx.releaseResource(self.brdf_lut_view);
        gctx.releaseResource(self.brdf_lut_tex);
        gctx.releaseResource(self.sampler);
        self.* = undefined;
    }

    pub fn bakeProceduralSky(
        self: *IblBaker,
        gctx: *zgpu.GraphicsContext,
        sky: world_mod.SkySettings,
    ) void {
        self.has_hdr_env = false;
        self.runBake(gctx, self.dummy_equirect_view, sky, false);
    }

    /// Loads an equirectangular .hdr or LDR image and bakes irradiance and prefiltered cubemaps.
    pub fn loadEquirectHdr(
        self: *IblBaker,
        gpa: std.mem.Allocator,
        gctx: *zgpu.GraphicsContext,
        path: []const u8,
    ) !void {
        const path_z = try gpa.dupeSentinel(u8, path, 0);
        defer gpa.free(path_z);

        var img = try zstbi.Image.loadFromFile(path_z, 4);
        defer img.deinit();

        const pixel_count = @as(usize, img.width) * @as(usize, img.height);
        const half_data = try gpa.alloc(f16, pixel_count * 4);
        defer gpa.free(half_data);

        if (img.is_hdr) {
            const floats: [*]const f32 = @ptrCast(@alignCast(img.data.ptr));
            for (0..pixel_count * 4) |i| {
                half_data[i] = @floatCast(std.math.clamp(floats[i], 0.0, 65000.0));
            }
        } else {
            for (0..pixel_count) |pi| {
                const base = pi * 4;
                for (0..3) |c| {
                    const s = @as(f32, @floatFromInt(img.data[base + c])) / 255.0;
                    half_data[base + c] = @floatCast(std.math.pow(f32, s, 2.2));
                }
                half_data[base + 3] = 1.0;
            }
        }

        const eq_tex = gctx.createTexture(.{
            .usage = .{ .texture_binding = true, .copy_dst = true },
            .dimension = .tdim_2d,
            .size = .{ .width = img.width, .height = img.height, .depth_or_array_layers = 1 },
            .format = .rgba16_float,
            .mip_level_count = 1,
            .sample_count = 1,
        });
        defer gctx.releaseResource(eq_tex);
        const eq_view = gctx.createTextureView(eq_tex, .{});
        defer gctx.releaseResource(eq_view);

        gctx.queue.writeTexture(
            .{ .texture = gctx.lookupResource(eq_tex).? },
            .{ .bytes_per_row = img.width * 8, .rows_per_image = img.height },
            .{ .width = img.width, .height = img.height, .depth_or_array_layers = 1 },
            f16,
            half_data,
        );

        self.has_hdr_env = true;
        self.runBake(gctx, eq_view, .{}, true);
    }

    fn runBake(
        self: *IblBaker,
        gctx: *zgpu.GraphicsContext,
        equirect_view: zgpu.TextureViewHandle,
        sky: world_mod.SkySettings,
        use_equirect: bool,
    ) void {
        const encoder = gctx.device.createCommandEncoder(null);
        defer encoder.release();

        self.dispatchBakePass(
            gctx,
            encoder,
            self.pipe_env_cube,
            equirect_view,
            self.dummy_cube_view,
            self.env_storage_view,
            .{
                .zenith = .{ sky.zenith_color[0], sky.zenith_color[1], sky.zenith_color[2], 1.0 },
                .horizon = .{
                    sky.horizon_color[0],
                    sky.horizon_color[1],
                    sky.horizon_color[2],
                    1.0,
                },
                .ground = .{ sky.ground_color[0], sky.ground_color[1], sky.ground_color[2], 1.0 },
                .extra = .{
                    0.0,
                    @floatFromInt(env_size),
                    if (use_equirect) 1.0 else 0.0,
                    0.0,
                },
            },
            env_size,
        );

        self.dispatchBakePass(
            gctx,
            encoder,
            self.pipe_irradiance,
            equirect_view,
            self.env_cube_view,
            self.irradiance_storage_view,
            .{
                .zenith = @splat(0.0),
                .horizon = @splat(0.0),
                .ground = @splat(0.0),
                .extra = .{ 0.0, @floatFromInt(irradiance_size), 0.0, 0.0 },
            },
            irradiance_size,
        );

        for (0..prefilter_mips) |mip| {
            const mip_size: u32 = @max(prefilter_size >> @intCast(mip), 1);
            const roughness = @as(f32, @floatFromInt(mip)) /
                @as(f32, @floatFromInt(prefilter_mips - 1));
            self.dispatchBakePass(
                gctx,
                encoder,
                self.pipe_prefilter,
                equirect_view,
                self.env_cube_view,
                self.prefilter_mip_views[mip],
                .{
                    .zenith = @splat(0.0),
                    .horizon = @splat(0.0),
                    .ground = @splat(0.0),
                    .extra = .{ roughness, @floatFromInt(mip_size), 0.0, 0.0 },
                },
                mip_size,
            );
        }

        const commands = encoder.finish(null);
        defer commands.release();
        gctx.submit(&.{commands});
    }

    fn dispatchBakePass(
        self: *IblBaker,
        gctx: *zgpu.GraphicsContext,
        encoder: wgpu.CommandEncoder,
        pipe: zgpu.ComputePipelineHandle,
        equirect_view: zgpu.TextureViewHandle,
        src_cube_view: zgpu.TextureViewHandle,
        dst_view: zgpu.TextureViewHandle,
        params: BakeParams,
        face_size: u32,
    ) void {
        const u_buf = gctx.createBuffer(.{
            .usage = .{ .uniform = true, .copy_dst = true },
            .size = @sizeOf(BakeParams),
        });
        defer gctx.releaseResource(u_buf);
        gctx.queue.writeBuffer(gctx.lookupResource(u_buf).?, 0, BakeParams, &.{params});

        const bg = gctx.createBindGroup(self.bake_bgl, &.{
            .{ .binding = 0, .buffer_handle = u_buf, .offset = 0, .size = @sizeOf(BakeParams) },
            .{ .binding = 1, .texture_view_handle = equirect_view },
            .{ .binding = 2, .texture_view_handle = src_cube_view },
            .{ .binding = 3, .sampler_handle = self.sampler },
            .{ .binding = 4, .texture_view_handle = dst_view },
        });
        defer gctx.releaseResource(bg);

        const cpass = encoder.beginComputePass(null);
        cpass.setPipeline(gctx.lookupResource(pipe).?);
        cpass.setBindGroup(0, gctx.lookupResource(bg).?, null);
        const groups = @divCeil(face_size, 8);
        cpass.dispatchWorkgroups(groups, groups, 6);
        cpass.end();
        cpass.release();
    }
};

fn generateBrdfLut(gctx: *zgpu.GraphicsContext, dst_view: zgpu.TextureViewHandle) void {
    const bgl = gctx.createBindGroupLayout(&.{
        zgpu.storageTextureEntry(0, .{ .compute = true }, .write_only, .rgba16_float, .tvdim_2d),
    });
    defer gctx.releaseResource(bgl);
    const layout = gctx.createPipelineLayout(&.{bgl});
    defer gctx.releaseResource(layout);
    const shader = zgpu.createWgslShaderModule(gctx.device, wgsl_brdf_lut, "z3d_brdf_lut");
    defer shader.release();
    const pipe = gctx.createComputePipeline(layout, .{
        .compute = .{ .module = shader, .entry_point = wgpu.StringView.fromSlice("cs_main") },
    });
    defer gctx.releaseResource(pipe);
    const bg = gctx.createBindGroup(bgl, &.{
        .{ .binding = 0, .texture_view_handle = dst_view },
    });
    defer gctx.releaseResource(bg);

    const encoder = gctx.device.createCommandEncoder(null);
    defer encoder.release();
    const cpass = encoder.beginComputePass(null);
    cpass.setPipeline(gctx.lookupResource(pipe).?);
    cpass.setBindGroup(0, gctx.lookupResource(bg).?, null);
    const groups = @divCeil(brdf_lut_size, 8);
    cpass.dispatchWorkgroups(groups, groups, 1);
    cpass.end();
    cpass.release();
    const commands = encoder.finish(null);
    defer commands.release();
    gctx.submit(&.{commands});
}
