const std = @import("std");
const zgpu = @import("zgpu");
const wgpu = zgpu.wgpu;
const zmath = @import("zmath");
const asset = @import("../core/asset.zig");
const handle_mod = @import("../core/handle.zig");
const gpu_tex = @import("../gpu/texture.zig");
const world_mod = @import("../scene/world.zig");
const uniforms = @import("uniforms.zig");

pub const ModelId = world_mod.ModelId;
pub const ModelTag = world_mod.ModelTag;

pub const ModelTexture = struct {
    gpu: gpu_tex.GpuTexture,
    owned: bool,
};

pub const GpuMaterial = struct {
    shading: asset.ShadingModel,
    alpha_mode: asset.AlphaMode,
    base_alpha_mode: asset.AlphaMode,
    double_sided: bool,
    cast_shadow: bool,
    draw_edge: bool,
    base_draw_edge: bool,
    custom_shader: ?u32 = null,
    uniform_buffer: zgpu.BufferHandle,
    bind_group: zgpu.BindGroupHandle,
};

pub const GpuModel = struct {
    base_vertex_buffer: zgpu.BufferHandle,
    skinned_vertex_buffer: zgpu.BufferHandle,
    index_buffer: zgpu.BufferHandle,
    bone_buffer: zgpu.BufferHandle,
    skin_params_buffer: zgpu.BufferHandle,
    morph_ranges_buffer: zgpu.BufferHandle,
    morph_deltas_buffer: zgpu.BufferHandle,
    morph_weights_buffer: zgpu.BufferHandle,
    sdef_buffer: zgpu.BufferHandle,
    skin_bg: zgpu.BindGroupHandle,
    vertex_count: u32,
    index_count: u32,
    bone_count: u32,
    morph_count: u32,
    skin_dirty: bool,
    textures: []ModelTexture,
    materials: []GpuMaterial,
    submeshes: []asset.Submesh,
    bounds: asset.Bounds,
};

/// Generational GPU model store owning shared fallback textures and MMD toon ramps.
pub const ModelStore = struct {
    gpa: std.mem.Allocator,
    gctx: *zgpu.GraphicsContext,
    sampler: zgpu.SamplerHandle,
    skin_bgl: zgpu.BindGroupLayoutHandle,
    material_bgl: zgpu.BindGroupLayoutHandle,

    white_tex: gpu_tex.GpuTexture,
    black_tex: gpu_tex.GpuTexture,
    flat_normal_tex: gpu_tex.GpuTexture,
    default_toon_tex: gpu_tex.GpuTexture,
    shared_toon_textures: [10]gpu_tex.GpuTexture,

    models: handle_mod.Pool(GpuModel, ModelTag) = .empty,

    pub fn init(
        gpa: std.mem.Allocator,
        gctx: *zgpu.GraphicsContext,
        sampler: zgpu.SamplerHandle,
        skin_bgl: zgpu.BindGroupLayoutHandle,
        material_bgl: zgpu.BindGroupLayoutHandle,
    ) !ModelStore {
        var white_tex = try gpu_tex.createSolidRgba8(gpa, gctx, .{ 255, 255, 255, 255 }, .srgb);
        errdefer white_tex.deinit(gctx);

        var black_tex = try gpu_tex.createSolidRgba8(gpa, gctx, .{ 0, 0, 0, 255 }, .srgb);
        errdefer black_tex.deinit(gctx);

        var flat_normal_tex = try gpu_tex.createSolidRgba8(
            gpa,
            gctx,
            .{ 128, 128, 255, 255 },
            .linear,
        );
        errdefer flat_normal_tex.deinit(gctx);

        var default_toon_tex = try createDefaultToonRamp(gpa, gctx);
        errdefer default_toon_tex.deinit(gctx);

        var shared_toon_textures: [10]gpu_tex.GpuTexture = undefined;
        var built_toons: usize = 0;
        errdefer for (0..built_toons) |idx| {
            shared_toon_textures[idx].deinit(gctx);
        };
        for (0..10) |idx| {
            shared_toon_textures[idx] = try createSharedToonRamp(gpa, gctx, idx);
            built_toons = idx + 1;
        }

        return .{
            .gpa = gpa,
            .gctx = gctx,
            .sampler = sampler,
            .skin_bgl = skin_bgl,
            .material_bgl = material_bgl,
            .white_tex = white_tex,
            .black_tex = black_tex,
            .flat_normal_tex = flat_normal_tex,
            .default_toon_tex = default_toon_tex,
            .shared_toon_textures = shared_toon_textures,
        };
    }

    pub fn deinit(self: *ModelStore) void {
        var it = self.models.iterator();
        while (it.next()) |entry| {
            self.releaseGpuModel(entry.value);
        }
        self.models.deinit(self.gpa);

        for (&self.shared_toon_textures) |*tex| {
            tex.deinit(self.gctx);
        }
        self.default_toon_tex.deinit(self.gctx);
        self.flat_normal_tex.deinit(self.gctx);
        self.black_tex.deinit(self.gctx);
        self.white_tex.deinit(self.gctx);
        self.* = undefined;
    }

    pub fn get(self: *ModelStore, id: ModelId) ?*GpuModel {
        return self.models.get(id);
    }

    pub fn getConst(self: *const ModelStore, id: ModelId) ?*const GpuModel {
        return self.models.getConst(id);
    }

    pub fn unload(self: *ModelStore, id: ModelId) bool {
        var removed = self.models.remove(self.gpa, id) orelse return false;
        self.releaseGpuModel(&removed);
        return true;
    }

    pub fn count(self: *const ModelStore) u32 {
        return self.models.count();
    }

    /// Uploads mesh, textures, materials, morph targets, and SDEF buffers.
    pub fn upload(self: *ModelStore, data: *const asset.AssetData) !ModelId {
        const gctx = self.gctx;

        const vert_cap = @max(data.vertices.len, 1);
        const base_vb_size = vert_cap * @sizeOf(uniforms.GpuBaseVertex);
        const base_vertex_buffer = gctx.createBuffer(.{
            .usage = .{ .copy_dst = true, .storage = true },
            .size = base_vb_size,
        });
        errdefer gctx.releaseResource(base_vertex_buffer);

        if (data.vertices.len > 0) {
            const packed_verts = try self.gpa.alloc(uniforms.GpuBaseVertex, data.vertices.len);
            defer self.gpa.free(packed_verts);
            for (data.vertices, 0..) |v, i| {
                packed_verts[i] = uniforms.packBaseVertex(v);
            }
            gctx.queue.writeBuffer(
                gctx.lookupResource(base_vertex_buffer).?,
                0,
                uniforms.GpuBaseVertex,
                packed_verts,
            );
        }

        const skinned_vb_size = vert_cap * @sizeOf(uniforms.SkinnedVertex);
        const skinned_vertex_buffer = gctx.createBuffer(.{
            .usage = .{ .storage = true, .vertex = true },
            .size = skinned_vb_size,
        });
        errdefer gctx.releaseResource(skinned_vertex_buffer);

        const ib_size = @max(data.indices.len * @sizeOf(u32), @sizeOf(u32));
        const index_buffer = gctx.createBuffer(.{
            .usage = .{ .copy_dst = true, .index = true },
            .size = ib_size,
        });
        errdefer gctx.releaseResource(index_buffer);
        if (data.indices.len > 0) {
            gctx.queue.writeBuffer(gctx.lookupResource(index_buffer).?, 0, u32, data.indices);
        }

        const bone_count: u32 = @intCast(@max(data.bones.len, 1));
        const bone_buf_size: usize = @as(usize, bone_count) * @sizeOf(zmath.Mat);
        const bone_buffer = gctx.createBuffer(.{
            .usage = .{ .copy_dst = true, .storage = true },
            .size = bone_buf_size,
        });
        errdefer gctx.releaseResource(bone_buffer);
        {
            const init_bones = try self.gpa.alloc(zmath.Mat, bone_count);
            defer self.gpa.free(init_bones);
            for (init_bones) |*m| m.* = zmath.identity();
            gctx.queue.writeBuffer(gctx.lookupResource(bone_buffer).?, 0, zmath.Mat, init_bones);
        }

        const has_morphs = data.morphs != null and
            data.morphs.?.deltas.len > 0 and
            data.morphs.?.morph_count > 0;
        const has_sdef = data.sdef_vertices.len == data.vertices.len and
            data.sdef_vertices.len > 0;

        const ranges_size = if (has_morphs)
            data.morphs.?.vertex_ranges.len * @sizeOf([2]u32)
        else
            @sizeOf([2]u32);
        const deltas_size = if (has_morphs)
            data.morphs.?.deltas.len * @sizeOf(asset.MorphDelta)
        else
            @sizeOf(asset.MorphDelta);
        const morph_count: u32 = if (has_morphs) data.morphs.?.morph_count else 0;
        const weights_size = if (has_morphs)
            @as(usize, morph_count) * @sizeOf(f32)
        else
            @sizeOf(f32);
        const sdef_size = if (has_sdef)
            data.sdef_vertices.len * @sizeOf(asset.SdefVertex)
        else
            @sizeOf(asset.SdefVertex);

        const morph_ranges_buffer = gctx.createBuffer(.{
            .usage = .{ .copy_dst = true, .storage = true },
            .size = ranges_size,
        });
        errdefer gctx.releaseResource(morph_ranges_buffer);

        const morph_deltas_buffer = gctx.createBuffer(.{
            .usage = .{ .copy_dst = true, .storage = true },
            .size = deltas_size,
        });
        errdefer gctx.releaseResource(morph_deltas_buffer);

        const morph_weights_buffer = gctx.createBuffer(.{
            .usage = .{ .copy_dst = true, .storage = true },
            .size = weights_size,
        });
        errdefer gctx.releaseResource(morph_weights_buffer);

        if (has_morphs) {
            const md = data.morphs.?;
            gctx.queue.writeBuffer(
                gctx.lookupResource(morph_ranges_buffer).?,
                0,
                [2]u32,
                md.vertex_ranges,
            );
            gctx.queue.writeBuffer(
                gctx.lookupResource(morph_deltas_buffer).?,
                0,
                asset.MorphDelta,
                md.deltas,
            );
            const zero_weights = try self.gpa.alloc(f32, morph_count);
            defer self.gpa.free(zero_weights);
            @memset(zero_weights, 0.0);
            gctx.queue.writeBuffer(
                gctx.lookupResource(morph_weights_buffer).?,
                0,
                f32,
                zero_weights,
            );
        }

        const sdef_buffer = gctx.createBuffer(.{
            .usage = .{ .copy_dst = true, .storage = true },
            .size = sdef_size,
        });
        errdefer gctx.releaseResource(sdef_buffer);
        if (has_sdef) {
            gctx.queue.writeBuffer(
                gctx.lookupResource(sdef_buffer).?,
                0,
                asset.SdefVertex,
                data.sdef_vertices,
            );
        }

        const skin_params_buffer = gctx.createBuffer(.{
            .usage = .{ .copy_dst = true, .uniform = true },
            .size = @sizeOf(uniforms.SkinParams),
        });
        errdefer gctx.releaseResource(skin_params_buffer);
        const init_params: uniforms.SkinParams = .{
            .vertex_count = @intCast(data.vertices.len),
            .has_morphs = if (has_morphs) 1 else 0,
            .has_sdef = if (has_sdef) 1 else 0,
        };
        gctx.queue.writeBuffer(
            gctx.lookupResource(skin_params_buffer).?,
            0,
            uniforms.SkinParams,
            &.{init_params},
        );

        const skin_bg = gctx.createBindGroup(self.skin_bgl, &.{
            .{
                .binding = 0,
                .buffer_handle = skin_params_buffer,
                .offset = 0,
                .size = @sizeOf(uniforms.SkinParams),
            },
            .{
                .binding = 1,
                .buffer_handle = base_vertex_buffer,
                .offset = 0,
                .size = base_vb_size,
            },
            .{
                .binding = 2,
                .buffer_handle = bone_buffer,
                .offset = 0,
                .size = bone_buf_size,
            },
            .{
                .binding = 3,
                .buffer_handle = morph_ranges_buffer,
                .offset = 0,
                .size = ranges_size,
            },
            .{
                .binding = 4,
                .buffer_handle = morph_deltas_buffer,
                .offset = 0,
                .size = deltas_size,
            },
            .{
                .binding = 5,
                .buffer_handle = morph_weights_buffer,
                .offset = 0,
                .size = weights_size,
            },
            .{
                .binding = 6,
                .buffer_handle = skinned_vertex_buffer,
                .offset = 0,
                .size = skinned_vb_size,
            },
            .{
                .binding = 7,
                .buffer_handle = sdef_buffer,
                .offset = 0,
                .size = sdef_size,
            },
        });
        errdefer gctx.releaseResource(skin_bg);

        const textures = try self.gpa.alloc(ModelTexture, data.textures.len);
        var loaded_textures: usize = 0;
        errdefer {
            for (0..loaded_textures) |ti| {
                if (textures[ti].owned) {
                    textures[ti].gpu.deinit(gctx);
                }
            }
            self.gpa.free(textures);
        }
        for (data.textures, 0..) |src, idx| {
            textures[idx] = self.loadModelTexture(src);
            loaded_textures = idx + 1;
        }

        const materials = try self.gpa.alloc(GpuMaterial, data.materials.len);
        var built_materials: usize = 0;
        errdefer {
            for (0..built_materials) |mi| {
                gctx.releaseResource(materials[mi].bind_group);
                gctx.releaseResource(materials[mi].uniform_buffer);
            }
            self.gpa.free(materials);
        }
        for (data.materials, 0..) |mat, idx| {
            materials[idx] = self.createGpuMaterial(mat, textures);
            built_materials = idx + 1;
        }

        const submeshes = try self.gpa.dupe(asset.Submesh, data.submeshes);
        errdefer self.gpa.free(submeshes);

        return try self.models.insert(self.gpa, .{
            .base_vertex_buffer = base_vertex_buffer,
            .skinned_vertex_buffer = skinned_vertex_buffer,
            .index_buffer = index_buffer,
            .bone_buffer = bone_buffer,
            .skin_params_buffer = skin_params_buffer,
            .morph_ranges_buffer = morph_ranges_buffer,
            .morph_deltas_buffer = morph_deltas_buffer,
            .morph_weights_buffer = morph_weights_buffer,
            .sdef_buffer = sdef_buffer,
            .skin_bg = skin_bg,
            .vertex_count = @intCast(data.vertices.len),
            .index_count = @intCast(data.indices.len),
            .bone_count = bone_count,
            .morph_count = morph_count,
            .skin_dirty = true,
            .textures = textures,
            .materials = materials,
            .submeshes = submeshes,
            .bounds = data.bounds,
        });
    }

    pub fn updateBones(self: *ModelStore, model_id: ModelId, matrices: []const [16]f32) void {
        const model = self.models.get(model_id) orelse return;
        const n = @min(matrices.len, model.bone_count);
        if (n == 0) return;
        self.gctx.queue.writeBuffer(
            self.gctx.lookupResource(model.bone_buffer).?,
            0,
            [16]f32,
            matrices[0..n],
        );
        model.skin_dirty = true;
    }

    pub fn updateMorphWeights(self: *ModelStore, model_id: ModelId, weights: []const f32) void {
        const model = self.models.get(model_id) orelse return;
        const n = @min(weights.len, model.morph_count);
        if (n == 0) return;
        self.gctx.queue.writeBuffer(
            self.gctx.lookupResource(model.morph_weights_buffer).?,
            0,
            f32,
            weights[0..n],
        );
        model.skin_dirty = true;
    }

    /// Updates an owned model texture in-place and regenerates its mipmap chain.
    pub fn updateModelTexture(
        self: *ModelStore,
        model_id: ModelId,
        tex_idx: usize,
        width_px: u32,
        height_px: u32,
        rgba: []const u8,
    ) !void {
        const model = self.models.get(model_id) orelse return error.InvalidModelId;
        if (tex_idx >= model.textures.len) return error.TextureIndexOutOfBounds;
        const entry = &model.textures[tex_idx];
        if (!entry.owned) return error.TextureNotOwned;
        if (entry.gpu.width_px != width_px or entry.gpu.height_px != height_px) {
            return error.TextureDimensionsMismatch;
        }
        const expected = @as(usize, width_px) * @as(usize, height_px) * 4;
        if (rgba.len < expected) return error.InsufficientPixelData;
        try gpu_tex.updateRgba8(self.gpa, self.gctx, &entry.gpu, rgba[0..expected]);
    }

    /// Updates a single material's uniforms and alpha/edge flags on a loaded model.
    pub fn updateMaterial(
        self: *ModelStore,
        model_id: ModelId,
        mat_idx: usize,
        mat: asset.Material,
    ) void {
        const model = self.models.get(model_id) orelse return;
        if (mat_idx >= model.materials.len) return;
        const dst = &model.materials[mat_idx];
        const u_data = uniforms.packMaterialUniforms(mat);
        dst.alpha_mode = if (mat.base_color[3] < 0.995) .blend else dst.base_alpha_mode;
        dst.draw_edge = dst.base_draw_edge and
            mat.base_color[3] >= 0.05 and
            mat.edge_color[3] >= 0.05 and
            mat.edge_size > 0.0;
        self.gctx.queue.writeBuffer(
            self.gctx.lookupResource(dst.uniform_buffer).?,
            0,
            uniforms.MaterialUniforms,
            &.{u_data},
        );
    }

    pub fn updateMaterials(
        self: *ModelStore,
        model_id: ModelId,
        materials: []const asset.Material,
    ) void {
        const model = self.models.get(model_id) orelse return;
        const n = @min(materials.len, model.materials.len);
        for (0..n) |idx| {
            self.updateMaterial(model_id, idx, materials[idx]);
        }
    }

    pub fn setMaterialBlend(
        self: *ModelStore,
        model_id: ModelId,
        mat_idx: usize,
        blend: bool,
    ) void {
        const model = self.models.get(model_id) orelse return;
        if (mat_idx >= model.materials.len) return;
        const mode: asset.AlphaMode = if (blend) .blend else .mask;
        model.materials[mat_idx].alpha_mode = mode;
        model.materials[mat_idx].base_alpha_mode = mode;
    }

    pub fn setMaterialCustomShader(
        self: *ModelStore,
        model_id: ModelId,
        mat_idx: usize,
        shader_id: ?u32,
    ) void {
        const model = self.models.get(model_id) orelse return;
        if (mat_idx >= model.materials.len) return;
        model.materials[mat_idx].custom_shader = shader_id;
    }

    fn loadModelTexture(self: *ModelStore, src: asset.TextureSource) ModelTexture {
        const loaded = gpu_tex.loadFromSource(self.gpa, self.gctx, src, true) catch |err| {
            std.log.warn("z3d model texture load failed: {t}", .{err});
            return .{ .gpu = self.white_tex, .owned = false };
        };
        return .{ .gpu = loaded, .owned = true };
    }

    fn createGpuMaterial(
        self: *ModelStore,
        mat: asset.Material,
        textures: []const ModelTexture,
    ) GpuMaterial {
        const gctx = self.gctx;
        const uniform_buffer = gctx.createBuffer(.{
            .usage = .{ .copy_dst = true, .uniform = true },
            .size = @sizeOf(uniforms.MaterialUniforms),
        });
        const u_data = uniforms.packMaterialUniforms(mat);
        gctx.queue.writeBuffer(
            gctx.lookupResource(uniform_buffer).?,
            0,
            uniforms.MaterialUniforms,
            &.{u_data},
        );

        const albedo_view = textureViewOr(textures, mat.albedo_texture, self.white_tex.view);
        const slot2_view = if (mat.shading == .pbr or mat.shading == .unlit)
            textureViewOr(textures, mat.normal_texture, self.flat_normal_tex.view)
        else if (mat.toon_texture) |ti|
            textureViewOr(textures, ti, self.default_toon_tex.view)
        else if (mat.shared_toon_index) |sti|
            self.shared_toon_textures[@min(sti, 9)].view
        else
            self.default_toon_tex.view;
        const slot3_view = if (mat.shading == .pbr or mat.shading == .unlit)
            textureViewOr(textures, mat.metallic_roughness_texture, self.white_tex.view)
        else
            textureViewOr(textures, mat.sphere_texture, self.white_tex.view);
        const emissive_view = textureViewOr(textures, mat.emissive_texture, self.black_tex.view);

        const bg = gctx.createBindGroup(self.material_bgl, &.{
            .{
                .binding = 0,
                .buffer_handle = uniform_buffer,
                .offset = 0,
                .size = @sizeOf(uniforms.MaterialUniforms),
            },
            .{ .binding = 1, .texture_view_handle = albedo_view },
            .{ .binding = 2, .texture_view_handle = slot2_view },
            .{ .binding = 3, .texture_view_handle = slot3_view },
            .{ .binding = 4, .texture_view_handle = emissive_view },
            .{ .binding = 5, .sampler_handle = self.sampler },
        });

        return .{
            .shading = mat.shading,
            .alpha_mode = mat.alpha_mode,
            .base_alpha_mode = mat.alpha_mode,
            .double_sided = mat.double_sided,
            .cast_shadow = mat.cast_shadow,
            .draw_edge = mat.draw_edge,
            .base_draw_edge = mat.draw_edge,
            .uniform_buffer = uniform_buffer,
            .bind_group = bg,
        };
    }

    fn releaseGpuModel(self: *ModelStore, m: *GpuModel) void {
        const gctx = self.gctx;
        gctx.releaseResource(m.skin_bg);
        gctx.releaseResource(m.sdef_buffer);
        gctx.releaseResource(m.morph_weights_buffer);
        gctx.releaseResource(m.morph_deltas_buffer);
        gctx.releaseResource(m.morph_ranges_buffer);
        gctx.releaseResource(m.skin_params_buffer);
        gctx.releaseResource(m.bone_buffer);
        gctx.releaseResource(m.skinned_vertex_buffer);
        gctx.releaseResource(m.base_vertex_buffer);
        gctx.releaseResource(m.index_buffer);
        for (m.textures) |*entry| {
            if (entry.owned) {
                entry.gpu.deinit(gctx);
            }
        }
        for (m.materials) |mat| {
            gctx.releaseResource(mat.bind_group);
            gctx.releaseResource(mat.uniform_buffer);
        }
        self.gpa.free(m.textures);
        self.gpa.free(m.materials);
        self.gpa.free(m.submeshes);
    }
};

fn textureViewOr(
    textures: []const ModelTexture,
    maybe_idx: ?u32,
    fallback: zgpu.TextureViewHandle,
) zgpu.TextureViewHandle {
    const idx = maybe_idx orelse return fallback;
    if (idx >= textures.len) return fallback;
    return textures[idx].gpu.view;
}

const ToonPreset = struct {
    shadow_rgb: [3]f32,
    edge_lo: f32,
    edge_hi: f32,
};

const shared_toon_presets = [10]ToonPreset{
    .{ .shadow_rgb = .{ 0.72, 0.72, 0.72 }, .edge_lo = 0.44, .edge_hi = 0.56 },
    .{ .shadow_rgb = .{ 0.65, 0.55, 0.52 }, .edge_lo = 0.42, .edge_hi = 0.54 },
    .{ .shadow_rgb = .{ 0.56, 0.58, 0.68 }, .edge_lo = 0.42, .edge_hi = 0.54 },
    .{ .shadow_rgb = .{ 0.48, 0.48, 0.54 }, .edge_lo = 0.46, .edge_hi = 0.52 },
    .{ .shadow_rgb = .{ 0.68, 0.60, 0.58 }, .edge_lo = 0.36, .edge_hi = 0.58 },
    .{ .shadow_rgb = .{ 0.50, 0.52, 0.60 }, .edge_lo = 0.34, .edge_hi = 0.58 },
    .{ .shadow_rgb = .{ 0.42, 0.42, 0.46 }, .edge_lo = 0.48, .edge_hi = 0.52 },
    .{ .shadow_rgb = .{ 0.78, 0.76, 0.78 }, .edge_lo = 0.30, .edge_hi = 0.60 },
    .{ .shadow_rgb = .{ 0.60, 0.62, 0.72 }, .edge_lo = 0.45, .edge_hi = 0.55 },
    .{ .shadow_rgb = .{ 0.35, 0.35, 0.38 }, .edge_lo = 0.47, .edge_hi = 0.53 },
};

fn createSharedToonRamp(
    gpa: std.mem.Allocator,
    gctx: *zgpu.GraphicsContext,
    preset_idx: usize,
) !gpu_tex.GpuTexture {
    const p = shared_toon_presets[@min(preset_idx, 9)];
    var pixels: [64 * 4]u8 = undefined;
    const span = @max(p.edge_hi - p.edge_lo, 1e-4);
    for (0..64) |y| {
        const t = 1.0 - @as(f32, @floatFromInt(y)) / 63.0;
        const s = std.math.clamp((t - p.edge_lo) / span, 0.0, 1.0);
        const smooth = s * s * (3.0 - 2.0 * s);
        const r = std.math.clamp(p.shadow_rgb[0] + (1.0 - p.shadow_rgb[0]) * smooth, 0.0, 1.0);
        const g = std.math.clamp(p.shadow_rgb[1] + (1.0 - p.shadow_rgb[1]) * smooth, 0.0, 1.0);
        const b = std.math.clamp(p.shadow_rgb[2] + (1.0 - p.shadow_rgb[2]) * smooth, 0.0, 1.0);
        pixels[y * 4 + 0] = @intFromFloat(r * 255.0);
        pixels[y * 4 + 1] = @intFromFloat(g * 255.0);
        pixels[y * 4 + 2] = @intFromFloat(b * 255.0);
        pixels[y * 4 + 3] = 255;
    }
    return gpu_tex.uploadRgba8(gpa, gctx, 1, 64, &pixels, .srgb, false);
}

fn createDefaultToonRamp(
    gpa: std.mem.Allocator,
    gctx: *zgpu.GraphicsContext,
) !gpu_tex.GpuTexture {
    var pixels: [64 * 4]u8 = undefined;
    for (0..64) |y| {
        const t = 1.0 - @as(f32, @floatFromInt(y)) / 63.0;
        const s = std.math.clamp((t - 0.38) / 0.14, 0.0, 1.0);
        const smooth = s * s * (3.0 - 2.0 * s);
        const val: u8 = @intFromFloat((0.55 + 0.45 * smooth) * 255.0);
        pixels[y * 4 + 0] = val;
        pixels[y * 4 + 1] = val;
        pixels[y * 4 + 2] = val;
        pixels[y * 4 + 3] = 255;
    }
    return gpu_tex.uploadRgba8(gpa, gctx, 1, 64, &pixels, .srgb, false);
}
