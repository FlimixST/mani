const std = @import("std");
const asset = @import("../core/asset.zig");
const world_mod = @import("../scene/world.zig");

pub const shadow_map_size: u32 = 1024;
pub const shadow_cascade_count: u32 = 3;

pub const cluster_x: u32 = 16;
pub const cluster_y: u32 = 9;
pub const cluster_z: u32 = 24;
pub const cluster_count: u32 = cluster_x * cluster_y * cluster_z;
pub const max_lights_per_cluster: u32 = 64;

pub const SkinParams = extern struct {
    vertex_count: u32,
    has_morphs: u32,
    has_sdef: u32 = 0,
    pad1: u32 = 0,
};

pub const GpuBaseVertex = extern struct {
    pos_u: [4]f32,
    norm_v: [4]f32,
    tangent: [4]f32,
    joints_edge: [4]u32,
    weights: [4]f32,
};

pub const SkinnedVertex = extern struct {
    position: [3]f32,
    normal: [3]f32,
    uv: [2]f32,
    edge_scale: f32,
    tangent: [4]f32,
};

pub const GpuLight = extern struct {
    pos_range: [4]f32,
    color_intensity: [4]f32,
    dir_kind: [4]f32,
    cone_pad: [4]f32,
};

pub const ClusterRange = extern struct {
    offset: u32,
    count: u32,
};

pub const ClusterCullUniforms = extern struct {
    view: [16]f32,
    inv_proj: [16]f32,
    params: [4]f32, // x = near, y = far, z = light_count, w = log(far/near)
    grid: [4]u32, // x = cx, y = cy, z = cz, w = max_per_cluster
};

pub const BlurUniforms = extern struct {
    texel_size: [4]f32, // xy = 1/src_w, 1/src_h, z = offset, w = mode (0=down, 1=up, 2=bright_down)
    bloom_params: [4]f32, // x = threshold, y = premultiplied, zw = unused
};

pub const PostUniforms = extern struct {
    params: [4]f32, // x = bloom_threshold, y = bloom_intensity, z = exposure, w = premul
    texel_size: [4]f32, // xy = 1/w, 1/h, z = near, w = far
    tint_sat: [4]f32, // xyz = tint, w = saturation
    grade_vig: [4]f32, // x = contrast, y = vig_strength, z = vig_softness, w = has_blur
    dof_params: [4]f32, // x = focus_dist, y = focus_range, z = dof_strength, w = time
    mme_params: [4]f32, // x = ssao_strength, y = ssao_radius, z = chromatic, w = glitch
    extra_params: [4]f32, // x = grain, y = tone_mapper, z = has_bloom, w = unused
};

pub const FrameUniforms = extern struct {
    view_proj: [16]f32,
    inv_view_proj: [16]f32,
    view: [16]f32,
    light_view_proj: [shadow_cascade_count][16]f32,
    cascade_splits: [4]f32,
    camera_pos: [4]f32,
    light_dir: [4]f32,
    light_color: [4]f32,
    ambient_color: [4]f32,
    sky_zenith: [4]f32,
    sky_horizon: [4]f32,
    sky_ground: [4]f32,
    flags: [4]f32, // x = premul_output, y = shadows_enabled, z = light_count, w = unused
    inv_viewport: [4]f32, // x = 1/w, y = 1/h, z = w, w = h
    cluster_params: [4]f32, // x = near, y = far, z = log(far/near), w = unused
};

pub const ShadowCascadeUniforms = extern struct {
    light_view_proj: [16]f32,
};

pub const MaterialUniforms = extern struct {
    base_color: [4]f32,
    specular_power: [4]f32,
    ambient_color: [4]f32,
    edge_color: [4]f32,
    params: [4]f32,
    tex_mul_factor: [4]f32,
    tex_add_factor: [4]f32,
    sphere_mul_factor: [4]f32,
    sphere_add_factor: [4]f32,
    toon_mul_factor: [4]f32,
    toon_add_factor: [4]f32,
};

comptime {
    std.debug.assert(@sizeOf(SkinParams) == 16);
    std.debug.assert(@sizeOf(GpuBaseVertex) == 80);
    std.debug.assert(@sizeOf(SkinnedVertex) == 52);
    std.debug.assert(@sizeOf(GpuLight) == 64);
    std.debug.assert(@sizeOf(ClusterRange) == 8);
    std.debug.assert(@sizeOf(ClusterCullUniforms) == 160);
    std.debug.assert(@sizeOf(BlurUniforms) == 32);
    std.debug.assert(@sizeOf(PostUniforms) == 112);
    std.debug.assert(@sizeOf(FrameUniforms) == 560);
    std.debug.assert(@sizeOf(ShadowCascadeUniforms) == 64);
    std.debug.assert(@sizeOf(MaterialUniforms) == 176);
}

pub fn packBaseVertex(v: asset.Vertex) GpuBaseVertex {
    const j01: u32 = @as(u32, v.joints[0]) | (@as(u32, v.joints[1]) << 16);
    const j23: u32 = @as(u32, v.joints[2]) | (@as(u32, v.joints[3]) << 16);
    return .{
        .pos_u = .{ v.position[0], v.position[1], v.position[2], v.uv[0] },
        .norm_v = .{ v.normal[0], v.normal[1], v.normal[2], v.uv[1] },
        .tangent = v.tangent,
        .joints_edge = .{ j01, j23, @bitCast(v.edge_scale), 0 },
        .weights = v.weights,
    };
}

pub fn packMaterialUniforms(mat: asset.Material) MaterialUniforms {
    const is_pbr_like = mat.shading == .pbr or mat.shading == .unlit;
    return .{
        .base_color = mat.base_color,
        .specular_power = if (is_pbr_like)
            .{ mat.metallic, mat.roughness, if (mat.normal_texture != null) 1.0 else 0.0, 0.0 }
        else
            .{
                mat.specular_color[0],
                mat.specular_color[1],
                mat.specular_color[2],
                mat.specular_power,
            },
        .ambient_color = if (is_pbr_like)
            .{
                mat.emissive_color[0],
                mat.emissive_color[1],
                mat.emissive_color[2],
                mat.alpha_cutoff,
            }
        else
            .{
                mat.ambient_color[0],
                mat.ambient_color[1],
                mat.ambient_color[2],
                mat.alpha_cutoff,
            },
        .edge_color = mat.edge_color,
        .params = .{
            @floatFromInt(@backingInt(mat.sphere_mode)),
            if (mat.receive_shadow) 1.0 else 0.0,
            mat.edge_size,
            @floatFromInt(@backingInt(mat.shading)),
        },
        .tex_mul_factor = mat.tex_mul_factor,
        .tex_add_factor = mat.tex_add_factor,
        .sphere_mul_factor = mat.sphere_mul_factor,
        .sphere_add_factor = mat.sphere_add_factor,
        .toon_mul_factor = mat.toon_mul_factor,
        .toon_add_factor = mat.toon_add_factor,
    };
}

pub fn packLight(lt: world_mod.Light) GpuLight {
    return .{
        .pos_range = .{
            lt.position[0],
            lt.position[1],
            lt.position[2],
            @max(lt.range, 0.01),
        },
        .color_intensity = .{
            lt.color[0],
            lt.color[1],
            lt.color[2],
            lt.intensity,
        },
        .dir_kind = .{
            lt.direction[0],
            lt.direction[1],
            lt.direction[2],
            @floatFromInt(@backingInt(lt.kind)),
        },
        .cone_pad = .{
            @cos(lt.inner_cone_rad),
            @cos(lt.outer_cone_rad),
            0.0,
            0.0,
        },
    };
}

test "packBaseVertex packs joints and edge_scale bits" {
    const v: asset.Vertex = .{
        .position = .{ 1.0, 2.0, 3.0 },
        .normal = .{ 0.0, 1.0, 0.0 },
        .uv = .{ 0.25, 0.75 },
        .tangent = .{ 1.0, 0.0, 0.0, 1.0 },
        .joints = .{ 7, 15, 255, 1024 },
        .weights = .{ 0.5, 0.25, 0.15, 0.10 },
        .edge_scale = 1.5,
    };
    const gpu_v = packBaseVertex(v);
    try std.testing.expectEqual(@as(u32, 7 | (15 << 16)), gpu_v.joints_edge[0]);
    try std.testing.expectEqual(@as(u32, 255 | (1024 << 16)), gpu_v.joints_edge[1]);
    const unpacked_edge: f32 = @bitCast(gpu_v.joints_edge[2]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), unpacked_edge, 1e-6);
    try std.testing.expectEqual(@as(f32, 0.25), gpu_v.pos_u[3]);
    try std.testing.expectEqual(@as(f32, 0.75), gpu_v.norm_v[3]);
}

test "packMaterialUniforms distinguishes pbr and mmd_toon fields" {
    const pbr_mat: asset.Material = .{
        .shading = .pbr,
        .metallic = 0.8,
        .roughness = 0.3,
        .normal_texture = 2,
        .emissive_color = .{ 0.4, 0.5, 0.6 },
        .alpha_cutoff = 0.25,
        .receive_shadow = false,
    };
    const pbr_u = packMaterialUniforms(pbr_mat);
    try std.testing.expectEqual(@as(f32, 0.8), pbr_u.specular_power[0]);
    try std.testing.expectEqual(@as(f32, 0.3), pbr_u.specular_power[1]);
    try std.testing.expectEqual(@as(f32, 1.0), pbr_u.specular_power[2]);
    try std.testing.expectEqual(@as(f32, 0.25), pbr_u.ambient_color[3]);
    try std.testing.expectEqual(@as(f32, 0.0), pbr_u.params[1]);

    const mmd_mat: asset.Material = .{
        .shading = .mmd_toon,
        .specular_color = .{ 0.2, 0.3, 0.4 },
        .specular_power = 12.0,
        .ambient_color = .{ 0.5, 0.5, 0.5 },
        .sphere_mode = .add,
        .receive_shadow = true,
        .edge_size = 0.004,
    };
    const mmd_u = packMaterialUniforms(mmd_mat);
    try std.testing.expectEqual(@as(f32, 12.0), mmd_u.specular_power[3]);
    try std.testing.expectEqual(@as(f32, 2.0), mmd_u.params[0]);
    try std.testing.expectEqual(@as(f32, 1.0), mmd_u.params[1]);
    try std.testing.expectEqual(@as(f32, 1.0), mmd_u.params[3]);
}

test "packLight clamps range and encodes spot cosines" {
    const lt: world_mod.Light = .{
        .kind = .spot,
        .position = .{ 1.0, 2.0, 3.0 },
        .range = 0.0,
        .color = .{ 1.0, 0.5, 0.25 },
        .intensity = 3.0,
        .inner_cone_rad = 0.0,
        .outer_cone_rad = std.math.pi / 3.0,
    };
    const packed_lt = packLight(lt);
    try std.testing.expectApproxEqAbs(@as(f32, 0.01), packed_lt.pos_range[3], 1e-6);
    try std.testing.expectEqual(@as(f32, 1.0), packed_lt.dir_kind[3]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), packed_lt.cone_pad[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), packed_lt.cone_pad[1], 1e-5);
}
