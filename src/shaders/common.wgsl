const PI: f32 = 3.14159265359;
const CLUSTER_X: u32 = 16u;
const CLUSTER_Y: u32 = 9u;
const CLUSTER_Z: u32 = 24u;
const MAX_REFLECTION_LOD: f32 = 4.0;

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    light_view_proj: array<mat4x4<f32>, 3>,
    cascade_splits: vec4<f32>,
    camera_pos: vec4<f32>,
    light_dir: vec4<f32>,
    light_color: vec4<f32>,
    ambient_color: vec4<f32>,
    sky_zenith: vec4<f32>,     // xyz = zenith color, w = ibl_intensity
    sky_horizon: vec4<f32>,    // xyz = horizon color, w = sun_disk_size
    sky_ground: vec4<f32>,     // xyz = ground color, w = sky_mode (0=off, 1=procedural, 2=cubemap)
    flags: vec4<f32>,          // x = premul_output, y = shadows_enabled, z = light_count, w = time_seconds
    inv_viewport: vec4<f32>,   // x = 1/width, y = 1/height, z = width, w = height
    cluster_params: vec4<f32>, // x = near, y = far, z = log(far/near), w = unused
    fog_color: vec4<f32>,      // xyz = fog rgb, w = density
    fog_params: vec4<f32>,     // x = start, y = end, z = mode (0=off, 1=linear, 2=exp2), w = unused
};

struct GpuLight {
    pos_range: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_kind: vec4<f32>,
    cone_pad: vec4<f32>,
};

struct ClusterRange {
    offset: u32,
    count: u32,
};

struct MaterialUniforms {
    base_color: vec4<f32>,
    specular_power: vec4<f32>, // PBR: x=metallic, y=roughness, z=has_normal; MMD: xyz=spec, w=power
    ambient_color: vec4<f32>,  // PBR: xyz=emissive, w=alpha_cutoff; MMD: xyz=ambient, w=alpha_cutoff
    edge_color: vec4<f32>,
    params: vec4<f32>,         // x=sphere_mode, y=receive_shadow, z=edge_size, w=shading_model
    tex_mul_factor: vec4<f32>,
    tex_add_factor: vec4<f32>,
    sphere_mul_factor: vec4<f32>,
    sphere_add_factor: vec4<f32>,
    toon_mul_factor: vec4<f32>,
    toon_add_factor: vec4<f32>,
    custom_params: array<vec4<f32>, 4>,
};

// Adjugate transpose scaled by determinant sign preserves outward normals under negative scale.
fn normalMatrix(m: mat4x4<f32>) -> mat3x3<f32> {
    let c0 = m[0].xyz;
    let c1 = m[1].xyz;
    let c2 = m[2].xyz;
    let adj0 = cross(c1, c2);
    let adj1 = cross(c2, c0);
    let adj2 = cross(c0, c1);
    let det = dot(c0, adj0);
    let s = select(-1.0, 1.0, det >= 0.0);
    return mat3x3<f32>(adj0 * s, adj1 * s, adj2 * s);
}

fn clusterIndex(
    clip_xy: vec2<f32>,
    view_depth: f32,
    inv_viewport: vec4<f32>,
    cluster_params: vec4<f32>,
) -> u32 {
    let uv = clip_xy * inv_viewport.xy;
    let cx = min(u32(clamp(uv.x, 0.0, 0.9999) * f32(CLUSTER_X)), CLUSTER_X - 1u);
    let cy = min(u32(clamp(uv.y, 0.0, 0.9999) * f32(CLUSTER_Y)), CLUSTER_Y - 1u);
    let near_p = max(cluster_params.x, 1e-3);
    let log_ratio = max(cluster_params.z, 1e-4);
    let z_norm = log(max(view_depth, near_p) / near_p) / log_ratio;
    let cz = min(u32(clamp(z_norm, 0.0, 0.9999) * f32(CLUSTER_Z)), CLUSTER_Z - 1u);
    return cx + cy * CLUSTER_X + cz * CLUSTER_X * CLUSTER_Y;
}

fn sampleShadow(
    world_pos: vec3<f32>,
    view_depth: f32,
    receive_shadow: f32,
    frame_u: FrameUniforms,
    shadow_map: texture_depth_2d_array,
    shadow_sampler: sampler_comparison,
) -> f32 {
    if (frame_u.flags.y < 0.5 || receive_shadow < 0.5) {
        return 1.0;
    }
    var cascade: i32 = 2;
    if (view_depth < frame_u.cascade_splits.x) {
        cascade = 0;
    } else if (view_depth < frame_u.cascade_splits.y) {
        cascade = 1;
    }
    let light_clip = frame_u.light_view_proj[cascade] * vec4<f32>(world_pos, 1.0);
    let ndc = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let texel = 1.0 / f32(max(textureDimensions(shadow_map).x, 1u));
    let bias = 0.0012 + f32(cascade) * 0.0008;
    let depth = ndc.z - bias;
    let s0 = textureSampleCompareLevel(
        shadow_map, shadow_sampler, uv + vec2<f32>(-0.5, -0.5) * texel, cascade, depth,
    );
    let s1 = textureSampleCompareLevel(
        shadow_map, shadow_sampler, uv + vec2<f32>( 0.5, -0.5) * texel, cascade, depth,
    );
    let s2 = textureSampleCompareLevel(
        shadow_map, shadow_sampler, uv + vec2<f32>(-0.5,  0.5) * texel, cascade, depth,
    );
    let s3 = textureSampleCompareLevel(
        shadow_map, shadow_sampler, uv + vec2<f32>( 0.5,  0.5) * texel, cascade, depth,
    );
    return (s0 + s1 + s2 + s3) * 0.25;
}

fn applyFog(color: vec3<f32>, view_depth: f32, frame_u: FrameUniforms) -> vec3<f32> {
    let mode = frame_u.fog_params.z;
    if (mode < 0.5) {
        return color;
    }
    var factor: f32 = 0.0;
    if (mode > 1.5) {
        let d = view_depth * frame_u.fog_color.w;
        factor = 1.0 - exp(-d * d);
    } else {
        let span = max(frame_u.fog_params.y - frame_u.fog_params.x, 1e-4);
        factor = clamp((view_depth - frame_u.fog_params.x) / span, 0.0, 1.0);
    }
    return mix(color, frame_u.fog_color.rgb, clamp(factor, 0.0, 1.0));
}
