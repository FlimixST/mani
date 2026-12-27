use mani_shader::{ShaderId, ShaderRegistry};

use crate::lighting::cluster_wgsl_constants;

/// Handles for all built-in 3D shaders registered in a [`ShaderRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinShaders {
    pub pbr: ShaderId,
    pub shadow: ShaderId,
    pub light_cull: ShaderId,
    pub skybox: ShaderId,
    pub post_agx: ShaderId,
    pub skinning: ShaderId,
    pub ibl_sky: ShaderId,
    pub ibl_equirect: ShaderId,
    pub ibl_irradiance: ShaderId,
    pub ibl_prefilter: ShaderId,
    pub ibl_brdf_lut: ShaderId,
    pub post_bloom_extract: ShaderId,
    pub post_bloom_downsample: ShaderId,
    pub post_bloom_upsample: ShaderId,
    pub post_bloom_composite: ShaderId,
    pub post_dof: ShaderId,
    pub post_ssao: ShaderId,
    pub post_chromatic_vignette: ShaderId,
    pub post_fog: ShaderId,
    pub particle_3d: ShaderId,
}

/// Registers all built-in 3D WGSL modules and shaders into `registry`.
pub fn register_builtin_3d_shaders(registry: &mut ShaderRegistry) -> BuiltinShaders {
    registry.register_module("mani::cluster_config", cluster_wgsl_constants());
    registry.register_module("mani::pbr_common", WGSL_PBR_COMMON);
    registry.register_module("mani::pbr", WGSL_PBR);
    registry.register_module("mani::shadow", WGSL_SHADOW);
    registry.register_module("mani::light_cull", WGSL_LIGHT_CULL);
    registry.register_module("mani::skybox", WGSL_SKYBOX);
    registry.register_module("mani::post_agx", WGSL_POST_AGX);

    BuiltinShaders {
        pbr: registry.register_source("mani::pbr", WGSL_PBR),
        shadow: registry.register_source("mani::shadow", WGSL_SHADOW),
        light_cull: registry.register_source("mani::light_cull", WGSL_LIGHT_CULL),
        skybox: registry.register_source("mani::skybox", WGSL_SKYBOX),
        post_agx: registry.register_source("mani::post_agx", WGSL_POST_AGX),
        skinning: registry.register_source("mani::skinning", WGSL_SKINNING),
        ibl_sky: registry.register_source("mani::ibl_sky", WGSL_IBL_SKY),
        ibl_equirect: registry.register_source("mani::ibl_equirect", WGSL_IBL_EQUIRECT),
        ibl_irradiance: registry.register_source("mani::ibl_irradiance", WGSL_IBL_IRRADIANCE),
        ibl_prefilter: registry.register_source("mani::ibl_prefilter", WGSL_IBL_PREFILTER),
        ibl_brdf_lut: registry.register_source("mani::ibl_brdf_lut", WGSL_IBL_BRDF_LUT),
        post_bloom_extract: registry
            .register_source("mani::post_bloom_extract", WGSL_POST_BLOOM_EXTRACT),
        post_bloom_downsample: registry
            .register_source("mani::post_bloom_downsample", WGSL_POST_BLOOM_DOWNSAMPLE),
        post_bloom_upsample: registry
            .register_source("mani::post_bloom_upsample", WGSL_POST_BLOOM_UPSAMPLE),
        post_bloom_composite: registry
            .register_source("mani::post_bloom_composite", WGSL_POST_BLOOM_COMPOSITE),
        post_dof: registry.register_source("mani::post_dof", WGSL_POST_DOF),
        post_ssao: registry.register_source("mani::post_ssao", WGSL_POST_SSAO),
        post_chromatic_vignette: registry.register_source(
            "mani::post_chromatic_vignette",
            WGSL_POST_CHROMATIC_VIGNETTE,
        ),
        post_fog: registry.register_source("mani::post_fog", WGSL_POST_FOG),
        particle_3d: registry.register_source("mani::particle_3d", WGSL_PARTICLE_3D),
    }
}

pub const WGSL_PBR_COMMON: &str = r#"
// #import "mani::cluster_config"

const PI: f32 = 3.14159265359;

struct FrameUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_params: vec4<f32>,
    ambient_color: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color: vec4<f32>,
    cascade_splits: vec4<f32>,
    cascade_view_proj: array<mat4x4<f32>, 3>,
    cluster_counts: vec4<u32>,
    cascade_texel_world: vec4<f32>,
    cluster_params: vec4<f32>,
};

struct GpuLight {
    position_type: vec4<f32>,
    color_intensity: vec4<f32>,
    direction_range: vec4<f32>,
    spot_angles: vec4<f32>,
};

struct PbrUniforms {
    base_color: vec4<f32>,
    emissive_alpha: vec4<f32>,
    mr_params: vec4<f32>,
    texture_flags: vec4<u32>,
};

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-6);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x2 = x * x;
    return f0 + (vec3<f32>(1.0) - f0) * (x2 * x2 * x);
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x2 = x * x;
    return f0 + (max_f - f0) * (x2 * x2 * x);
}

fn eval_direct_pbr_precomputed(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    n_dot_l: f32,
    n_dot_v: f32,
    g1_v: f32,
    a2: f32,
    k_direct: f32,
    f0: vec3<f32>,
    diffuse_base: vec3<f32>,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let h = normalize(v + l);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let ndf_denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    let ndf = a2 / max(PI * ndf_denom * ndf_denom, 1e-6);
    let g1_l = n_dot_l / max(n_dot_l * (1.0 - k_direct) + k_direct, 1e-6);
    let geom = g1_v * g1_l;
    let fresnel = fresnel_schlick(h_dot_v, f0);

    let spec = (ndf * geom * fresnel) / max(4.0 * n_dot_v * n_dot_l, 1e-5);
    let diffuse = (vec3<f32>(1.0) - fresnel) * diffuse_base;
    return (diffuse + spec) * radiance * n_dot_l;
}

fn eval_direct_pbr(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n, v), 1e-4);
    let a = roughness * roughness;
    let a2 = a * a;
    let r = roughness + 1.0;
    let k_direct = (r * r) * 0.125;
    let g1_v = n_dot_v / max(n_dot_v * (1.0 - k_direct) + k_direct, 1e-6);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let diffuse_base = albedo * ((1.0 - metallic) / PI);
    return eval_direct_pbr_precomputed(
        n, v, l, n_dot_l, n_dot_v, g1_v, a2, k_direct, f0, diffuse_base, radiance,
    );
}

fn cluster_index_from_frag(
    frag_xy: vec2<f32>,
    view_depth: f32,
    cluster_params: vec4<f32>,
) -> u32 {
    let cx = u32(clamp(frag_xy.x * cluster_params.z, 0.0, f32(CLUSTER_X - 1u)));
    let cy = u32(clamp(frag_xy.y * cluster_params.w, 0.0, f32(CLUSTER_Y - 1u)));
    let z_slice = log2(max(view_depth, 1e-4)) * cluster_params.x + cluster_params.y;
    let cz = u32(clamp(z_slice, 0.0, f32(CLUSTER_Z - 1u)));
    return (cz * CLUSTER_Y + cy) * CLUSTER_X + cx;
}
"#;

pub const WGSL_PBR: &str = r#"
// #import "mani::pbr_common"

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var shadow_map: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(4) var<storage, read> cluster_indices: array<u32>;
@group(0) @binding(5) var<storage, read> cluster_counts: array<u32>;
@group(0) @binding(6) var ibl_irradiance: texture_cube<f32>;
@group(0) @binding(7) var ibl_prefilter: texture_cube<f32>;
@group(0) @binding(8) var ibl_brdf_lut: texture_2d<f32>;
@group(0) @binding(9) var ibl_sampler: sampler;

@group(1) @binding(0) var<uniform> material: PbrUniforms;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var mr_tex: texture_2d<f32>;
@group(1) @binding(4) var emissive_tex: texture_2d<f32>;
@group(1) @binding(5) var mat_sampler: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
};

struct InstanceIn {
    @location(4) model_0: vec4<f32>,
    @location(5) model_1: vec4<f32>,
    @location(6) model_2: vec4<f32>,
    @location(7) model_3: vec4<f32>,
    @location(8) normal_0: vec4<f32>,
    @location(9) normal_1: vec4<f32>,
    @location(10) normal_2: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) world_tangent: vec4<f32>,
    @location(4) view_depth: f32,
};

@vertex
fn vs_main(v: VertexIn, inst: InstanceIn) -> VertexOut {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let normal_mat = mat3x3<f32>(inst.normal_0.xyz, inst.normal_1.xyz, inst.normal_2.xyz);

    let world = model * vec4<f32>(v.position, 1.0);
    let view_row2 = vec4<f32>(frame.view[0].z, frame.view[1].z, frame.view[2].z, frame.view[3].z);

    var out: VertexOut;
    out.clip_pos = frame.view_proj * world;
    out.world_pos = world.xyz;
    out.world_normal = normalize(normal_mat * v.normal);
    out.uv = v.uv;
    out.world_tangent = vec4<f32>(normalize(normal_mat * v.tangent.xyz), v.tangent.w);
    out.view_depth = -dot(view_row2, world);
    return out;
}

fn sample_csm_shadow(
    world_pos: vec3<f32>,
    geo_normal: vec3<f32>,
    sun_dir: vec3<f32>,
    view_depth: f32,
) -> f32 {
    var cascade_idx: i32 = 2;
    var texel_world: f32 = frame.cascade_texel_world.z;
    if (view_depth < frame.cascade_splits.x) {
        cascade_idx = 0;
        texel_world = frame.cascade_texel_world.x;
    } else if (view_depth < frame.cascade_splits.y) {
        cascade_idx = 1;
        texel_world = frame.cascade_texel_world.y;
    }

    let cascade_vp = frame.cascade_view_proj[cascade_idx];
    let ndotl = clamp(dot(geo_normal, sun_dir), 0.0, 1.0);
    let biased_pos = world_pos + geo_normal * (texel_world * mix(1.5, 0.5, ndotl));

    let light_clip = cascade_vp * vec4<f32>(biased_pos, 1.0);
    let ndc = light_clip.xyz / max(light_clip.w, 1e-6);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z - frame.sun_color.w;

    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || depth < 0.0 || depth > 1.0) {
        return 1.0;
    }

    let texel = frame.cascade_texel_world.w;
    if (cascade_idx == 0) {
        var visibility = 0.0;
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let offset = vec2<f32>(f32(dx), f32(dy)) * texel;
                visibility = visibility + textureSampleCompareLevel(
                    shadow_map,
                    shadow_sampler,
                    uv + offset,
                    0,
                    depth,
                );
            }
        }
        return visibility * (1.0 / 9.0);
    }

    let half_texel = texel * 0.5;
    var visibility = textureSampleCompareLevel(
        shadow_map,
        shadow_sampler,
        uv + vec2<f32>(-half_texel, -half_texel),
        cascade_idx,
        depth,
    );
    visibility = visibility + textureSampleCompareLevel(
        shadow_map,
        shadow_sampler,
        uv + vec2<f32>(half_texel, -half_texel),
        cascade_idx,
        depth,
    );
    visibility = visibility + textureSampleCompareLevel(
        shadow_map,
        shadow_sampler,
        uv + vec2<f32>(-half_texel, half_texel),
        cascade_idx,
        depth,
    );
    visibility = visibility + textureSampleCompareLevel(
        shadow_map,
        shadow_sampler,
        uv + vec2<f32>(half_texel, half_texel),
        cascade_idx,
        depth,
    );
    return visibility * 0.25;
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let flags = material.texture_flags.x;
    var base = material.base_color;
    if ((flags & 1u) != 0u) {
        base = base * textureSample(albedo_tex, mat_sampler, in.uv);
    }
    // #ifdef ALPHA_TEST
    if (material.emissive_alpha.w > 0.0 && base.a < material.emissive_alpha.w) {
        discard;
    }
    // #endif

    var geo_n = normalize(in.world_normal);
    if (!front_facing) {
        geo_n = -geo_n;
    }
    var n = geo_n;
    if ((flags & 2u) != 0u) {
        let normal_sample = textureSample(normal_tex, mat_sampler, in.uv);
        let t = normalize(in.world_tangent.xyz);
        let b = cross(n, t) * in.world_tangent.w;
        let map_n = normal_sample.xyz * 2.0 - vec3<f32>(1.0);
        let scaled = vec3<f32>(map_n.xy * material.mr_params.z, map_n.z);
        n = normalize(mat3x3<f32>(t, b, n) * scaled);
    }

    var metallic = clamp(material.mr_params.x, 0.0, 1.0);
    var roughness = clamp(material.mr_params.y, 0.04, 1.0);
    if ((flags & 4u) != 0u) {
        let mr_sample = textureSample(mr_tex, mat_sampler, in.uv);
        roughness = clamp(roughness * mr_sample.g, 0.04, 1.0);
        metallic = clamp(metallic * mr_sample.b, 0.0, 1.0);
    }

    var emissive = material.emissive_alpha.xyz;
    if ((flags & 8u) != 0u) {
        emissive = emissive * textureSample(emissive_tex, mat_sampler, in.uv).rgb;
    }

    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let n_dot_v = max(dot(n, v), 1e-4);
    let f0 = mix(vec3<f32>(0.04), base.rgb, metallic);
    let a = roughness * roughness;
    let a2 = a * a;
    let r_k = roughness + 1.0;
    let k_direct = (r_k * r_k) * 0.125;
    let g1_v = n_dot_v / max(n_dot_v * (1.0 - k_direct) + k_direct, 1e-6);
    let diffuse_base = base.rgb * ((1.0 - metallic) / PI);

    let sun_dir = frame.sun_dir_intensity.xyz;
    let sun_n_dot_l = dot(n, sun_dir);
    var lo = vec3<f32>(0.0);
    if (sun_n_dot_l > 0.0 && frame.sun_dir_intensity.w > 0.0) {
        var shadow = 1.0;
        if (in.view_depth < frame.cascade_splits.z) {
            shadow = sample_csm_shadow(in.world_pos, geo_n, sun_dir, in.view_depth);
        }
        let sun_radiance = frame.sun_color.rgb * frame.sun_dir_intensity.w * shadow;
        lo = eval_direct_pbr_precomputed(
            n, v, sun_dir, sun_n_dot_l, n_dot_v, g1_v, a2, k_direct, f0, diffuse_base, sun_radiance,
        );
    }

    if (frame.cluster_counts.w > 0u) {
        let cluster_idx = cluster_index_from_frag(in.clip_pos.xy, in.view_depth, frame.cluster_params);
        let count = min(cluster_counts[cluster_idx], MAX_LIGHTS_PER_CLUSTER);
        let base_offset = cluster_idx * MAX_LIGHTS_PER_CLUSTER;
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            let light_idx = cluster_indices[base_offset + i];
            let light = lights[light_idx];
            let to_light = light.position_type.xyz - in.world_pos;
            let dist_sq = dot(to_light, to_light);
            let range = max(light.direction_range.w, 0.01);
            let range_sq = range * range;
            if (dist_sq >= range_sq) {
                continue;
            }
            let dist = sqrt(dist_sq);
            let l = to_light / max(dist, 1e-4);
            let n_dot_l = dot(n, l);
            if (n_dot_l <= 0.0) {
                continue;
            }
            let ratio_sq = dist_sq / range_sq;
            let atten_ratio = clamp(1.0 - ratio_sq * ratio_sq, 0.0, 1.0);
            var atten = (atten_ratio * atten_ratio) / (dist_sq + 1.0);
            if (light.position_type.w > 0.5) {
                let cos_theta = dot(-l, light.direction_range.xyz);
                let spot = clamp(
                    (cos_theta - light.spot_angles.y) / max(light.spot_angles.x - light.spot_angles.y, 1e-4),
                    0.0,
                    1.0,
                );
                atten = atten * spot * spot;
            }
            let radiance = light.color_intensity.rgb * light.color_intensity.w * atten;
            lo = lo + eval_direct_pbr_precomputed(
                n, v, l, n_dot_l, n_dot_v, g1_v, a2, k_direct, f0, diffuse_base, radiance,
            );
        }
    }

    let f_ibl = fresnel_schlick_roughness(n_dot_v, f0, roughness);
    let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic);
    let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, n, 0.0).rgb;
    let r = reflect(-v, n);
    let max_mip = f32(max(textureNumLevels(ibl_prefilter), 1u) - 1u);
    let prefiltered = textureSampleLevel(ibl_prefilter, ibl_sampler, r, roughness * max_mip).rgb;
    let brdf = textureSampleLevel(ibl_brdf_lut, ibl_sampler, vec2<f32>(n_dot_v, roughness), 0.0).rg;

    let ibl_diffuse = irradiance * base.rgb * kd_ibl;
    let ibl_spec = prefiltered * (f_ibl * brdf.x + vec3<f32>(brdf.y));
    let ambient = (ibl_diffuse + ibl_spec) * frame.ambient_color.w + frame.ambient_color.rgb * base.rgb * 0.03;

    return vec4<f32>(ambient + lo + emissive, base.a);
}
"#;

pub const WGSL_SHADOW: &str = r#"
struct ShadowCascadeUniforms {
    light_view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> cascade: ShadowCascadeUniforms;

struct ShadowVertexIn {
    @location(0) position: vec3<f32>,
};

struct ShadowInstanceIn {
    @location(4) model_0: vec4<f32>,
    @location(5) model_1: vec4<f32>,
    @location(6) model_2: vec4<f32>,
    @location(7) model_3: vec4<f32>,
};

@vertex
fn vs_shadow(v: ShadowVertexIn, inst: ShadowInstanceIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    return cascade.light_view_proj * model * vec4<f32>(v.position, 1.0);
}
"#;

pub const WGSL_LIGHT_CULL: &str = r#"
// #import "mani::cluster_config"

struct ClusterCullUniforms {
    inv_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    screen_near_far: vec4<f32>,
    counts: vec4<u32>,
};

struct GpuLight {
    position_type: vec4<f32>,
    color_intensity: vec4<f32>,
    direction_range: vec4<f32>,
    spot_angles: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cull: ClusterCullUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2) var<storage, read_write> cluster_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> cluster_counts: array<u32>;

fn unproject_view(ndc_xy: vec2<f32>) -> vec3<f32> {
    let clip = vec4<f32>(ndc_xy, 1.0, 1.0);
    let view = cull.inv_proj * clip;
    return view.xyz / max(abs(view.w), 1e-6);
}

fn intersect_ray_z_plane(dir: vec3<f32>, z_plane: f32) -> vec3<f32> {
    let denom = select(dir.z, -1e-6, abs(dir.z) < 1e-6);
    return dir * (z_plane / denom);
}

fn sphere_intersects_aabb(center: vec3<f32>, radius: f32, aabb_min: vec3<f32>, aabb_max: vec3<f32>) -> bool {
    let closest = clamp(center, aabb_min, aabb_max);
    let delta = center - closest;
    return dot(delta, delta) <= radius * radius;
}

var<workgroup> shared_lights: array<vec4<f32>, 64>;

@compute @workgroup_size(4, 4, 4)
fn cs_cull_lights(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    let in_bounds = gid.x < CLUSTER_X && gid.y < CLUSTER_Y && gid.z < CLUSTER_Z;
    let cluster_idx = (gid.z * CLUSTER_Y + gid.y) * CLUSTER_X + gid.x;

    var aabb_min = vec3<f32>(0.0);
    var aabb_max = vec3<f32>(0.0);
    if (in_bounds) {
        let near = max(cull.screen_near_far.z, 1e-4);
        let far = max(cull.screen_near_far.w, near + 1e-3);

        let tile_min_uv = vec2<f32>(f32(gid.x) / f32(CLUSTER_X), f32(gid.y) / f32(CLUSTER_Y));
        let tile_max_uv = vec2<f32>(f32(gid.x + 1u) / f32(CLUSTER_X), f32(gid.y + 1u) / f32(CLUSTER_Y));

        let ndc_min = vec2<f32>(tile_min_uv.x * 2.0 - 1.0, 1.0 - tile_max_uv.y * 2.0);
        let ndc_max = vec2<f32>(tile_max_uv.x * 2.0 - 1.0, 1.0 - tile_min_uv.y * 2.0);

        let ray_min = unproject_view(ndc_min);
        let ray_max = unproject_view(ndc_max);

        let z_near = -near * pow(far / near, f32(gid.z) / f32(CLUSTER_Z));
        let z_far = -near * pow(far / near, f32(gid.z + 1u) / f32(CLUSTER_Z));

        let p0 = intersect_ray_z_plane(ray_min, z_near);
        let p1 = intersect_ray_z_plane(ray_min, z_far);
        let p2 = intersect_ray_z_plane(ray_max, z_near);
        let p3 = intersect_ray_z_plane(ray_max, z_far);

        aabb_min = min(min(p0, p1), min(p2, p3));
        aabb_max = max(max(p0, p1), max(p2, p3));
    }

    let light_total = cull.counts.w;
    let base_offset = cluster_idx * MAX_LIGHTS_PER_CLUSTER;
    var visible_count: u32 = 0u;

    for (var batch_start: u32 = 0u; batch_start < light_total; batch_start = batch_start + 64u) {
        let load_idx = batch_start + local_idx;
        if (load_idx < light_total) {
            let light = lights[load_idx];
            let view_pos = (cull.view * vec4<f32>(light.position_type.xyz, 1.0)).xyz;
            let radius = max(light.direction_range.w, 0.01);
            shared_lights[local_idx] = vec4<f32>(view_pos, radius);
        }
        workgroupBarrier();

        let batch_count = min(64u, light_total - batch_start);
        if (in_bounds && visible_count < MAX_LIGHTS_PER_CLUSTER) {
            for (var j: u32 = 0u; j < batch_count; j = j + 1u) {
                let sl = shared_lights[j];
                if (sphere_intersects_aabb(sl.xyz, sl.w, aabb_min, aabb_max)) {
                    cluster_indices[base_offset + visible_count] = batch_start + j;
                    visible_count = visible_count + 1u;
                    if (visible_count >= MAX_LIGHTS_PER_CLUSTER) {
                        break;
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if (in_bounds) {
        cluster_counts[cluster_idx] = visible_count;
    }
}
"#;

pub const WGSL_SKYBOX: &str = r#"
// #import "mani::pbr_common"

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var env_map: texture_cube<f32>;
@group(0) @binding(2) var env_sampler: sampler;

struct SkyboxOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ray_dir: vec3<f32>,
};

@vertex
fn vs_skybox(@builtin(vertex_index) vid: u32) -> SkyboxOut {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = 1.0 - f32(vid & 2u) * 2.0;
    let world_far = frame.inv_view_proj * vec4<f32>(x, y, 1.0, 1.0);
    let far_pos = world_far.xyz / max(abs(world_far.w), 1e-6);

    var out: SkyboxOut;
    out.pos = vec4<f32>(x, y, 1.0, 1.0);
    out.ray_dir = far_pos - frame.camera_pos.xyz;
    return out;
}

@fragment
fn fs_skybox(in: SkyboxOut) -> @location(0) vec4<f32> {
    let dir = normalize(in.ray_dir);
    let rgb = textureSampleLevel(env_map, env_sampler, dir, 0.0).rgb * frame.ambient_color.w;
    return vec4<f32>(rgb, 1.0);
}
"#;

pub const WGSL_POST_AGX: &str = r#"
// #import "mani::fullscreen"
// #import "mani::tonemap"

struct TonemapUniforms {
    exposure: f32,
    vignette_strength: f32,
    vignette_radius: f32,
    _pad: f32,
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;
@group(0) @binding(2) var<uniform> params: TonemapUniforms;

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(input_tex, input_sampler, in.uv);
    var color = hdr.rgb * max(params.exposure, 0.0);

    if (params.vignette_strength > 0.0) {
        let centered = in.uv - vec2<f32>(0.5);
        let dist = length(centered);
        let vig = smoothstep(params.vignette_radius, params.vignette_radius + 0.45, dist);
        color = color * (1.0 - vig * params.vignette_strength);
    }

    let mapped = tonemap_agx(color);
    return vec4<f32>(mapped, hdr.a);
}
"#;

pub const WGSL_SKINNING: &str = r#"
// Packed 48-byte StaticVertex layout matching Rust StaticVertex without vec3 padding.
struct RawVertex {
    px: f32, py: f32, pz: f32,
    nx: f32, ny: f32, nz: f32,
    u: f32, v: f32,
    tx: f32, ty: f32, tz: f32, tw: f32,
};

// Packed 24-byte SkinWeights layout matching Rust SkinWeights ([u16; 4] + [f32; 4]).
struct RawSkinWeights {
    j01: u32,
    j23: u32,
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
};

struct SkinParams {
    vertex_count: u32,
    bone_count: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: SkinParams;
@group(0) @binding(1) var<storage, read> src_vertices: array<RawVertex>;
@group(0) @binding(2) var<storage, read> skin_weights: array<RawSkinWeights>;
@group(0) @binding(3) var<storage, read> bone_matrices: array<mat4x4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst_vertices: array<RawVertex>;

@compute @workgroup_size(64)
fn cs_skin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.vertex_count) {
        return;
    }

    let v = src_vertices[idx];
    let sw = skin_weights[idx];
    let max_bone = max(params.bone_count, 1u) - 1u;

    let j0 = min(sw.j01 & 0xFFFFu, max_bone);
    let j1 = min(sw.j01 >> 16u, max_bone);
    let j2 = min(sw.j23 & 0xFFFFu, max_bone);
    let j3 = min(sw.j23 >> 16u, max_bone);

    let m = bone_matrices[j0] * sw.w0
        + bone_matrices[j1] * sw.w1
        + bone_matrices[j2] * sw.w2
        + bone_matrices[j3] * sw.w3;

    let pos = (m * vec4<f32>(v.px, v.py, v.pz, 1.0)).xyz;
    let rot = mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz);
    let n = normalize(rot * vec3<f32>(v.nx, v.ny, v.nz));
    let t = normalize(rot * vec3<f32>(v.tx, v.ty, v.tz));

    dst_vertices[idx] = RawVertex(
        pos.x, pos.y, pos.z,
        n.x, n.y, n.z,
        v.u, v.v,
        t.x, t.y, t.z, v.tw,
    );
}
"#;

pub const WGSL_IBL_SKY: &str = r#"
// #import "mani::fullscreen"

struct SkyBakeUniforms {
    zenith_color: vec4<f32>,
    horizon_color: vec4<f32>,
    ground_color: vec4<f32>,
    sun_dir_face: vec4<f32>,
    sun_color_roughness: vec4<f32>,
};

@group(0) @binding(0) var<uniform> bake: SkyBakeUniforms;

fn cubemap_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let st = uv * 2.0 - vec2<f32>(1.0);
    let x = st.x;
    let y = -st.y;
    switch (face) {
        case 0u: { return normalize(vec3<f32>(1.0, y, -x)); }
        case 1u: { return normalize(vec3<f32>(-1.0, y, x)); }
        case 2u: { return normalize(vec3<f32>(x, 1.0, -y)); }
        case 3u: { return normalize(vec3<f32>(x, -1.0, y)); }
        case 4u: { return normalize(vec3<f32>(x, y, 1.0)); }
        default: { return normalize(vec3<f32>(-x, y, -1.0)); }
    }
}

@fragment
fn fs_sky_face(in: FullscreenOut) -> @location(0) vec4<f32> {
    let face = u32(bake.sun_dir_face.w + 0.5);
    let dir = cubemap_dir(face, in.uv);

    var sky: vec3<f32>;
    if (dir.y >= 0.0) {
        let t = pow(clamp(dir.y, 0.0, 1.0), 0.5);
        sky = mix(bake.horizon_color.rgb, bake.zenith_color.rgb, t);
    } else {
        let t = pow(clamp(-dir.y, 0.0, 1.0), 0.6);
        sky = mix(bake.horizon_color.rgb, bake.ground_color.rgb, t);
    }

    let sun_dir = normalize(bake.sun_dir_face.xyz);
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let sun_glow = pow(sun_dot, 64.0) * 0.6 + smoothstep(0.9985, 0.9997, sun_dot) * 8.0;
    sky = sky + bake.sun_color_roughness.rgb * sun_glow;
    return vec4<f32>(sky, 1.0);
}
"#;

pub const WGSL_IBL_IRRADIANCE: &str = r#"
// #import "mani::fullscreen"

const PI: f32 = 3.14159265359;

struct FaceUniforms {
    face: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    roughness: f32,
    _pad3: f32,
    _pad4: f32,
    _pad5: f32,
};

@group(0) @binding(0) var<uniform> params: FaceUniforms;
@group(0) @binding(1) var env_map: texture_cube<f32>;
@group(0) @binding(2) var env_sampler: sampler;

fn cubemap_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let st = uv * 2.0 - vec2<f32>(1.0);
    let x = st.x;
    let y = -st.y;
    switch (face) {
        case 0u: { return normalize(vec3<f32>(1.0, y, -x)); }
        case 1u: { return normalize(vec3<f32>(-1.0, y, x)); }
        case 2u: { return normalize(vec3<f32>(x, 1.0, -y)); }
        case 3u: { return normalize(vec3<f32>(x, -1.0, y)); }
        case 4u: { return normalize(vec3<f32>(x, y, 1.0)); }
        default: { return normalize(vec3<f32>(-x, y, -1.0)); }
    }
}

@fragment
fn fs_irradiance_face(in: FullscreenOut) -> @location(0) vec4<f32> {
    let n = cubemap_dir(params.face, in.uv);
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.y) > 0.99);
    let right = normalize(cross(up, n));
    let tangent_up = cross(n, right);

    var irradiance = vec3<f32>(0.0);
    var sample_count = 0.0;
    let phi_steps = 24u;
    let theta_steps = 8u;
    let d_phi = (2.0 * PI) / f32(phi_steps);
    let d_theta = (0.5 * PI) / f32(theta_steps);

    for (var pi_idx: u32 = 0u; pi_idx < phi_steps; pi_idx = pi_idx + 1u) {
        let phi = (f32(pi_idx) + 0.5) * d_phi;
        let cos_phi = cos(phi);
        let sin_phi = sin(phi);
        for (var ti_idx: u32 = 0u; ti_idx < theta_steps; ti_idx = ti_idx + 1u) {
            let theta = (f32(ti_idx) + 0.5) * d_theta;
            let sin_t = sin(theta);
            let cos_t = cos(theta);
            let tangent_dir = vec3<f32>(sin_t * cos_phi, sin_t * sin_phi, cos_t);
            let sample_dir = tangent_dir.x * right + tangent_dir.y * tangent_up + tangent_dir.z * n;
            irradiance = irradiance + textureSampleLevel(env_map, env_sampler, sample_dir, 0.0).rgb * cos_t * sin_t;
            sample_count = sample_count + 1.0;
        }
    }
    irradiance = PI * irradiance / max(sample_count, 1.0);
    return vec4<f32>(irradiance, 1.0);
}
"#;

pub const WGSL_IBL_PREFILTER: &str = r#"
// #import "mani::fullscreen"

const PI: f32 = 3.14159265359;

struct FaceUniforms {
    face: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    roughness: f32,
    _pad3: f32,
    _pad4: f32,
    _pad5: f32,
};

@group(0) @binding(0) var<uniform> params: FaceUniforms;
@group(0) @binding(1) var env_map: texture_cube<f32>;
@group(0) @binding(2) var env_sampler: sampler;

fn cubemap_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let st = uv * 2.0 - vec2<f32>(1.0);
    let x = st.x;
    let y = -st.y;
    switch (face) {
        case 0u: { return normalize(vec3<f32>(1.0, y, -x)); }
        case 1u: { return normalize(vec3<f32>(-1.0, y, x)); }
        case 2u: { return normalize(vec3<f32>(x, 1.0, -y)); }
        case 3u: { return normalize(vec3<f32>(x, -1.0, y)); }
        case 4u: { return normalize(vec3<f32>(x, y, 1.0)); }
        default: { return normalize(vec3<f32>(-x, y, -1.0)); }
    }
}

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = (bits_in << 16u) | (bits_in >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));

    let h = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) >= 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return normalize(tangent * h.x + bitangent * h.y + n * h.z);
}

@fragment
fn fs_prefilter_face(in: FullscreenOut) -> @location(0) vec4<f32> {
    let n = cubemap_dir(params.face, in.uv);
    let v = n;
    let sample_count = 64u;
    var prefiltered = vec3<f32>(0.0);
    var total_weight = 0.0;

    for (var i: u32 = 0u; i < sample_count; i = i + 1u) {
        let xi = hammersley(i, sample_count);
        let h = importance_sample_ggx(xi, n, params.roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);
        let n_dot_l = max(dot(n, l), 0.0);
        if (n_dot_l > 0.0) {
            prefiltered = prefiltered + textureSampleLevel(env_map, env_sampler, l, 0.0).rgb * n_dot_l;
            total_weight = total_weight + n_dot_l;
        }
    }
    return vec4<f32>(prefiltered / max(total_weight, 1e-4), 1.0);
}
"#;

pub const WGSL_IBL_BRDF_LUT: &str = r#"
// #import "mani::fullscreen"

const PI: f32 = 3.14159265359;

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = (bits_in << 16u) | (bits_in >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let h = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) >= 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return normalize(tangent * h.x + bitangent * h.y + n * h.z);
}

fn geometry_schlick_ibl(n_dot_v: f32, roughness: f32) -> f32 {
    let k = (roughness * roughness) / 2.0;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-6);
}

fn geometry_smith_ibl(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ibl(n_dot_v, roughness) * geometry_schlick_ibl(n_dot_l, roughness);
}

@fragment
fn fs_brdf_lut(in: FullscreenOut) -> @location(0) vec4<f32> {
    let n_dot_v = max(in.uv.x, 1e-4);
    let roughness = clamp(in.uv.y, 0.04, 1.0);
    let v = vec3<f32>(sqrt(max(1.0 - n_dot_v * n_dot_v, 0.0)), 0.0, n_dot_v);
    let n = vec3<f32>(0.0, 0.0, 1.0);

    var a_acc = 0.0;
    var b_acc = 0.0;
    let sample_count = 64u;
    for (var i: u32 = 0u; i < sample_count; i = i + 1u) {
        let xi = hammersley(i, sample_count);
        let h = importance_sample_ggx(xi, n, roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);
        let n_dot_l = max(l.z, 0.0);
        let n_dot_h = max(h.z, 0.0);
        let v_dot_h = max(dot(v, h), 0.0);
        if (n_dot_l > 0.0) {
            let g = geometry_smith_ibl(n_dot_v, n_dot_l, roughness);
            let g_vis = (g * v_dot_h) / max(n_dot_h * n_dot_v, 1e-5);
            let fc = pow(1.0 - v_dot_h, 5.0);
            a_acc = a_acc + (1.0 - fc) * g_vis;
            b_acc = b_acc + fc * g_vis;
        }
    }
    return vec4<f32>(a_acc / f32(sample_count), b_acc / f32(sample_count), 0.0, 1.0);
}
"#;

pub const WGSL_IBL_EQUIRECT: &str = r#"
// #import "mani::fullscreen"

const PI: f32 = 3.14159265359;

struct FaceUniforms {
    face: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    roughness: f32,
    _pad3: f32,
    _pad4: f32,
    _pad5: f32,
};

@group(0) @binding(0) var<uniform> params: FaceUniforms;
@group(0) @binding(1) var equirect_tex: texture_2d<f32>;
@group(0) @binding(2) var equirect_sampler: sampler;

fn cubemap_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let st = uv * 2.0 - vec2<f32>(1.0);
    let x = st.x;
    let y = -st.y;
    switch (face) {
        case 0u: { return normalize(vec3<f32>(1.0, y, -x)); }
        case 1u: { return normalize(vec3<f32>(-1.0, y, x)); }
        case 2u: { return normalize(vec3<f32>(x, 1.0, -y)); }
        case 3u: { return normalize(vec3<f32>(x, -1.0, y)); }
        case 4u: { return normalize(vec3<f32>(x, y, 1.0)); }
        default: { return normalize(vec3<f32>(-x, y, -1.0)); }
    }
}

@fragment
fn fs_equirect_face(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dir = cubemap_dir(params.face, in.uv);
    let u = atan2(dir.z, dir.x) / (2.0 * PI) + 0.5;
    let v = acos(clamp(dir.y, -1.0, 1.0)) / PI;
    let rgb = textureSampleLevel(equirect_tex, equirect_sampler, vec2<f32>(u, v), 0.0).rgb;
    return vec4<f32>(rgb, 1.0);
}
"#;

pub const WGSL_POST_BLOOM_EXTRACT: &str = r#"
// #import "mani::fullscreen"

struct BloomUniforms {
    threshold: f32,
    knee: f32,
    intensity: f32,
    radius: f32,
    inv_width: f32,
    inv_height: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;
@group(0) @binding(2) var<uniform> params: BloomUniforms;

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let color = textureSample(input_tex, input_sampler, in.uv).rgb;
    let brightness = max(color.r, max(color.g, color.b));
    let knee = max(params.knee, 1e-4);
    let soft = clamp(brightness - params.threshold + knee, 0.0, 2.0 * knee);
    let soft_contrib = (soft * soft) / (4.0 * knee);
    let contrib = max(soft_contrib, brightness - params.threshold);
    let weight = contrib / max(brightness, 1e-4);
    return vec4<f32>(max(color * weight, vec3<f32>(0.0)), 1.0);
}
"#;

pub const WGSL_POST_BLOOM_DOWNSAMPLE: &str = r#"
// #import "mani::fullscreen"

struct BloomUniforms {
    threshold: f32,
    knee: f32,
    intensity: f32,
    radius: f32,
    inv_width: f32,
    inv_height: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;
@group(0) @binding(2) var<uniform> params: BloomUniforms;

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let half_pixel = vec2<f32>(params.inv_width, params.inv_height) * max(params.radius, 0.5);
    var sum = textureSample(input_tex, input_sampler, in.uv).rgb * 4.0;
    sum = sum + textureSample(input_tex, input_sampler, in.uv - half_pixel).rgb;
    sum = sum + textureSample(input_tex, input_sampler, in.uv + half_pixel).rgb;
    sum = sum + textureSample(input_tex, input_sampler, in.uv + vec2<f32>(half_pixel.x, -half_pixel.y)).rgb;
    sum = sum + textureSample(input_tex, input_sampler, in.uv + vec2<f32>(-half_pixel.x, half_pixel.y)).rgb;
    return vec4<f32>(sum / 8.0, 1.0);
}
"#;

pub const WGSL_POST_BLOOM_UPSAMPLE: &str = r#"
// #import "mani::fullscreen"

struct BloomUniforms {
    threshold: f32,
    knee: f32,
    intensity: f32,
    radius: f32,
    inv_width: f32,
    inv_height: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;
@group(0) @binding(2) var<uniform> params: BloomUniforms;

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let hp = vec2<f32>(params.inv_width, params.inv_height) * max(params.radius, 0.5);
    var sum = textureSample(input_tex, input_sampler, in.uv + vec2<f32>(-hp.x * 2.0, 0.0)).rgb;
    sum = sum + textureSample(input_tex, input_sampler, in.uv + vec2<f32>(-hp.x, hp.y)).rgb * 2.0;
    sum = sum + textureSample(input_tex, input_sampler, in.uv + vec2<f32>(0.0, hp.y * 2.0)).rgb;
    sum = sum + textureSample(input_tex, input_sampler, in.uv + vec2<f32>(hp.x, hp.y)).rgb * 2.0;
    sum = sum + textureSample(input_tex, input_sampler, in.uv + vec2<f32>(hp.x * 2.0, 0.0)).rgb;
    sum = sum + textureSample(input_tex, input_sampler, in.uv + vec2<f32>(hp.x, -hp.y)).rgb * 2.0;
    sum = sum + textureSample(input_tex, input_sampler, in.uv + vec2<f32>(0.0, -hp.y * 2.0)).rgb;
    sum = sum + textureSample(input_tex, input_sampler, in.uv + vec2<f32>(-hp.x, -hp.y)).rgb * 2.0;
    return vec4<f32>(sum / 12.0, 1.0);
}
"#;

pub const WGSL_POST_BLOOM_COMPOSITE: &str = r#"
// #import "mani::fullscreen"

struct BloomUniforms {
    threshold: f32,
    knee: f32,
    intensity: f32,
    radius: f32,
    inv_width: f32,
    inv_height: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var bloom_tex: texture_2d<f32>;
@group(0) @binding(2) var input_sampler: sampler;
@group(0) @binding(3) var<uniform> params: BloomUniforms;

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let scene = textureSample(scene_tex, input_sampler, in.uv);
    let bloom = textureSample(bloom_tex, input_sampler, in.uv).rgb;
    return vec4<f32>(scene.rgb + bloom * max(params.intensity, 0.0), scene.a);
}
"#;

pub const WGSL_POST_DOF: &str = r#"
// #import "mani::fullscreen"

struct DofUniforms {
    focus_distance: f32,
    focus_range: f32,
    max_blur: f32,
    near: f32,
    far: f32,
    inv_width: f32,
    inv_height: f32,
    has_depth: u32,
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var input_sampler: sampler;
@group(0) @binding(3) var<uniform> params: DofUniforms;

const DOF_TAPS: array<vec2<f32>, 16> = array<vec2<f32>, 16>(
    vec2<f32>(-0.184343, 0.168872),
    vec2<f32>(0.030908, -0.352200),
    vec2<f32>(0.263442, 0.343654),
    vec2<f32>(-0.492363, -0.087058),
    vec2<f32>(0.471710, -0.299983),
    vec2<f32>(-0.159751, 0.591168),
    vec2<f32>(-0.311912, -0.583276),
    vec2<f32>(0.692857, 0.141240),
    vec2<f32>(-0.649927, 0.374292),
    vec2<f32>(0.264301, -0.745081),
    vec2<f32>(0.317717, 0.765869),
    vec2<f32>(-0.840724, -0.207807),
    vec2<f32>(0.795944, -0.422749),
    vec2<f32>(-0.369324, 0.859418),
    vec2<f32>(-0.303706, -0.919382),
    vec2<f32>(0.963038, 0.269367),
);

fn linearize_depth(depth: f32, near: f32, far: f32) -> f32 {
    let denom = max(far - depth * (far - near), 1e-4);
    return (near * far) / denom;
}

fn sample_coc(uv: vec2<f32>, dims: vec2<i32>, dims_f: vec2<f32>) -> f32 {
    if (params.has_depth != 0u) {
        let coord = clamp(vec2<i32>(uv * dims_f), vec2<i32>(0), dims - vec2<i32>(1));
        let raw_depth = textureLoad(depth_tex, coord, 0);
        let linear_d = linearize_depth(raw_depth, max(params.near, 1e-4), max(params.far, 1.0));
        return clamp(abs(linear_d - params.focus_distance) / max(params.focus_range, 1e-4), 0.0, 1.0);
    }
    let radial = length(uv - vec2<f32>(0.5)) * 2.0;
    return smoothstep(0.25, 0.85, radial);
}

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let center = textureSample(input_tex, input_sampler, in.uv);
    let dims = vec2<i32>(textureDimensions(depth_tex));
    let dims_f = vec2<f32>(dims);
    let center_coc = sample_coc(in.uv, dims, dims_f);
    let blur_px = center_coc * max(params.max_blur, 0.0);
    if (blur_px <= 0.1) {
        return center;
    }

    let scale = vec2<f32>(params.inv_width, params.inv_height) * blur_px;
    var accum = center.rgb;
    var total_weight = 1.0;

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let tap_uv = clamp(in.uv + DOF_TAPS[i] * scale, vec2<f32>(0.0), vec2<f32>(1.0));
        let tap_color = textureSampleLevel(input_tex, input_sampler, tap_uv, 0.0).rgb;
        let tap_coc = sample_coc(tap_uv, dims, dims_f);
        let w = mix(0.25, 1.0, tap_coc);
        accum = accum + tap_color * w;
        total_weight = total_weight + w;
    }

    return vec4<f32>(accum / total_weight, center.a);
}
"#;

pub const WGSL_POST_SSAO: &str = r#"
// #import "mani::fullscreen"

// #ifdef SSAO_COMPOSITE
@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var ao_tex: texture_2d<f32>;
@group(0) @binding(2) var input_sampler: sampler;

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let color = textureSample(input_tex, input_sampler, in.uv);
    let ao = textureSample(ao_tex, input_sampler, in.uv).r;
    return vec4<f32>(color.rgb * ao, color.a);
}
// #endif

// #ifndef SSAO_COMPOSITE
struct SsaoUniforms {
    radius: f32,
    bias: f32,
    intensity: f32,
    power: f32,
    inv_width: f32,
    inv_height: f32,
    has_depth: u32,
    _pad: u32,
};

@group(0) @binding(0) var depth_tex: texture_depth_2d;
@group(0) @binding(1) var<uniform> params: SsaoUniforms;

const SSAO_KERNEL: array<vec2<f32>, 16> = array<vec2<f32>, 16>(
    vec2<f32>(0.028871, 0.011959),
    vec2<f32>(0.035870, 0.086597),
    vec2<f32>(-0.059794, 0.144356),
    vec2<f32>(-0.202098, 0.083712),
    vec2<f32>(-0.259840, -0.107629),
    vec2<f32>(-0.131522, -0.317522),
    vec2<f32>(0.155465, -0.375325),
    vec2<f32>(0.433068, -0.179383),
    vec2<f32>(0.490810, 0.203299),
    vec2<f32>(0.227175, 0.548448),
    vec2<f32>(-0.251135, 0.606294),
    vec2<f32>(-0.664037, 0.275053),
    vec2<f32>(-0.721779, -0.298970),
    vec2<f32>(-0.322827, -0.779373),
    vec2<f32>(0.346806, -0.837263),
    vec2<f32>(0.895006, -0.370724),
);

fn load_depth_clamped(uv: vec2<f32>, dims: vec2<i32>, dims_f: vec2<f32>) -> f32 {
    let coord = clamp(vec2<i32>(uv * dims_f), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(depth_tex, coord, 0);
}

fn interleaved_noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    if (params.has_depth == 0u) {
        return vec4<f32>(1.0);
    }

    let dims = vec2<i32>(textureDimensions(depth_tex));
    let dims_f = vec2<f32>(dims);
    let center_d = load_depth_clamped(in.uv, dims, dims_f);
    if (center_d >= 0.9999) {
        return vec4<f32>(1.0);
    }

    let texel = vec2<f32>(params.inv_width, params.inv_height);
    let dx = load_depth_clamped(in.uv + vec2<f32>(texel.x, 0.0), dims, dims_f) - center_d;
    let dy = load_depth_clamped(in.uv + vec2<f32>(0.0, texel.y), dims, dims_f) - center_d;
    let normal = normalize(vec3<f32>(-dx, -dy, max(texel.x, texel.y)));

    let base_angle = interleaved_noise(in.pos.xy) * 6.2831853;
    let rot_c = cos(base_angle);
    let rot_s = sin(base_angle);
    let radius_uv = texel * max(params.radius * 16.0, 1.0);
    var occlusion = 0.0;

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let k = SSAO_KERNEL[i];
        let rotated = vec2<f32>(k.x * rot_c - k.y * rot_s, k.x * rot_s + k.y * rot_c);
        let offset = rotated * radius_uv;
        let sample_d = load_depth_clamped(in.uv + offset, dims, dims_f);
        let diff = center_d - sample_d;
        let range_check = smoothstep(0.0, 1.0, params.radius * 0.1 / max(abs(diff), 1e-5));
        let hemi = max(dot(normal, normalize(vec3<f32>(offset, max(diff, 1e-4)))), 0.0);
        if (diff > params.bias) {
            occlusion = occlusion + range_check * hemi;
        }
    }

    let ao_raw = clamp(1.0 - (occlusion * 0.0625) * max(params.intensity, 0.0), 0.0, 1.0);
    let ao = pow(ao_raw, max(params.power, 0.01));
    return vec4<f32>(ao, ao, ao, 1.0);
}
// #endif
"#;

pub const WGSL_POST_CHROMATIC_VIGNETTE: &str = r#"
// #import "mani::fullscreen"

struct ChromaticVignetteUniforms {
    chromatic_aberration: f32,
    vignette_intensity: f32,
    vignette_smoothness: f32,
    saturation: f32,
    contrast: f32,
    brightness: f32,
    exposure: f32,
    _pad: f32,
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;
@group(0) @binding(2) var<uniform> params: ChromaticVignetteUniforms;

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let centered = in.uv - vec2<f32>(0.5);
    let dist = length(centered);
    let dir = select(vec2<f32>(0.0), centered / dist, dist > 1e-5);
    let ca_offset = dir * dist * params.chromatic_aberration;

    let r = textureSample(input_tex, input_sampler, clamp(in.uv + ca_offset, vec2<f32>(0.0), vec2<f32>(1.0))).r;
    let g_sample = textureSample(input_tex, input_sampler, in.uv);
    let b = textureSample(input_tex, input_sampler, clamp(in.uv - ca_offset, vec2<f32>(0.0), vec2<f32>(1.0))).b;

    var color = vec3<f32>(r, g_sample.g, b) * max(params.exposure, 0.0);
    color = color + vec3<f32>(params.brightness);
    color = (color - vec3<f32>(0.5)) * params.contrast + vec3<f32>(0.5);

    let luma = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    color = mix(vec3<f32>(luma), color, params.saturation);

    if (params.vignette_intensity > 0.0) {
        let smooth_w = max(params.vignette_smoothness, 1e-3);
        let vig = smoothstep(0.5 - smooth_w * 0.5, 0.5 + smooth_w * 0.5, dist);
        color = color * (1.0 - vig * clamp(params.vignette_intensity, 0.0, 1.0));
    }

    return vec4<f32>(max(color, vec3<f32>(0.0)), g_sample.a);
}
"#;

pub const WGSL_POST_FOG: &str = r#"
// #import "mani::fullscreen"

struct FogUniforms {
    color: vec4<f32>,
    start: f32,
    end: f32,
    density: f32,
    near: f32,
    far: f32,
    _pad0: f32,
    mode: u32,
    has_depth: u32,
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var input_sampler: sampler;
@group(0) @binding(3) var<uniform> params: FogUniforms;

fn linearize_depth(depth: f32, near: f32, far: f32) -> f32 {
    let denom = max(far - depth * (far - near), 1e-4);
    return (near * far) / denom;
}

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let scene = textureSample(input_tex, input_sampler, in.uv);
    var dist = 0.0;
    if (params.has_depth != 0u) {
        let dims = vec2<i32>(textureDimensions(depth_tex));
        let coord = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
        let raw_depth = textureLoad(depth_tex, coord, 0);
        if (raw_depth >= 0.99999) {
            return scene;
        }
        dist = linearize_depth(raw_depth, max(params.near, 1e-4), max(params.far, 1.0));
    } else {
        dist = mix(params.start, params.end, clamp(1.0 - in.uv.y, 0.0, 1.0));
    }

    var factor = 0.0;
    switch (params.mode) {
        case 0u: {
            let span = max(params.end - params.start, 1e-4);
            factor = clamp((dist - params.start) / span, 0.0, 1.0);
        }
        case 1u: {
            factor = 1.0 - exp(-max(params.density, 0.0) * dist);
        }
        default: {
            let d = max(params.density, 0.0) * dist;
            factor = 1.0 - exp(-(d * d));
        }
    }

    let out_rgb = mix(scene.rgb, params.color.rgb, clamp(factor, 0.0, 1.0));
    return vec4<f32>(out_rgb, scene.a);
}
"#;

pub const WGSL_PARTICLE_3D: &str = r#"
struct ParticleUniforms {
    view_proj: mat4x4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    shape_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: ParticleUniforms;

struct ParticleInstanceIn {
    @location(0) position: vec3<f32>,
    @location(1) size: f32,
    @location(2) color: vec4<f32>,
};

struct ParticleOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: ParticleInstanceIn) -> ParticleOut {
    var corner = vec2<f32>(-0.5, -0.5);
    switch (vid) {
        case 0u: { corner = vec2<f32>(-0.5, -0.5); }
        case 1u: { corner = vec2<f32>(0.5, -0.5); }
        case 2u: { corner = vec2<f32>(0.5, 0.5); }
        case 3u: { corner = vec2<f32>(-0.5, -0.5); }
        case 4u: { corner = vec2<f32>(0.5, 0.5); }
        default: { corner = vec2<f32>(-0.5, 0.5); }
    }

    let world = inst.position
        + params.camera_right.xyz * (corner.x * inst.size)
        + params.camera_up.xyz * (corner.y * inst.size);

    var out: ParticleOut;
    out.clip_pos = params.view_proj * vec4<f32>(world, 1.0);
    out.local_uv = corner;
    out.color = inst.color;
    return out;
}

@fragment
fn fs_main(in: ParticleOut) -> @location(0) vec4<f32> {
    let p = in.local_uv;
    let r = length(p);
    var mask = 1.0;

    switch (params.shape_flags.x) {
        case 0u: {
            mask = 1.0 - smoothstep(0.45, 0.5, r);
        }
        case 1u: {
            mask = exp(-r * r * 12.0) * (1.0 - smoothstep(0.4, 0.5, r));
        }
        case 2u: {
            mask = 1.0;
        }
        case 3u: {
            mask = 1.0 - smoothstep(0.05, 0.1, abs(r - 0.38));
        }
        default: {
            let angle = atan2(p.y, p.x);
            let lobe = 0.28 + 0.18 * cos(5.0 * angle);
            mask = 1.0 - smoothstep(lobe - 0.04, lobe + 0.04, r);
        }
    }

    let alpha = in.color.a * mask;
    if (alpha <= 0.001) {
        discard;
    }
    return vec4<f32>(in.color.rgb, alpha);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_builtin_3d_shaders_compile_and_validate_with_naga() {
        let mut registry = ShaderRegistry::new();
        let ids = register_builtin_3d_shaders(&mut registry);

        let all = [
            ("mani::pbr", ids.pbr, 2),
            ("mani::shadow", ids.shadow, 1),
            ("mani::light_cull", ids.light_cull, 1),
            ("mani::skybox", ids.skybox, 2),
            ("mani::post_agx", ids.post_agx, 2),
            ("mani::skinning", ids.skinning, 1),
            ("mani::ibl_sky", ids.ibl_sky, 2),
            ("mani::ibl_equirect", ids.ibl_equirect, 2),
            ("mani::ibl_irradiance", ids.ibl_irradiance, 2),
            ("mani::ibl_prefilter", ids.ibl_prefilter, 2),
            ("mani::ibl_brdf_lut", ids.ibl_brdf_lut, 2),
            ("mani::post_bloom_extract", ids.post_bloom_extract, 2),
            ("mani::post_bloom_downsample", ids.post_bloom_downsample, 2),
            ("mani::post_bloom_upsample", ids.post_bloom_upsample, 2),
            ("mani::post_bloom_composite", ids.post_bloom_composite, 2),
            ("mani::post_dof", ids.post_dof, 2),
            ("mani::post_ssao", ids.post_ssao, 2),
            (
                "mani::post_chromatic_vignette",
                ids.post_chromatic_vignette,
                2,
            ),
            ("mani::post_fog", ids.post_fog, 2),
            ("mani::particle_3d", ids.particle_3d, 2),
        ];

        for (name, id, expected_entry_points) in all {
            let compiled = registry
                .compile(id, &[])
                .unwrap_or_else(|err| panic!("shader {name} failed naga validation: {err}"));
            assert_eq!(
                compiled.reflection.entry_points.len(),
                expected_entry_points,
                "shader {name} entry point count mismatch"
            );
        }

        for (name, id, defines) in [
            ("mani::pbr[ALPHA_TEST]", ids.pbr, &["ALPHA_TEST"][..]),
            (
                "mani::post_ssao[SSAO_COMPOSITE]",
                ids.post_ssao,
                &["SSAO_COMPOSITE"][..],
            ),
        ] {
            let compiled = registry
                .compile(id, defines)
                .unwrap_or_else(|err| panic!("shader {name} failed naga validation: {err}"));
            assert_eq!(
                compiled.reflection.entry_points.len(),
                2,
                "shader {name} entry point count mismatch"
            );
        }
    }
}
