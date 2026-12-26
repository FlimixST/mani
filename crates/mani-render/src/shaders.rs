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
    pub ibl_irradiance: ShaderId,
    pub ibl_prefilter: ShaderId,
    pub ibl_brdf_lut: ShaderId,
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
        ibl_irradiance: registry.register_source("mani::ibl_irradiance", WGSL_IBL_IRRADIANCE),
        ibl_prefilter: registry.register_source("mani::ibl_prefilter", WGSL_IBL_PREFILTER),
        ibl_brdf_lut: registry.register_source("mani::ibl_brdf_lut", WGSL_IBL_BRDF_LUT),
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
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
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
    let h = normalize(v + l);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let ndf = distribution_ggx(n_dot_h, roughness);
    let geom = geometry_smith(n_dot_v, n_dot_l, roughness);
    let fresnel = fresnel_schlick(h_dot_v, f0);

    let spec = (ndf * geom * fresnel) / max(4.0 * n_dot_v * n_dot_l, 1e-5);
    let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let diffuse = kd * albedo / PI;
    return (diffuse + spec) * radiance * n_dot_l;
}

fn cluster_index_from_frag(
    frag_xy: vec2<f32>,
    view_depth: f32,
    camera_params: vec4<f32>,
) -> u32 {
    let near = max(camera_params.x, 1e-4);
    let far = max(camera_params.y, near + 1e-3);
    let width = max(camera_params.z, 1.0);
    let height = max(camera_params.w, 1.0);

    let cx = u32(clamp(frag_xy.x / width * f32(CLUSTER_X), 0.0, f32(CLUSTER_X - 1u)));
    let cy = u32(clamp(frag_xy.y / height * f32(CLUSTER_Y), 0.0, f32(CLUSTER_Y - 1u)));
    let log_ratio = log(far / near);
    let z_norm = log(max(view_depth, near) / near) / max(log_ratio, 1e-5);
    let cz = u32(clamp(z_norm * f32(CLUSTER_Z), 0.0, f32(CLUSTER_Z - 1u)));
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
    let view_pos = frame.view * world;

    var out: VertexOut;
    out.clip_pos = frame.view_proj * world;
    out.world_pos = world.xyz;
    out.world_normal = normalize(normal_mat * v.normal);
    out.uv = v.uv;
    out.world_tangent = vec4<f32>(normalize(normal_mat * v.tangent.xyz), v.tangent.w);
    out.view_depth = -view_pos.z;
    return out;
}

fn sample_csm_shadow(world_pos: vec3<f32>, view_depth: f32) -> f32 {
    var cascade_idx: i32 = 2;
    if (view_depth < frame.cascade_splits.x) {
        cascade_idx = 0;
    } else if (view_depth < frame.cascade_splits.y) {
        cascade_idx = 1;
    }

    let light_clip = frame.cascade_view_proj[cascade_idx] * vec4<f32>(world_pos, 1.0);
    let ndc = light_clip.xyz / max(light_clip.w, 1e-6);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z - frame.sun_color.w;

    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || depth < 0.0 || depth > 1.0) {
        return 1.0;
    }

    let tex_size = vec2<f32>(textureDimensions(shadow_map));
    let texel = vec2<f32>(1.0) / max(tex_size, vec2<f32>(1.0));
    var visibility = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let offset = vec2<f32>(f32(dx), f32(dy)) * texel;
            visibility = visibility + textureSampleCompareLevel(
                shadow_map,
                shadow_sampler,
                uv + offset,
                cascade_idx,
                depth,
            );
        }
    }
    return visibility / 9.0;
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let albedo_sample = textureSample(albedo_tex, mat_sampler, in.uv);
    let normal_sample = textureSample(normal_tex, mat_sampler, in.uv);
    let mr_sample = textureSample(mr_tex, mat_sampler, in.uv);
    let emissive_sample = textureSample(emissive_tex, mat_sampler, in.uv);

    let flags = material.texture_flags.x;
    var base = material.base_color;
    if ((flags & 1u) != 0u) {
        base = base * albedo_sample;
    }
    if (material.emissive_alpha.w > 0.0 && base.a < material.emissive_alpha.w) {
        discard;
    }

    var n = normalize(in.world_normal);
    if (!front_facing) {
        n = -n;
    }
    if ((flags & 2u) != 0u) {
        let t = normalize(in.world_tangent.xyz);
        let b = cross(n, t) * in.world_tangent.w;
        let map_n = normal_sample.xyz * 2.0 - vec3<f32>(1.0);
        let scaled = vec3<f32>(map_n.xy * material.mr_params.z, map_n.z);
        n = normalize(mat3x3<f32>(t, b, n) * scaled);
    }

    var metallic = clamp(material.mr_params.x, 0.0, 1.0);
    var roughness = clamp(material.mr_params.y, 0.04, 1.0);
    if ((flags & 4u) != 0u) {
        roughness = clamp(roughness * mr_sample.g, 0.04, 1.0);
        metallic = clamp(metallic * mr_sample.b, 0.0, 1.0);
    }

    var emissive = material.emissive_alpha.xyz;
    if ((flags & 8u) != 0u) {
        emissive = emissive * emissive_sample.rgb;
    }

    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let sun_dir = normalize(frame.sun_dir_intensity.xyz);
    let shadow = sample_csm_shadow(in.world_pos, in.view_depth);
    let sun_radiance = frame.sun_color.rgb * frame.sun_dir_intensity.w * shadow;
    var lo = eval_direct_pbr(n, v, sun_dir, base.rgb, metallic, roughness, sun_radiance);

    if (frame.cluster_counts.w > 0u) {
        let cluster_idx = cluster_index_from_frag(in.clip_pos.xy, in.view_depth, frame.camera_params);
        let count = min(cluster_counts[cluster_idx], MAX_LIGHTS_PER_CLUSTER);
        let base_offset = cluster_idx * MAX_LIGHTS_PER_CLUSTER;
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            let light_idx = cluster_indices[base_offset + i];
            let light = lights[light_idx];
            let to_light = light.position_type.xyz - in.world_pos;
            let dist = length(to_light);
            let range = max(light.direction_range.w, 0.01);
            if (dist >= range) {
                continue;
            }
            let l = to_light / max(dist, 1e-4);
            let atten_ratio = clamp(1.0 - pow(dist / range, 4.0), 0.0, 1.0);
            var atten = (atten_ratio * atten_ratio) / (dist * dist + 1.0);
            if (light.position_type.w > 0.5) {
                let cos_theta = dot(-l, normalize(light.direction_range.xyz));
                let spot = clamp(
                    (cos_theta - light.spot_angles.y) / max(light.spot_angles.x - light.spot_angles.y, 1e-4),
                    0.0,
                    1.0,
                );
                atten = atten * spot * spot;
            }
            let radiance = light.color_intensity.rgb * light.color_intensity.w * atten;
            lo = lo + eval_direct_pbr(n, v, l, base.rgb, metallic, roughness, radiance);
        }
    }

    let n_dot_v = max(dot(n, v), 1e-4);
    let f0 = mix(vec3<f32>(0.04), base.rgb, metallic);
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

@compute @workgroup_size(4, 4, 4)
fn cs_cull_lights(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= CLUSTER_X || gid.y >= CLUSTER_Y || gid.z >= CLUSTER_Z) {
        return;
    }

    let cluster_idx = (gid.z * CLUSTER_Y + gid.y) * CLUSTER_X + gid.x;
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

    let aabb_min = min(min(p0, p1), min(p2, p3));
    let aabb_max = max(max(p0, p1), max(p2, p3));

    let light_total = cull.counts.w;
    let base_offset = cluster_idx * MAX_LIGHTS_PER_CLUSTER;
    var visible_count: u32 = 0u;

    for (var i: u32 = 0u; i < light_total; i = i + 1u) {
        if (visible_count >= MAX_LIGHTS_PER_CLUSTER) {
            break;
        }
        let light = lights[i];
        let view_pos = (cull.view * vec4<f32>(light.position_type.xyz, 1.0)).xyz;
        let radius = max(light.direction_range.w, 0.01);
        if (sphere_intersects_aabb(view_pos, radius, aabb_min, aabb_max)) {
            cluster_indices[base_offset + visible_count] = i;
            visible_count = visible_count + 1u;
        }
    }
    cluster_counts[cluster_idx] = visible_count;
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
            ("mani::ibl_irradiance", ids.ibl_irradiance, 2),
            ("mani::ibl_prefilter", ids.ibl_prefilter, 2),
            ("mani::ibl_brdf_lut", ids.ibl_brdf_lut, 2),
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
    }
}
