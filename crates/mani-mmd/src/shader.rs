use std::any::Any;
use std::borrow::Cow;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use myth_resources::TextureHandle;
use myth_resources::buffer::{BufferRef, CpuBuffer, GpuData};
use myth_resources::builder::ResourceBuilder;
use myth_resources::material::{
    AlphaMode, CanonicalMaterialBindingStamp, Material, MaterialPublicationGate, MaterialSettings,
    MaterialTrait, RenderableMaterialTrait, ShaderTemplateMode, Side,
};
use myth_resources::shader_defines::ShaderDefines;
use myth_resources::texture::TextureSource;
use myth_resources::uniforms::WgslStruct;

use crate::model::{MmdMaterial, MmdMaterialOverride, MmdSphereMode};

/// Shader template name registered with `myth_render` for MMD toon shading.
pub const SHADER_MMD_TOON: &str = "mani::mmd_toon";

/// Shader template name registered with `myth_render` for MMD inverted-hull outlines.
pub const SHADER_MMD_EDGE: &str = "mani::mmd_edge";

/// WGSL material body for `myth_render` (`ShaderTemplateMode::MaterialBody`) rendering
/// PMX inverted-hull edge outlines (`Side::Back`).
pub const WGSL_MMD_EDGE_BODY: &str = r#"
$$ if USE_GPU_SCENE is defined
{$ include 'modules/gpu_scene_transform' $}
$$ endif

{$ include 'modules/geometry/morphing' $}
{$ include 'modules/geometry/skinning' $}

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

@vertex
$$ if USE_GPU_SCENE is defined
fn vs_main(
    in: VertexInput,
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
$$ else
fn vs_main(in: VertexInput, @builtin(vertex_index) vertex_index: u32) -> VertexOutput {
$$ endif
    var out: VertexOutput;
    var local_position = vec3<f32>(in.position.xyz);

    $$ if HAS_NORMAL
    var local_normal = vec3<f32>(in.normal.xyz);
    $$ else
    var local_normal = vec3<f32>(0.0, 1.0, 0.0);
    $$ endif

    $$ if HAS_MORPH_TARGETS
        let morphed = apply_morph_targets(
            vertex_index,
            local_position,
            $$ if HAS_MORPH_NORMALS and HAS_NORMAL
            local_normal,
            $$ endif
        );
        local_position = morphed.position;
        $$ if HAS_MORPH_NORMALS and HAS_NORMAL
        local_normal = morphed.normal;
        $$ endif
    $$ endif

    var local_pos = vec4<f32>(local_position, 1.0);

    $$ if HAS_SKINNING and SUPPORT_SKINNING
        let skinned = compute_skinned_vertex(
            local_pos,
            $$ if HAS_NORMAL
            local_normal,
            $$ endif
            vec4<u32>(in.joints),
            in.weights,
        );
        local_pos = skinned.position;
        $$ if HAS_NORMAL
        local_normal = skinned.normal;
        $$ endif
    $$ endif

    $$ if USE_GPU_SCENE is defined
    let gpu_scene_visible = st_gpu_scene_visible_instances[instance_index];
    let gpu_scene_slot = gpu_scene_visible.slot;
    let model_world_matrix = st_gpu_scene_instances[gpu_scene_slot].world_matrix;
        $$ if HAS_NORMAL
    let model_normal_matrix = gpu_scene_normal_matrix_from_inverse(
        st_gpu_scene_instances[gpu_scene_slot].world_matrix_inverse,
    );
        $$ endif
    $$ else
    let model_world_matrix = u_model.world_matrix;
        $$ if HAS_NORMAL
    let model_normal_matrix = u_model.normal_matrix;
        $$ endif
    $$ endif

    var world_pos = model_world_matrix * local_pos;
    $$ if HAS_NORMAL
    let world_normal = safe_normalize(model_normal_matrix * local_normal, vec3<f32>(0.0, 1.0, 0.0));
    let edge_width = max(u_material.edge_params.x, 0.0);
    world_pos = vec4<f32>(world_pos.xyz + world_normal * edge_width, world_pos.w);
    $$ endif

    $$ if IN_TRANSPARENT_PASS is defined
        out.position = u_render_state.unjittered_view_projection * world_pos;
    $$ else
        out.position = u_render_state.view_projection * world_pos;
    $$ endif
    out.world_position = world_pos.xyz / world_pos.w;

    $$ if HAS_COLOR
        out.color = in.color;
    $$ endif
    $$ if HAS_UV
        out.uv = in.uv;
    $$ endif
    $$ if HAS_NORMAL
        out.geometry_normal = local_normal;
        out.normal = world_normal;
    $$ endif

    return out;
}

@fragment
fn fs_main(varyings: VertexOutput) -> FragmentOutput {
    if (u_material.edge_params.x <= 0.0 || u_material.edge_color.a < 0.01) {
        discard;
    }
    return pack_fragment_output(max(u_material.edge_color, vec4<f32>(0.0)));
}
"#;

/// WGSL material body for `myth_render` (`ShaderTemplateMode::MaterialBody`).
///
/// Consumes the standard `myth` geometry prelude (`VertexInput`, `VertexOutput`,
/// `FragmentOutput`, `u_render_state`, `u_model`, and optional skinning/morph buffers).
pub const WGSL_MMD_TOON_BODY: &str = r#"
$$ if USE_GPU_SCENE is defined
{$ include 'modules/gpu_scene_transform' $}
$$ endif

{$ include 'modules/geometry/morphing' $}
{$ include 'modules/geometry/skinning' $}

@group(3) @binding(6) var<uniform> u_local_light_buffer_metadata: LightBufferMetadata;
@group(3) @binding(7) var<storage, read> st_local_lights: array<Struct_lights>;
$$ if USE_CLUSTERED_SHADING is defined
@group(3) @binding(8) var<uniform> u_clustered_lighting: ClusteredLightingParams;
@group(3) @binding(9) var<storage, read> st_cluster_records: array<ClusterRecord>;
@group(3) @binding(10) var<storage, read> st_cluster_light_indices: array<u32>;
$$ endif

const MMD_RECIPROCAL_PI: f32 = 0.3183098861837907;

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

fn mmd_tex_mul(tex_rgb: vec3<f32>, factor: vec4<f32>) -> vec3<f32> {
    let mul = tex_rgb * factor.rgb;
    return mix(vec3<f32>(1.0), mul, factor.a);
}

fn mmd_tex_add(tex_rgb: vec3<f32>, factor: vec4<f32>) -> vec3<f32> {
    let ret = tex_rgb + (tex_rgb - vec3<f32>(1.0)) * factor.a;
    return clamp(ret, vec3<f32>(0.0), vec3<f32>(1.0)) + factor.rgb;
}

fn mmd_distance_attenuation(
    light_distance: f32,
    cutoff_distance: f32,
    decay_exponent: f32,
) -> f32 {
    // Soft +1.0 denominator prevents extreme close-range hotspots on toon surfaces.
    var falloff = 1.0 / (1.0 + pow(max(light_distance, 0.0), max(decay_exponent, 1.0)));
    if (cutoff_distance > 0.0) {
        let ratio = light_distance / cutoff_distance;
        let r2 = ratio * ratio;
        let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
        falloff = falloff * window * window;
    }
    return falloff;
}

fn mmd_eval_local_light(
    light_index: u32,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    surface_albedo: vec3<f32>,
    spec_color: vec3<f32>,
    spec_power: f32,
    has_spec: bool,
) -> vec3<f32> {
    let light_type = st_local_lights[light_index].light_type;
    if (light_type != 1u && light_type != 2u) {
        return vec3<f32>(0.0);
    }

    let light_pos = st_local_lights[light_index].position;
    let to_light = light_pos - world_pos;
    let light_distance = length(to_light);
    let light_dir = safe_normalize(to_light, vec3<f32>(0.0, 1.0, 0.0));

    var att = mmd_distance_attenuation(
        light_distance,
        st_local_lights[light_index].range,
        st_local_lights[light_index].decay,
    );
    if (light_type == 2u) {
        let spot_dir = safe_normalize(
            -st_local_lights[light_index].direction,
            vec3<f32>(0.0, 1.0, 0.0),
        );
        let angle_cos = dot(light_dir, spot_dir);
        att = att * smoothstep(
            st_local_lights[light_index].outer_cone_cos,
            st_local_lights[light_index].inner_cone_cos,
            angle_cos,
        );
    }
    if (att <= 1e-5) {
        return vec3<f32>(0.0);
    }

    // Toon base lighting is already near unit brightness; damp local lights to avoid clipping.
    let radiance = max(
        st_local_lights[light_index].color * st_local_lights[light_index].intensity,
        vec3<f32>(0.0),
    ) * (att * MMD_RECIPROCAL_PI * 0.28);

    let ndotl = dot(n, light_dir);
    let toon_diffuse = smoothstep(-0.05, 0.35, ndotl);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let rim_fresnel = pow(1.0 - ndotv, 3.0);
    let rim_mask = smoothstep(-0.25, 0.45, ndotl);

    var contrib = surface_albedo * radiance * (toon_diffuse + rim_fresnel * rim_mask * 0.35);
    if (has_spec) {
        let h = safe_normalize(light_dir + v, n);
        let spec = pow(max(dot(n, h), 0.0), spec_power);
        contrib = contrib + spec_color * radiance * spec;
    }
    return max(contrib, vec3<f32>(0.0));
}

@vertex
$$ if USE_GPU_SCENE is defined
fn vs_main(
    in: VertexInput,
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
$$ else
fn vs_main(in: VertexInput, @builtin(vertex_index) vertex_index: u32) -> VertexOutput {
$$ endif
    var out: VertexOutput;
    var local_position = vec3<f32>(in.position.xyz);

    $$ if HAS_NORMAL
    var local_normal = vec3<f32>(in.normal.xyz);
    $$ endif

    $$ if HAS_MORPH_TARGETS
        let morphed = apply_morph_targets(
            vertex_index,
            local_position,
            $$ if HAS_MORPH_NORMALS and HAS_NORMAL
            local_normal,
            $$ endif
        );
        local_position = morphed.position;
        $$ if HAS_MORPH_NORMALS and HAS_NORMAL
        local_normal = morphed.normal;
        $$ endif
    $$ endif

    var local_pos = vec4<f32>(local_position, 1.0);

    $$ if HAS_SKINNING and SUPPORT_SKINNING
        let skinned = compute_skinned_vertex(
            local_pos,
            $$ if HAS_NORMAL
            local_normal,
            $$ endif
            vec4<u32>(in.joints),
            in.weights,
        );
        local_pos = skinned.position;
        $$ if HAS_NORMAL
        local_normal = skinned.normal;
        $$ endif
    $$ endif

    $$ if USE_GPU_SCENE is defined
    let gpu_scene_visible = st_gpu_scene_visible_instances[instance_index];
    let gpu_scene_slot = gpu_scene_visible.slot;
    let model_world_matrix = st_gpu_scene_instances[gpu_scene_slot].world_matrix;
        $$ if HAS_NORMAL
    let model_normal_matrix = gpu_scene_normal_matrix_from_inverse(
        st_gpu_scene_instances[gpu_scene_slot].world_matrix_inverse,
    );
        $$ endif
    $$ else
    let model_world_matrix = u_model.world_matrix;
        $$ if HAS_NORMAL
    let model_normal_matrix = u_model.normal_matrix;
        $$ endif
    $$ endif

    let world_pos = model_world_matrix * local_pos;

    $$ if IN_TRANSPARENT_PASS is defined
        out.position = u_render_state.unjittered_view_projection * world_pos;
    $$ else
        out.position = u_render_state.view_projection * world_pos;
    $$ endif

    out.world_position = world_pos.xyz / world_pos.w;

    $$ if HAS_COLOR
        out.color = in.color;
    $$ endif

    $$ if HAS_UV
        out.uv = in.uv;
    $$ endif

    $$ if HAS_NORMAL
        out.geometry_normal = local_normal;
        out.normal = safe_normalize(model_normal_matrix * local_normal, vec3<f32>(0.0, 1.0, 0.0));
    $$ endif

    return out;
}

@fragment
fn fs_main(
    varyings: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    $$ if HAS_NORMAL
    var n = safe_normalize(varyings.normal, vec3<f32>(0.0, 1.0, 0.0));
    n = select(-n, n, is_front);
    $$ else
    let n = vec3<f32>(0.0, 1.0, 0.0);
    $$ endif

    let view_mat = mat3x3<f32>(
        u_render_state.view_matrix[0].xyz,
        u_render_state.view_matrix[1].xyz,
        u_render_state.view_matrix[2].xyz,
    );
    let vn = safe_normalize(view_mat * n, vec3<f32>(0.0, 0.0, 1.0));
    var l = safe_normalize(-u_material.light_dir_edge_size.xyz, vec3<f32>(0.0, 1.0, 0.0));
    var primary_light_color = max(u_material.light_color_pad.rgb, vec3<f32>(0.0));
    if (u_environment.directional_light_count > 0u) {
        let dir0 = st_directional_lights[0];
        l = safe_normalize(-dir0.direction, l);
        primary_light_color = max(dir0.color * dir0.intensity, vec3<f32>(0.0))
            * max(u_material.light_color_pad.rgb, vec3<f32>(0.0));
    }

    var surface_albedo = max(u_material.diffuse_color.rgb, vec3<f32>(0.0));
    var color = clamp(
        u_material.diffuse_color.rgb * primary_light_color
            + u_material.ambient_color_pad.rgb,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    var alpha = u_material.diffuse_color.a;

    $$ if HAS_ALBEDO_MAP and HAS_UV
    let tex_sample = textureSample(t_albedo_map, s_albedo_map, varyings.uv);
    var tex_rgb = mmd_tex_mul(tex_sample.rgb, u_material.tex_tint);
    tex_rgb = mmd_tex_add(tex_rgb, u_material.tex_add_tint);
    color = color * tex_rgb;
    surface_albedo = surface_albedo * max(tex_rgb, vec3<f32>(0.0));
    alpha = alpha * tex_sample.a;
    $$ endif

    if (alpha < 0.05) {
        discard;
    }

    $$ if HAS_SPHERE_MAP
    if (u_material.flags.x != 0u) {
        let sphere_uv = vec2<f32>(vn.x * 0.5 + 0.5, 1.0 - (vn.y * 0.5 + 0.5));
        var sphere_rgb = textureSample(t_sphere_map, s_sphere_map, sphere_uv).rgb;
        sphere_rgb = mmd_tex_mul(sphere_rgb, u_material.sphere_tint);
        sphere_rgb = mmd_tex_add(sphere_rgb, u_material.sphere_add_tint);
        if (u_material.flags.x == 1u) {
            color = color * sphere_rgb;
            surface_albedo = surface_albedo * max(sphere_rgb, vec3<f32>(0.0));
        } else if (u_material.flags.x == 2u) {
            color = color + sphere_rgb;
        }
    }
    $$ endif

    let half_lambert = clamp(dot(n, l) * 0.5 + 0.5, 0.0, 1.0);
    $$ if HAS_TOON_MAP
    var toon_rgb = textureSample(
        t_toon_map,
        s_toon_map,
        vec2<f32>(0.5, 1.0 - half_lambert),
    ).rgb;
    $$ else
    // PMX materials without a toon texture (e.g. face, eyes, skydome) expect flat unshadowed toon.
    var toon_rgb = vec3<f32>(1.0);
    $$ endif
    toon_rgb = mmd_tex_mul(toon_rgb, u_material.toon_tint);
    toon_rgb = mmd_tex_add(toon_rgb, u_material.toon_add_tint);
    color = color * toon_rgb;

    let v = safe_normalize(
        u_render_state.camera_position - varyings.world_position,
        vec3<f32>(0.0, 0.0, 1.0),
    );
    let spec_color = max(u_material.specular_color_power.rgb, vec3<f32>(0.0));
    let spec_power = max(u_material.specular_color_power.w, 1e-4);
    let has_spec = u_material.specular_color_power.w > 0.0 && any(spec_color > vec3<f32>(0.0));
    if (has_spec) {
        let h = safe_normalize(l + v, n);
        let spec = pow(max(dot(n, h), 0.0), spec_power);
        color = color + spec_color * primary_light_color * spec;
    }

    for (var dir_idx = 1u; dir_idx < u_environment.directional_light_count; dir_idx = dir_idx + 1u) {
        let dl = st_directional_lights[dir_idx];
        let dl_dir = safe_normalize(-dl.direction, vec3<f32>(0.0, 1.0, 0.0));
        let dl_radiance = max(dl.color * dl.intensity, vec3<f32>(0.0)) * MMD_RECIPROCAL_PI;
        let dl_ndotl = smoothstep(-0.05, 0.35, dot(n, dl_dir));
        color = color + surface_albedo * dl_radiance * dl_ndotl;
        if (has_spec) {
            let dl_h = safe_normalize(dl_dir + v, n);
            let dl_spec = pow(max(dot(n, dl_h), 0.0), spec_power);
            color = color + spec_color * dl_radiance * dl_spec;
        }
    }

    $$ if USE_CLUSTERED_SHADING is defined
    let grid_x = max(u_clustered_lighting.screen_dimensions.z, 1u);
    let grid_y = max(u_clustered_lighting.screen_dimensions.w, 1u);
    let grid_z = max(u_clustered_lighting.grid_dimensions.x, 1u);
    let tile_size_x = max(f32(u_clustered_lighting.grid_dimensions.z), 1.0);
    let tile_size_y = max(f32(u_clustered_lighting.grid_dimensions.w), 1.0);
    let cluster_x = min(u32(varyings.position.x / tile_size_x), grid_x - 1u);
    let cluster_y = min(u32(varyings.position.y / tile_size_y), grid_y - 1u);
    let view_pos = u_render_state.view_matrix * vec4<f32>(varyings.world_position, 1.0);
    let view_depth = max(-view_pos.z, u_clustered_lighting.depth_params.x);
    let cluster_z = min(
        u32(max(
            floor(log(view_depth) * u_clustered_lighting.depth_params.z
                + u_clustered_lighting.depth_params.w),
            0.0,
        )),
        grid_z - 1u,
    );
    let cluster_index = min(
        cluster_z * (grid_x * grid_y) + cluster_y * grid_x + cluster_x,
        max(u_clustered_lighting.grid_dimensions.y, 1u) - 1u,
    );
    let cluster = st_cluster_records[cluster_index];
    for (var i = 0u; i < cluster.count; i = i + 1u) {
        let light_index = st_cluster_light_indices[cluster.offset + i];
        if (light_index >= u_local_light_buffer_metadata.total_light_count) {
            continue;
        }
        color = color + mmd_eval_local_light(
            light_index,
            varyings.world_position,
            n,
            v,
            surface_albedo,
            spec_color,
            spec_power,
            has_spec,
        );
    }
    $$ else
    for (var i = 0u; i < u_local_light_buffer_metadata.total_light_count; i = i + 1u) {
        color = color + mmd_eval_local_light(
            i,
            varyings.world_position,
            n,
            v,
            surface_albedo,
            spec_color,
            spec_power,
            has_spec,
        );
    }
    $$ endif

    // Prevent NaN or negative radiance from poisoning HDR bloom mip chains.
    color = max(color, vec3<f32>(0.0));
    return pack_fragment_output(vec4<f32>(color, alpha));
}
"#;

/// Full depth/prepass/shadow shader template for [`MmdToonMaterial`].
///
/// Discards fragments below the toon alpha cutoff in prepass and shadow passes so
/// transparent margins in PMX textures do not occlude geometry behind them.
pub const WGSL_MMD_TOON_DEPTH: &str = r#"
{{ vertex_input_code }}
{{ binding_code }}
{{ scene_lighting_structs }}
{$ include 'modules/geometry/morphing' $}
{$ include 'modules/geometry/skinning' $}

$$ if USE_GPU_SCENE is defined
{$ include 'modules/gpu_scene_transform' $}
$$ endif

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

struct VertexOutput {
    @builtin(position) @invariant position: vec4<f32>,
    $$ if HAS_ALBEDO_MAP and HAS_UV
    @location({{ loc.next() }}) uv: vec2<f32>,
    $$ endif
    $$ if OUTPUT_NORMAL and HAS_NORMAL
    @location({{ loc.next() }}) world_normal: vec3<f32>,
    $$ endif
    $$ if HAS_VELOCITY_TARGET is defined
    @location({{ loc.next() }}) curr_unjittered_clip_position: vec4<f32>,
    @location({{ loc.next() }}) prev_clip_position: vec4<f32>,
    $$ endif
};

@vertex
$$ if USE_GPU_SCENE is defined
fn vs_main(
    in: VertexInput,
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
$$ else
fn vs_main(in: VertexInput, @builtin(vertex_index) vertex_index: u32) -> VertexOutput {
$$ endif
    var out: VertexOutput;
    var local_position = vec3<f32>(in.position.xyz);

    $$ if HAS_VELOCITY_TARGET is defined
    var prev_local_position = vec3<f32>(in.position.xyz);
    $$ endif

    $$ if OUTPUT_NORMAL and HAS_NORMAL
    var local_normal = vec3<f32>(in.normal.xyz);
    $$ endif

    $$ if HAS_MORPH_TARGETS
        let morphed = apply_morph_targets(
            vertex_index,
            local_position,
            $$ if HAS_VELOCITY_TARGET is defined
            prev_local_position,
            $$ endif
            $$ if HAS_MORPH_NORMALS and HAS_NORMAL and not SHADOW_PASS and (OUTPUT_NORMAL or not IS_PREPASS)
            local_normal,
            $$ endif
        );
        local_position = morphed.position;
        $$ if HAS_VELOCITY_TARGET is defined
        prev_local_position = morphed.prev_position;
        $$ endif
        $$ if HAS_MORPH_NORMALS and HAS_NORMAL and not SHADOW_PASS and (OUTPUT_NORMAL or not IS_PREPASS)
        local_normal = morphed.normal;
        $$ endif
    $$ endif

    var local_pos = vec4<f32>(local_position, 1.0);
    $$ if HAS_VELOCITY_TARGET is defined
    var prev_local_pos = vec4<f32>(prev_local_position, 1.0);
    $$ endif

    $$ if HAS_SKINNING and SUPPORT_SKINNING
        let skinned = compute_skinned_vertex(
            local_pos,
            $$ if HAS_VELOCITY_TARGET is defined
            prev_local_pos,
            $$ endif
            $$ if HAS_NORMAL and not SHADOW_PASS and (OUTPUT_NORMAL or not IS_PREPASS)
            local_normal,
            $$ endif
            vec4<u32>(in.joints),
            in.weights,
        );
        local_pos = skinned.position;
        $$ if HAS_VELOCITY_TARGET is defined
        prev_local_pos = skinned.prev_position;
        $$ endif
        $$ if HAS_NORMAL and not SHADOW_PASS and (OUTPUT_NORMAL or not IS_PREPASS)
        local_normal = skinned.normal;
        $$ endif
    $$ endif

    $$ if USE_GPU_SCENE is defined
    let gpu_scene_visible = st_gpu_scene_visible_instances[instance_index];
    let gpu_scene_slot = gpu_scene_visible.slot;
    let model_world_matrix = st_gpu_scene_instances[gpu_scene_slot].world_matrix;
        $$ if HAS_VELOCITY_TARGET is defined
    let model_previous_world_matrix = st_gpu_scene_instances[gpu_scene_slot].previous_world_matrix;
        $$ endif
        $$ if OUTPUT_NORMAL and HAS_NORMAL
    let model_normal_matrix = gpu_scene_normal_matrix_from_inverse(
        st_gpu_scene_instances[gpu_scene_slot].world_matrix_inverse,
    );
        $$ endif
    $$ else
    let model_world_matrix = u_model.world_matrix;
        $$ if HAS_VELOCITY_TARGET is defined
    let model_previous_world_matrix = u_model.previous_world_matrix;
        $$ endif
        $$ if OUTPUT_NORMAL and HAS_NORMAL
    let model_normal_matrix = u_model.normal_matrix;
        $$ endif
    $$ endif

    let world_pos = model_world_matrix * local_pos;

    $$ if SHADOW_PASS
    out.position = u_shadow_light.view_projection * world_pos;
    $$ elif UNJITTERED_DEPTH
    out.position = u_render_state.unjittered_view_projection * world_pos;
    $$ else
    out.position = u_render_state.view_projection * world_pos;
    $$ endif

    $$ if HAS_VELOCITY_TARGET is defined
    let prev_world_pos = model_previous_world_matrix * prev_local_pos;
    out.prev_clip_position = u_render_state.prev_unjittered_view_projection * prev_world_pos;
    out.curr_unjittered_clip_position = u_render_state.unjittered_view_projection * world_pos;
    $$ endif

    $$ if HAS_ALBEDO_MAP and HAS_UV
    out.uv = in.uv;
    $$ endif

    $$ if OUTPUT_NORMAL and HAS_NORMAL
    out.world_normal = safe_normalize(model_normal_matrix * local_normal, vec3<f32>(0.0, 1.0, 0.0));
    $$ endif

    return out;
}

$$ if HAS_VELOCITY_TARGET is defined
fn temporal_motion(current: vec4<f32>, previous: vec4<f32>) -> vec4<f32> {
    if (current.w <= 0.000001 || previous.w <= 0.000001
        || previous.z <= 0.0 || previous.z > previous.w
        || any(abs(previous.xy) > vec2<f32>(previous.w * 3.0))) {
        return vec4<f32>(2.0, 2.0, 0.0, 0.0);
    }
    let velocity = (current.xy / current.w - previous.xy / previous.w) * vec2<f32>(0.5, -0.5);
    return vec4<f32>(clamp(velocity, vec2<f32>(-2.0), vec2<f32>(2.0)), previous.z / previous.w, 1.0);
}
$$ endif

$$ if OUTPUT_NORMAL

struct FragmentOutput {
    @location(0) normal: vec4<f32>,

    $$ if OUTPUT_FEATURE_ID is defined
    @location(1) feature_id: vec2<u32>,
    $$ endif

    $$ if HAS_VELOCITY_TARGET is defined
        $$ if OUTPUT_FEATURE_ID is defined
    @location(2) velocity: vec4<f32>,
        $$ else
    @location(1) velocity: vec4<f32>,
        $$ endif
    $$ endif
};

@fragment
fn fs_main(varyings: VertexOutput) -> FragmentOutput {
    var alpha = u_material.diffuse_color.a;
    $$ if HAS_ALBEDO_MAP and HAS_UV
    alpha = alpha * textureSample(t_albedo_map, s_albedo_map, varyings.uv).a;
    $$ endif
    if (alpha < 0.05) {
        discard;
    }

    var out: FragmentOutput;
    $$ if HAS_NORMAL
    let view_normal = safe_normalize(
        (u_render_state.view_matrix * vec4<f32>(varyings.world_normal, 0.0)).xyz,
        vec3<f32>(0.0, 0.0, 1.0),
    );
    out.normal = vec4<f32>(view_normal * 0.5 + 0.5, 1.0);
    $$ else
    out.normal = vec4<f32>(0.5, 0.5, 1.0, 1.0);
    $$ endif

    $$ if OUTPUT_FEATURE_ID is defined
    out.feature_id = vec2<u32>(0u, 0u);
    $$ endif

    $$ if HAS_VELOCITY_TARGET is defined
    out.velocity = temporal_motion(varyings.curr_unjittered_clip_position, varyings.prev_clip_position);
    $$ endif

    return out;
}

$$ elif HAS_VELOCITY_TARGET is defined

struct FragmentOutput {
    @location(0) velocity: vec4<f32>,
};

@fragment
fn fs_main(varyings: VertexOutput) -> FragmentOutput {
    var alpha = u_material.diffuse_color.a;
    $$ if HAS_ALBEDO_MAP and HAS_UV
    alpha = alpha * textureSample(t_albedo_map, s_albedo_map, varyings.uv).a;
    $$ endif
    if (alpha < 0.05) {
        discard;
    }

    var out: FragmentOutput;
    out.velocity = temporal_motion(varyings.curr_unjittered_clip_position, varyings.prev_clip_position);
    return out;
}

$$ else

@fragment
fn fs_main(varyings: VertexOutput) {
    var alpha = u_material.diffuse_color.a;
    $$ if HAS_ALBEDO_MAP and HAS_UV
    alpha = alpha * textureSample(t_albedo_map, s_albedo_map, varyings.uv).a;
    $$ endif
    if (alpha < 0.05) {
        discard;
    }
}

$$ endif
"#;

/// Generates a 1x256 RGBA8 fallback ramp matching MMD shared `toon01.bmp`..`toon10.bmp`
/// (`index` in `0..10`).
#[must_use]
pub fn generate_shared_toon_rgba(index: u8) -> ([u8; 256 * 4], u32, u32) {
    // Shadow tint RGB and ramp transition center matching standard MMD shared toon ramps.
    const RAMPS: [([f32; 3], f32, f32); 10] = [
        ([0.75, 0.75, 0.75], 0.45, 0.55), // toon01: soft gray
        ([0.82, 0.72, 0.70], 0.45, 0.55), // toon02: warm skin shadow
        ([0.78, 0.72, 0.80], 0.45, 0.55), // toon03: soft lavender
        ([0.70, 0.70, 0.78], 0.45, 0.55), // toon04: cool slate
        ([0.65, 0.65, 0.65], 0.48, 0.52), // toon05: sharper gray
        ([0.85, 0.75, 0.68], 0.48, 0.52), // toon06: peach skin
        ([0.60, 0.60, 0.60], 0.49, 0.51), // toon07: hard cel shadow
        ([0.50, 0.50, 0.55], 0.45, 0.55), // toon08: deep cool shadow
        ([0.72, 0.62, 0.58], 0.40, 0.60), // toon09: broad warm shadow
        ([0.55, 0.55, 0.55], 0.35, 0.65), // toon10: smooth dark gradient
    ];

    let (shadow_rgb, lo, hi) = RAMPS[usize::from(index.min(9))];
    let mut pixels = [255u8; 256 * 4];
    for row in 0..256usize {
        // Row 0 is lit (v=0), row 255 is shadow (v=1).
        let lit = 1.0 - (row as f32) / 255.0;
        let t = ((lit - lo) / (hi - lo)).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        let base = row * 4;
        for c in 0..3 {
            let v = shadow_rgb[c] + (1.0 - shadow_rgb[c]) * smooth;
            pixels[base + c] = unit_f32_to_u8(v);
        }
        pixels[base + 3] = 255;
    }
    (pixels, 1, 256)
}

#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is clamped to [0.0, 255.0] before casting to u8"
)]
fn unit_f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// GPU uniform block for [`MmdToonMaterial`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MmdToonUniforms {
    pub diffuse_color: [f32; 4],
    pub specular_color_power: [f32; 4],
    pub ambient_color_pad: [f32; 4],
    pub edge_color: [f32; 4],
    /// XYZ: directional light direction (toward surface), W: edge extrusion width in meters.
    pub light_dir_edge_size: [f32; 4],
    /// RGB: directional light color (default MMD light `[0.604, 0.604, 0.604]`), W: unused.
    pub light_color_pad: [f32; 4],
    /// `[sphere_mode, has_albedo_tex, has_toon_tex, has_sphere_tex]`.
    pub flags: [u32; 4],
    pub tex_tint: [f32; 4],
    pub tex_add_tint: [f32; 4],
    pub sphere_tint: [f32; 4],
    pub sphere_add_tint: [f32; 4],
    pub toon_tint: [f32; 4],
    pub toon_add_tint: [f32; 4],
}

const _: () = assert!(size_of::<MmdToonUniforms>() == 208);

const DEFAULT_LIGHT_DIR: [f32; 3] = [-0.408_248_3, -0.816_496_6, -0.408_248_3];
// Default MMD directional light color (154/255 ~= 0.604) balances diffuse + ambient.
const DEFAULT_LIGHT_COLOR: [f32; 3] = [0.604, 0.604, 0.604];

impl Default for MmdToonUniforms {
    fn default() -> Self {
        Self {
            diffuse_color: [1.0, 1.0, 1.0, 1.0],
            specular_color_power: [0.0, 0.0, 0.0, 5.0],
            ambient_color_pad: [0.25, 0.25, 0.25, 0.0],
            edge_color: [0.0, 0.0, 0.0, 1.0],
            light_dir_edge_size: [
                DEFAULT_LIGHT_DIR[0],
                DEFAULT_LIGHT_DIR[1],
                DEFAULT_LIGHT_DIR[2],
                0.0,
            ],
            light_color_pad: [
                DEFAULT_LIGHT_COLOR[0],
                DEFAULT_LIGHT_COLOR[1],
                DEFAULT_LIGHT_COLOR[2],
                0.0,
            ],
            flags: [0, 0, 0, 0],
            tex_tint: [1.0, 1.0, 1.0, 1.0],
            tex_add_tint: [0.0, 0.0, 0.0, 0.0],
            sphere_tint: [1.0, 1.0, 1.0, 1.0],
            sphere_add_tint: [0.0, 0.0, 0.0, 0.0],
            toon_tint: [1.0, 1.0, 1.0, 1.0],
            toon_add_tint: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

impl GpuData for MmdToonUniforms {
    fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }

    fn byte_size(&self) -> usize {
        size_of::<Self>()
    }
}

impl WgslStruct for MmdToonUniforms {
    fn wgsl_struct_def(struct_name: &str) -> String {
        format!(
            "struct {struct_name} {{\n\
             \tdiffuse_color: vec4<f32>,\n\
             \tspecular_color_power: vec4<f32>,\n\
             \tambient_color_pad: vec4<f32>,\n\
             \tedge_color: vec4<f32>,\n\
             \tlight_dir_edge_size: vec4<f32>,\n\
             \tlight_color_pad: vec4<f32>,\n\
             \tflags: vec4<u32>,\n\
             \ttex_tint: vec4<f32>,\n\
             \ttex_add_tint: vec4<f32>,\n\
             \tsphere_tint: vec4<f32>,\n\
             \tsphere_add_tint: vec4<f32>,\n\
             \ttoon_tint: vec4<f32>,\n\
             \ttoon_add_tint: vec4<f32>,\n\
             }};"
        )
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct MmdToonTextures {
    albedo: Option<TextureHandle>,
    toon: Option<TextureHandle>,
    sphere: Option<TextureHandle>,
}

/// MMD toon material implementing [`RenderableMaterialTrait`] for `myth_render`.
#[derive(Debug)]
pub struct MmdToonMaterial {
    publication: MaterialPublicationGate,
    version: AtomicU64,
    uniforms: CpuBuffer<MmdToonUniforms>,
    settings: RwLock<MaterialSettings>,
    textures: RwLock<MmdToonTextures>,
}

impl Default for MmdToonMaterial {
    fn default() -> Self {
        Self::from_uniforms(MmdToonUniforms::default(), MaterialSettings::default())
    }
}

impl Clone for MmdToonMaterial {
    fn clone(&self) -> Self {
        let _read = self.publication.read();
        let uniforms = self.uniforms.clone();
        let settings = *self.read_settings();
        let textures = *self.read_textures();
        Self {
            publication: MaterialPublicationGate::new(),
            version: AtomicU64::new(0),
            uniforms,
            settings: RwLock::new(settings),
            textures: RwLock::new(textures),
        }
    }
}

impl MmdToonMaterial {
    /// Creates a toon material from explicit uniform data and render settings.
    #[must_use]
    pub fn from_uniforms(uniforms: MmdToonUniforms, settings: MaterialSettings) -> Self {
        Self {
            publication: MaterialPublicationGate::new(),
            version: AtomicU64::new(0),
            uniforms: CpuBuffer::new(
                uniforms,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                Some("MmdToonUniforms"),
            ),
            settings: RwLock::new(settings),
            textures: RwLock::new(MmdToonTextures::default()),
        }
    }

    /// Creates a toon material from parsed PMX material metadata.
    #[must_use]
    pub fn from_pmx_material(mat: &MmdMaterial) -> Self {
        let sphere_mode_flag = match mat.sphere_mode {
            MmdSphereMode::None | MmdSphereMode::SubTexture => 0u32,
            MmdSphereMode::Multiply => 1u32,
            MmdSphereMode::Add => 2u32,
        };
        let is_transparent = mat.diffuse[3] < 0.999;
        let settings = MaterialSettings {
            alpha_mode: if is_transparent {
                AlphaMode::Blend
            } else {
                AlphaMode::Opaque
            },
            depth_write: !is_transparent,
            side: if mat.double_sided {
                Side::Double
            } else {
                Side::Front
            },
            ..MaterialSettings::default()
        };
        let edge_size = if mat.draw_edge && mat.edge_size_meters > 0.0 && mat.edge_color[3] > 0.0 {
            mat.edge_size_meters
        } else {
            0.0
        };
        let uniforms = MmdToonUniforms {
            diffuse_color: mat.diffuse,
            specular_color_power: [
                mat.specular[0],
                mat.specular[1],
                mat.specular[2],
                mat.specular_power.max(1.0),
            ],
            ambient_color_pad: [mat.ambient[0], mat.ambient[1], mat.ambient[2], 0.0],
            edge_color: mat.edge_color,
            light_dir_edge_size: [
                DEFAULT_LIGHT_DIR[0],
                DEFAULT_LIGHT_DIR[1],
                DEFAULT_LIGHT_DIR[2],
                edge_size,
            ],
            light_color_pad: [
                DEFAULT_LIGHT_COLOR[0],
                DEFAULT_LIGHT_COLOR[1],
                DEFAULT_LIGHT_COLOR[2],
                0.0,
            ],
            flags: [sphere_mode_flag, 0, 0, 0],
            ..MmdToonUniforms::default()
        };
        Self::from_uniforms(uniforms, settings)
    }

    /// Wraps this custom material in a `myth_resources::Material`.
    #[must_use]
    pub fn into_material(self) -> Material {
        Material::new_custom(self)
    }

    /// Returns a copy of the current GPU uniforms.
    #[must_use]
    pub fn uniforms(&self) -> MmdToonUniforms {
        *self.uniforms.read()
    }

    /// Updates GPU uniforms and alpha settings from an evaluated [`MmdMaterialOverride`].
    pub fn apply_override(&self, base: &MmdMaterial, ov: &MmdMaterialOverride) {
        let publication = self.publication.write();
        {
            let mut u = self.uniforms.write_checked();
            u.diffuse_color = ov.diffuse;
            u.specular_color_power = [
                ov.specular[0],
                ov.specular[1],
                ov.specular[2],
                ov.specular_power.max(1.0),
            ];
            u.ambient_color_pad = [ov.ambient[0], ov.ambient[1], ov.ambient[2], 0.0];
            u.edge_color = ov.edge_color;
            u.light_dir_edge_size[3] =
                if base.draw_edge && ov.edge_size_meters > 0.0 && ov.edge_color[3] > 0.0 {
                    ov.edge_size_meters
                } else {
                    0.0
                };
            u.tex_tint = ov.tex_tint;
            u.tex_add_tint = ov.tex_add_tint;
            u.sphere_tint = ov.sphere_tint;
            u.sphere_add_tint = ov.sphere_add_tint;
            u.toon_tint = ov.toon_tint;
            u.toon_add_tint = ov.toon_add_tint;
        }
        let is_transparent = ov.diffuse[3] < 0.999;
        let next_alpha = if is_transparent {
            AlphaMode::Blend
        } else {
            AlphaMode::Opaque
        };
        let next_depth_write = !is_transparent;
        let settings_changed = {
            let mut settings = self.write_settings();
            let changed =
                settings.alpha_mode != next_alpha || settings.depth_write != next_depth_write;
            settings.alpha_mode = next_alpha;
            settings.depth_write = next_depth_write;
            changed
        };
        if settings_changed {
            publication.publish_epoch(&self.version);
        }
    }

    /// Sets the directional light color (non-negative finite RGB).
    pub fn set_light_color(&self, color: Vec3) {
        if !color.is_finite() {
            return;
        }
        let _publication = self.publication.write();
        let mut u = self.uniforms.write_checked();
        u.light_color_pad[0] = color.x.max(0.0);
        u.light_color_pad[1] = color.y.max(0.0);
        u.light_color_pad[2] = color.z.max(0.0);
    }

    /// Sets the diffuse RGBA color and updates alpha blending when opacity crosses the opaque threshold.
    pub fn set_diffuse_color(&self, color: [f32; 4]) {
        if !color.iter().all(|v| v.is_finite()) {
            return;
        }
        let clamped = [
            color[0].max(0.0),
            color[1].max(0.0),
            color[2].max(0.0),
            color[3].clamp(0.0, 1.0),
        ];
        let publication = self.publication.write();
        {
            let mut u = self.uniforms.write_checked();
            u.diffuse_color = clamped;
        }
        let is_transparent = clamped[3] < 0.999;
        let next_alpha = if is_transparent {
            AlphaMode::Blend
        } else {
            AlphaMode::Opaque
        };
        let next_depth_write = !is_transparent;
        let settings_changed = {
            let mut settings = self.write_settings();
            let changed =
                settings.alpha_mode != next_alpha || settings.depth_write != next_depth_write;
            settings.alpha_mode = next_alpha;
            settings.depth_write = next_depth_write;
            changed
        };
        if settings_changed {
            publication.publish_epoch(&self.version);
        }
    }

    /// Sets the ambient RGB color (non-negative finite values).
    pub fn set_ambient_color(&self, color: [f32; 3]) {
        if !color.iter().all(|v| v.is_finite()) {
            return;
        }
        let _publication = self.publication.write();
        let mut u = self.uniforms.write_checked();
        u.ambient_color_pad[0] = color[0].max(0.0);
        u.ambient_color_pad[1] = color[1].max(0.0);
        u.ambient_color_pad[2] = color[2].max(0.0);
    }

    /// Sets the directional light direction (normalized; falls back to downward if zero).
    pub fn set_light_direction(&self, dir: Vec3) {
        let n = dir.try_normalize().unwrap_or(Vec3::NEG_Y);
        let _publication = self.publication.write();
        let mut u = self.uniforms.write_checked();
        u.light_dir_edge_size[0] = n.x;
        u.light_dir_edge_size[1] = n.y;
        u.light_dir_edge_size[2] = n.z;
    }

    /// Assigns or clears the albedo texture handle.
    pub fn set_albedo_map(&self, handle: Option<TextureHandle>) {
        let publication = self.publication.write();
        let changed = {
            let mut textures = self.write_textures();
            let changed = textures.albedo != handle;
            textures.albedo = handle;
            changed
        };
        {
            let mut u = self.uniforms.write_checked();
            u.flags[1] = u32::from(handle.is_some());
        }
        if changed {
            publication.publish_epoch(&self.version);
        }
    }

    /// Assigns or clears the toon ramp texture handle.
    pub fn set_toon_map(&self, handle: Option<TextureHandle>) {
        let publication = self.publication.write();
        let changed = {
            let mut textures = self.write_textures();
            let changed = textures.toon != handle;
            textures.toon = handle;
            changed
        };
        {
            let mut u = self.uniforms.write_checked();
            u.flags[2] = u32::from(handle.is_some());
        }
        if changed {
            publication.publish_epoch(&self.version);
        }
    }

    /// Assigns or clears the sphere environment map texture handle.
    pub fn set_sphere_map(&self, handle: Option<TextureHandle>) {
        let publication = self.publication.write();
        let changed = {
            let mut textures = self.write_textures();
            let changed = textures.sphere != handle;
            textures.sphere = handle;
            changed
        };
        {
            let mut u = self.uniforms.write_checked();
            u.flags[3] = u32::from(handle.is_some());
        }
        if changed {
            publication.publish_epoch(&self.version);
        }
    }

    #[must_use]
    pub fn albedo_map(&self) -> Option<TextureHandle> {
        self.read_textures().albedo
    }

    #[must_use]
    pub fn toon_map(&self) -> Option<TextureHandle> {
        self.read_textures().toon
    }

    #[must_use]
    pub fn sphere_map(&self) -> Option<TextureHandle> {
        self.read_textures().sphere
    }

    /// Updates face culling mode and publishes a pipeline epoch when changed.
    pub fn set_side(&self, side: Side) {
        let publication = self.publication.write();
        let changed = {
            let mut settings = self.write_settings();
            let changed = settings.side != side;
            settings.side = side;
            changed
        };
        if changed {
            publication.publish_epoch(&self.version);
        }
    }

    /// Updates alpha blending mode and publishes a pipeline epoch when changed.
    pub fn set_alpha_mode(&self, alpha_mode: AlphaMode) {
        let publication = self.publication.write();
        let changed = {
            let mut settings = self.write_settings();
            let changed = settings.alpha_mode != alpha_mode;
            settings.alpha_mode = alpha_mode;
            changed
        };
        if changed {
            publication.publish_epoch(&self.version);
        }
    }

    fn read_settings(&self) -> std::sync::RwLockReadGuard<'_, MaterialSettings> {
        self.settings
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn write_settings(&self) -> std::sync::RwLockWriteGuard<'_, MaterialSettings> {
        self.settings
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn read_textures(&self) -> std::sync::RwLockReadGuard<'_, MmdToonTextures> {
        self.textures
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn write_textures(&self) -> std::sync::RwLockWriteGuard<'_, MmdToonTextures> {
        self.textures
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl From<MmdToonMaterial> for Material {
    fn from(material: MmdToonMaterial) -> Self {
        material.into_material()
    }
}

impl MaterialTrait for MmdToonMaterial {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl RenderableMaterialTrait for MmdToonMaterial {
    fn shader_name(&self) -> Cow<'_, str> {
        Cow::Borrowed(SHADER_MMD_TOON)
    }

    fn shader_template(&self) -> Option<Cow<'_, str>> {
        Some(Cow::Borrowed(WGSL_MMD_TOON_BODY))
    }

    fn shader_template_mode(&self) -> ShaderTemplateMode {
        ShaderTemplateMode::MaterialBody
    }

    fn depth_shader_template(&self) -> Option<Cow<'_, str>> {
        Some(Cow::Borrowed(WGSL_MMD_TOON_DEPTH))
    }

    fn supports_extracted_rendering(&self) -> bool {
        true
    }

    fn publication_gate(&self) -> &MaterialPublicationGate {
        &self.publication
    }

    fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    fn shader_defines(&self) -> ShaderDefines {
        let mut defines = ShaderDefines::new();
        self.read_settings().generate_shader_defines(&mut defines);
        let textures = *self.read_textures();
        if textures.albedo.is_some() {
            defines.set("HAS_ALBEDO_MAP", "1");
        }
        if textures.toon.is_some() {
            defines.set("HAS_TOON_MAP", "1");
        }
        if textures.sphere.is_some() {
            defines.set("HAS_SPHERE_MAP", "1");
        }
        defines
    }

    fn settings(&self) -> MaterialSettings {
        *self.read_settings()
    }

    fn visit_textures(&self, visitor: &mut dyn FnMut(&TextureSource)) {
        let textures = *self.read_textures();
        for handle in [textures.albedo, textures.toon, textures.sphere]
            .into_iter()
            .flatten()
        {
            visitor(&TextureSource::Asset(handle));
        }
    }

    fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>) {
        builder.add_uniform(
            "material",
            &self.uniforms,
            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        );
        let textures = *self.read_textures();
        for (name, handle) in [
            ("albedo_map", textures.albedo),
            ("toon_map", textures.toon),
            ("sphere_map", textures.sphere),
        ] {
            if let Some(handle) = handle {
                builder.add_texture(
                    name,
                    Some(handle),
                    wgpu::TextureSampleType::Float { filterable: true },
                    wgpu::TextureViewDimension::D2,
                    wgpu::ShaderStages::FRAGMENT,
                );
            }
        }
    }

    fn uniform_buffer(&self) -> BufferRef {
        self.uniforms.handle()
    }

    fn with_uniform_bytes(&self, f: &mut dyn FnMut(&[u8])) {
        f(self.uniforms.read().as_bytes());
    }

    fn canonical_binding_stamp(&self) -> Option<CanonicalMaterialBindingStamp> {
        Some(CanonicalMaterialBindingStamp {
            topology_epoch: self.version(),
            uniform: self.uniforms.stamp(),
        })
    }
}

/// GPU uniform block for [`MmdEdgeMaterial`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MmdEdgeUniforms {
    pub edge_color: [f32; 4],
    /// `(edge_size_meters, 0.0, 0.0, 0.0)`.
    pub edge_params: [f32; 4],
}

const _: () = assert!(size_of::<MmdEdgeUniforms>() == 32);

impl Default for MmdEdgeUniforms {
    fn default() -> Self {
        Self {
            edge_color: [0.0, 0.0, 0.0, 1.0],
            edge_params: [0.0; 4],
        }
    }
}

impl GpuData for MmdEdgeUniforms {
    fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }

    fn byte_size(&self) -> usize {
        size_of::<Self>()
    }
}

impl WgslStruct for MmdEdgeUniforms {
    fn wgsl_struct_def(struct_name: &str) -> String {
        format!(
            "struct {struct_name} {{\n\
             \tedge_color: vec4<f32>,\n\
             \tedge_params: vec4<f32>,\n\
             }};"
        )
    }
}

/// PMX inverted-hull outline material implementing [`RenderableMaterialTrait`] for `myth_render`.
#[derive(Debug)]
pub struct MmdEdgeMaterial {
    publication: MaterialPublicationGate,
    version: AtomicU64,
    uniforms: CpuBuffer<MmdEdgeUniforms>,
    settings: RwLock<MaterialSettings>,
}

impl Default for MmdEdgeMaterial {
    fn default() -> Self {
        Self::new([0.0, 0.0, 0.0, 1.0], 0.0)
    }
}

impl Clone for MmdEdgeMaterial {
    fn clone(&self) -> Self {
        let _read = self.publication.read();
        let uniforms = self.uniforms.clone();
        let settings = *self.read_settings();
        Self {
            publication: MaterialPublicationGate::new(),
            version: AtomicU64::new(0),
            uniforms,
            settings: RwLock::new(settings),
        }
    }
}

impl MmdEdgeMaterial {
    /// Creates an inverted-hull outline material with `edge_color` and extrusion width in meters.
    #[must_use]
    pub fn new(edge_color: [f32; 4], edge_size_meters: f32) -> Self {
        let is_transparent = edge_color[3] < 0.999;
        let settings = MaterialSettings {
            alpha_mode: if is_transparent {
                AlphaMode::Blend
            } else {
                AlphaMode::Opaque
            },
            depth_write: !is_transparent,
            side: Side::Back,
            ..MaterialSettings::default()
        };
        let uniforms = MmdEdgeUniforms {
            edge_color,
            edge_params: [edge_size_meters.max(0.0), 0.0, 0.0, 0.0],
        };
        Self {
            publication: MaterialPublicationGate::new(),
            version: AtomicU64::new(0),
            uniforms: CpuBuffer::new(
                uniforms,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                Some("MmdEdgeUniforms"),
            ),
            settings: RwLock::new(settings),
        }
    }

    /// Creates an outline material from parsed PMX material metadata.
    #[must_use]
    pub fn from_pmx_material(mat: &MmdMaterial) -> Self {
        let size = if mat.draw_edge && mat.edge_size_meters > 0.0 && mat.edge_color[3] > 0.0 {
            mat.edge_size_meters
        } else {
            0.0
        };
        Self::new(mat.edge_color, size)
    }

    /// Updates edge color and width in meters from an evaluated morph or manual override.
    pub fn set_edge(&self, edge_color: [f32; 4], edge_size_meters: f32) {
        let clamped_color = [
            edge_color[0].max(0.0),
            edge_color[1].max(0.0),
            edge_color[2].max(0.0),
            edge_color[3].clamp(0.0, 1.0),
        ];
        let clamped_size = if edge_size_meters.is_finite() {
            edge_size_meters.max(0.0)
        } else {
            0.0
        };
        let publication = self.publication.write();
        {
            let mut u = self.uniforms.write_checked();
            u.edge_color = clamped_color;
            u.edge_params[0] = clamped_size;
        }
        let is_transparent = clamped_color[3] < 0.999;
        let next_alpha = if is_transparent {
            AlphaMode::Blend
        } else {
            AlphaMode::Opaque
        };
        let next_depth_write = !is_transparent;
        let changed = {
            let mut settings = self.write_settings();
            let changed =
                settings.alpha_mode != next_alpha || settings.depth_write != next_depth_write;
            settings.alpha_mode = next_alpha;
            settings.depth_write = next_depth_write;
            changed
        };
        if changed {
            publication.publish_epoch(&self.version);
        }
    }

    fn read_settings(&self) -> std::sync::RwLockReadGuard<'_, MaterialSettings> {
        self.settings
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn write_settings(&self) -> std::sync::RwLockWriteGuard<'_, MaterialSettings> {
        self.settings
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl From<MmdEdgeMaterial> for Material {
    fn from(value: MmdEdgeMaterial) -> Self {
        Material::new_custom(value)
    }
}

impl MaterialTrait for MmdEdgeMaterial {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl RenderableMaterialTrait for MmdEdgeMaterial {
    fn shader_name(&self) -> Cow<'_, str> {
        Cow::Borrowed(SHADER_MMD_EDGE)
    }

    fn shader_template(&self) -> Option<Cow<'_, str>> {
        Some(Cow::Borrowed(WGSL_MMD_EDGE_BODY))
    }

    fn shader_template_mode(&self) -> ShaderTemplateMode {
        ShaderTemplateMode::MaterialBody
    }

    fn supports_extracted_rendering(&self) -> bool {
        true
    }

    fn publication_gate(&self) -> &MaterialPublicationGate {
        &self.publication
    }

    fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    fn shader_defines(&self) -> ShaderDefines {
        let mut defines = ShaderDefines::new();
        self.read_settings().generate_shader_defines(&mut defines);
        defines
    }

    fn settings(&self) -> MaterialSettings {
        *self.read_settings()
    }

    fn visit_textures(&self, _visitor: &mut dyn FnMut(&TextureSource)) {}

    fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>) {
        builder.add_uniform(
            "material",
            &self.uniforms,
            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
        );
    }

    fn uniform_buffer(&self) -> BufferRef {
        self.uniforms.handle()
    }

    fn with_uniform_bytes(&self, f: &mut dyn FnMut(&[u8])) {
        f(self.uniforms.read().as_bytes());
    }

    fn canonical_binding_stamp(&self) -> Option<CanonicalMaterialBindingStamp> {
        Some(CanonicalMaterialBindingStamp {
            topology_epoch: self.version(),
            uniform: self.uniforms.stamp(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_render::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
    use myth_resources::uniforms::{
        DynamicModelUniforms, EnvironmentUniforms, RenderStateUniforms,
        clustered_lighting_structs_wgsl, scene_lighting_structs_wgsl,
    };

    fn compile_toon_variant(material: &MmdToonMaterial, skinned: bool, clustered: bool) -> String {
        let mut options = ShaderCompilationOptions::new();
        options.defines_mut().merge(&material.shader_defines());
        options.add_define("HAS_NORMAL", "1");
        options.add_define("HAS_UV", "1");
        if clustered {
            options.add_define("USE_CLUSTERED_SHADING", "1");
            options.inject_code(
                "clustered_lighting_structs",
                clustered_lighting_structs_wgsl(),
            );
        }

        let mut vertex_fields = String::from(
            "@location(0) position: vec3<f32>,\n\
             @location(1) normal: vec3<f32>,\n\
             @location(2) uv: vec2<f32>,\n",
        );
        let mut model_bindings =
            String::from("@group(2) @binding(0) var<uniform> u_model: Model;\n");
        if skinned {
            options.add_define("HAS_SKINNING", "1");
            options.add_define("SUPPORT_SKINNING", "1");
            vertex_fields.push_str(
                "@location(3) joints: vec4<u32>,\n\
                 @location(4) weights: vec4<f32>,\n",
            );
            model_bindings.push_str(
                "@group(2) @binding(1) var<storage, read> st_skins: array<mat4x4<f32>>;\n",
            );
        }

        options.inject_code(
            "vertex_input_code",
            format!("struct VertexInput {{\n{vertex_fields}}};"),
        );

        let mut builder = ResourceBuilder::new();
        material.define_bindings(&mut builder);
        let material_bindings = builder.generate_wgsl(1);

        options.inject_code(
            "binding_code",
            format!(
                "{}\n{}\n{}\n\
                 @group(0) @binding(0) var<uniform> u_render_state: RenderState;\n\
                 @group(0) @binding(1) var<uniform> u_environment: Environment;\n\
                 @group(0) @binding(2) var<storage, read> st_directional_lights: array<Struct_lights>;\n\
                 {}\n\
                 {}",
                RenderStateUniforms::wgsl_struct_def("RenderState"),
                EnvironmentUniforms::wgsl_struct_def("Environment"),
                DynamicModelUniforms::wgsl_struct_def("Model"),
                material_bindings,
                model_bindings,
            ),
        );
        options.inject_code("scene_lighting_structs", scene_lighting_structs_wgsl());

        let template = material
            .shader_template()
            .expect("mmd toon material embeds shader body");
        ShaderGenerator::generate_material_shader(
            material.shader_name().as_ref(),
            template.as_ref(),
            &options,
        )
    }

    fn validate_wgsl(source: &str) {
        let module = wgpu::naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|err| panic!("wgsl parse failed: {}", err.emit_to_string(source)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|err| panic!("wgsl validation failed: {err}"));
    }

    #[test]
    fn toon_material_body_validates_with_naga_across_texture_and_skinning_variants() {
        let mat = MmdToonMaterial::default();
        for clustered in [false, true] {
            validate_wgsl(&compile_toon_variant(&mat, false, clustered));
            validate_wgsl(&compile_toon_variant(&mat, true, clustered));
        }

        mat.set_albedo_map(Some(TextureHandle::system_reserved(1)));
        mat.set_toon_map(Some(TextureHandle::system_reserved(2)));
        mat.set_sphere_map(Some(TextureHandle::system_reserved(3)));
        for clustered in [false, true] {
            validate_wgsl(&compile_toon_variant(&mat, false, clustered));
            validate_wgsl(&compile_toon_variant(&mat, true, clustered));
        }
    }

    #[test]
    fn shared_toon_ramps_transition_from_lit_top_to_shadow_bottom() {
        let (pixels, w, h) = generate_shared_toon_rgba(0);
        assert_eq!((w, h), (1, 256));
        assert_eq!(&pixels[0..4], &[255, 255, 255, 255]);
        assert!(pixels[255 * 4] < 210);
        assert_eq!(pixels[255 * 4 + 3], 255);
    }

    #[test]
    fn toon_material_publication_gate_and_override_behave_per_myth_protocol() {
        let base = MmdMaterial {
            name: "mat".to_owned(),
            diffuse: [1.0, 1.0, 1.0, 1.0],
            specular: [0.5, 0.5, 0.5],
            specular_power: 10.0,
            ambient: [0.2, 0.2, 0.2],
            double_sided: false,
            cast_shadow: true,
            receive_shadow: true,
            draw_edge: true,
            edge_color: [0.0, 0.0, 0.0, 0.0],
            edge_size_meters: 0.0,
            albedo_texture: None,
            sphere_texture: None,
            sphere_mode: MmdSphereMode::Multiply,
            toon_texture: None,
            shared_toon_index: None,
        };

        let mat = MmdToonMaterial::from_pmx_material(&base);
        assert_eq!(mat.shader_template_mode(), ShaderTemplateMode::MaterialBody);
        assert_eq!(mat.settings().alpha_mode, AlphaMode::Opaque);
        assert_eq!(mat.settings().side, Side::Front);
        assert_eq!(mat.uniforms().flags[0], 1);
        assert_eq!(mat.version(), 0);

        let cloned = mat.clone();
        let writer = mat.publication_gate().write();
        assert!(mat.publication_gate().try_read().is_none());
        assert!(cloned.publication_gate().try_read().is_some());
        drop(writer);

        let ov = MmdMaterialOverride {
            diffuse: [0.8, 0.7, 0.6, 0.5],
            specular: [0.1, 0.2, 0.3],
            specular_power: 20.0,
            ambient: [0.1, 0.1, 0.1],
            edge_color: [0.2, 0.3, 0.4, 1.0],
            edge_size_meters: 0.005,
            tex_tint: [0.5, 0.6, 0.7, 0.8],
            tex_add_tint: [0.1, 0.0, 0.0, 0.5],
            sphere_tint: [0.9, 0.8, 0.7, 1.0],
            sphere_add_tint: [0.0, 0.1, 0.0, 0.25],
            toon_tint: [0.4, 0.5, 0.6, 1.0],
            toon_add_tint: [0.0, 0.0, 0.1, 0.0],
        };
        mat.apply_override(&base, &ov);

        assert_eq!(mat.settings().alpha_mode, AlphaMode::Blend);
        assert!(!mat.settings().depth_write);
        assert_eq!(mat.version(), 1);
        assert_eq!(mat.uniforms().tex_tint, ov.tex_tint);
        assert!((mat.uniforms().light_dir_edge_size[3] - 0.005).abs() < 1e-6);

        let stamp_before = mat.canonical_binding_stamp().expect("canonical stamp");
        mat.set_albedo_map(Some(TextureHandle::system_reserved(9)));
        let stamp_after = mat.canonical_binding_stamp().expect("canonical stamp");
        assert_eq!(stamp_after.topology_epoch, stamp_before.topology_epoch + 1);
        assert!(mat.shader_defines().get("HAS_ALBEDO_MAP").is_some());
    }
}
