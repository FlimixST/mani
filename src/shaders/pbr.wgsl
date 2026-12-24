// #include "common.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var shadow_map: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var irradiance_cube: texture_cube<f32>;
@group(0) @binding(4) var prefilter_cube: texture_cube<f32>;
@group(0) @binding(5) var brdf_lut: texture_2d<f32>;
@group(0) @binding(6) var ibl_sampler: sampler;
@group(0) @binding(7) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(8) var<storage, read> cluster_ranges: array<ClusterRange>;
@group(0) @binding(9) var<storage, read> cluster_indices: array<u32>;

@group(1) @binding(0) var<uniform> mat_u: MaterialUniforms;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var mr_tex: texture_2d<f32>;
@group(1) @binding(4) var emissive_tex: texture_2d<f32>;
@group(1) @binding(5) var linear_sampler: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) edge_scale: f32,
    @location(8) tangent: vec4<f32>,
};

struct InstanceIn {
    @location(4) model_c0: vec4<f32>,
    @location(5) model_c1: vec4<f32>,
    @location(6) model_c2: vec4<f32>,
    @location(7) model_c3: vec4<f32>,
    @location(9) color_tint: vec4<f32>,
    @location(10) emissive_add: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) view_depth: f32,
    @location(4) world_tangent: vec4<f32>,
    @location(5) inst_color: vec4<f32>,
    @location(6) inst_emissive: vec4<f32>,
};

fn perturbNormal(
    n: vec3<f32>,
    world_pos: vec3<f32>,
    uv: vec2<f32>,
    map_n: vec3<f32>,
) -> vec3<f32> {
    let dp1 = dpdx(world_pos);
    let dp2 = dpdy(world_pos);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let invmax = inverseSqrt(max(dot(t, t), dot(b, b)) + 1e-8);
    let tbn = mat3x3<f32>(t * invmax, b * invmax, n);
    let perturbed = tbn * map_n;
    let len = length(perturbed);
    return select(n, perturbed / len, len > 1e-5);
}

fn evalBrdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    base_rgb: vec3<f32>,
    metallic: f32,
    roughness: f32,
) -> vec3<f32> {
    let h_raw = l + v;
    let h_len = length(h_raw);
    let h = select(n, h_raw / h_len, h_len > 1e-5);
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 0.001);
    let ndh = max(dot(n, h), 0.0);
    let hdv = max(dot(h, v), 0.0);

    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * denom * denom);

    let f0 = mix(vec3<f32>(0.04), base_rgb, metallic);
    let f = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - hdv, 5.0);

    let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    let gv = ndv / (ndv * (1.0 - k) + k);
    let gl = ndl / (ndl * (1.0 - k) + k);
    let g = gv * gl;

    let spec = (d * g * f) / max(4.0 * ndv * ndl, 0.001);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diffuse = kd * base_rgb / PI;
    return (diffuse + spec) * ndl;
}

@vertex
fn vs_main(in: VertexIn, inst: InstanceIn) -> VertexOut {
    var out: VertexOut;
    let model = mat4x4<f32>(inst.model_c0, inst.model_c1, inst.model_c2, inst.model_c3);
    let world_p = model * vec4<f32>(in.position, 1.0);
    out.clip_pos = frame.view_proj * world_p;
    out.world_pos = world_p.xyz;
    let wn_raw = normalMatrix(model) * in.normal;
    let wn_len = length(wn_raw);
    out.world_normal = select(vec3<f32>(0.0, 1.0, 0.0), wn_raw / wn_len, wn_len > 1e-6);
    let wt_raw = (model * vec4<f32>(in.tangent.xyz, 0.0)).xyz;
    let wt_len = length(wt_raw);
    out.world_tangent = vec4<f32>(
        select(vec3<f32>(0.0), wt_raw / wt_len, wt_len > 1e-5),
        select(0.0, in.tangent.w, wt_len > 1e-5),
    );
    out.uv = in.uv;
    out.view_depth = -(frame.view * world_p).z;
    out.inst_color = inst.color_tint;
    out.inst_emissive = inst.emissive_add;
    return out;
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    // Sample all textures and compute derivatives before discard.
    let tex = textureSample(albedo_tex, linear_sampler, in.uv);
    let mr_sample = textureSample(mr_tex, linear_sampler, in.uv);
    let normal_sample = textureSample(normal_tex, linear_sampler, in.uv).xyz * 2.0 - vec3<f32>(1.0);
    let emissive_sample = textureSample(emissive_tex, linear_sampler, in.uv).rgb;

    var n_base = normalize(in.world_normal);
    if (!is_front) {
        n_base = -n_base;
    }

    let n_deriv = perturbNormal(n_base, in.world_pos, in.uv, normal_sample);
    let t_proj = in.world_tangent.xyz - n_base * dot(in.world_tangent.xyz, n_base);
    let t_len = length(t_proj);
    let has_vtx_tangent = abs(in.world_tangent.w) > 0.5 && t_len > 1e-5;
    let t_ortho = select(vec3<f32>(1.0, 0.0, 0.0), t_proj / max(t_len, 1e-5), has_vtx_tangent);
    let b_ortho = cross(n_base, t_ortho) * in.world_tangent.w;
    let n_vtx_raw = mat3x3<f32>(t_ortho, b_ortho, n_base) * normal_sample;
    let n_vtx_len = length(n_vtx_raw);
    let n_vtx = select(n_base, n_vtx_raw / max(n_vtx_len, 1e-5), n_vtx_len > 1e-5);
    let n_mapped = select(n_deriv, n_vtx, has_vtx_tangent);

    let alpha = tex.a * mat_u.base_color.a * in.inst_color.a;
    if (alpha < mat_u.ambient_color.w) {
        discard;
    }

    // sRGB textures are decoded to linear by hardware rgba8_unorm_srgb views.
    let base_rgb = max(tex.rgb, vec3<f32>(0.0)) * mat_u.base_color.rgb * in.inst_color.rgb;
    let emissive_rgb = max(emissive_sample, vec3<f32>(0.0)) * mat_u.ambient_color.xyz + in.inst_emissive.rgb;

    // Unlit shading model bypasses lighting.
    if (mat_u.params.w > 1.5) {
        let unlit_color = base_rgb + emissive_rgb;
        if (frame.flags.x > 0.5) {
            return vec4<f32>(unlit_color * alpha, alpha);
        }
        return vec4<f32>(unlit_color, alpha);
    }

    let n = select(n_base, n_mapped, mat_u.specular_power.z > 0.5);
    let l = normalize(-frame.light_dir.xyz);
    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let shadow = sampleShadow(
        in.world_pos,
        in.view_depth,
        mat_u.params.y,
        frame,
        shadow_map,
        shadow_sampler,
    );

    let metallic = clamp(mat_u.specular_power.x * mr_sample.b, 0.0, 1.0);
    let roughness = clamp(mat_u.specular_power.y * mr_sample.g, 0.04, 1.0);

    var direct = evalBrdf(n, v, l, base_rgb, metallic, roughness) * frame.light_color.xyz * frame.light_color.w * shadow;

    if (frame.flags.z > 0.5) {
        let cidx = clusterIndex(in.clip_pos.xy, in.view_depth, frame.inv_viewport, frame.cluster_params);
        let range = cluster_ranges[cidx];
        for (var i = 0u; i < range.count; i++) {
            let light = lights[cluster_indices[range.offset + i]];
            let to_l = light.pos_range.xyz - in.world_pos;
            let dist = length(to_l);
            if (dist < light.pos_range.w && dist > 1e-4) {
                let l_dir = to_l / dist;
                let atten = clamp(1.0 - (dist / light.pos_range.w), 0.0, 1.0);
                var falloff = atten * atten / (1.0 + dist * dist * 0.25);
                if (light.dir_kind.w > 0.5) {
                    let spot_cos = dot(-l_dir, normalize(light.dir_kind.xyz));
                    falloff *= smoothstep(light.cone_pad.y, light.cone_pad.x, spot_cos);
                }
                if (falloff > 1e-4) {
                    direct += evalBrdf(n, v, l_dir, base_rgb, metallic, roughness) *
                        light.color_intensity.rgb * light.color_intensity.w * falloff;
                }
            }
        }
    }

    let ndv = max(dot(n, v), 0.001);
    let f0 = mix(vec3<f32>(0.04), base_rgb, metallic);
    let f_ibl = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(1.0 - ndv, 5.0);
    let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic);

    let ibl_scale = frame.sky_zenith.w;
    let irradiance = textureSample(irradiance_cube, ibl_sampler, n).rgb;
    let diffuse_ibl = irradiance * base_rgb * kd_ibl * ibl_scale;

    let r_dir = reflect(-v, n);
    let prefiltered = textureSampleLevel(
        prefilter_cube,
        ibl_sampler,
        r_dir,
        roughness * MAX_REFLECTION_LOD,
    ).rgb;
    let brdf = textureSample(brdf_lut, ibl_sampler, vec2<f32>(ndv, roughness)).rg;
    let specular_ibl = prefiltered * (f0 * brdf.x + vec3<f32>(brdf.y)) * ibl_scale;

    let color = applyFog(direct + diffuse_ibl + specular_ibl + emissive_rgb, in.view_depth, frame);

    if (frame.flags.x > 0.5) {
        return vec4<f32>(color * alpha, alpha);
    }
    return vec4<f32>(color, alpha);
}
