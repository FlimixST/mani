// #include "common.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var shadow_map: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(7) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(8) var<storage, read> cluster_ranges: array<ClusterRange>;
@group(0) @binding(9) var<storage, read> cluster_indices: array<u32>;

@group(1) @binding(0) var<uniform> mat_u: MaterialUniforms;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var toon_tex: texture_2d<f32>;
@group(1) @binding(3) var sphere_tex: texture_2d<f32>;
@group(1) @binding(5) var linear_sampler: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) edge_scale: f32,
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
    @location(4) inst_color: vec4<f32>,
    @location(5) inst_emissive: vec4<f32>,
};

fn computeTexMulFactor(tex_color: vec3<f32>, factor: vec4<f32>) -> vec3<f32> {
    let ret = tex_color * factor.rgb;
    return mix(vec3<f32>(1.0, 1.0, 1.0), ret, factor.a);
}

fn computeTexAddFactor(tex_color: vec3<f32>, factor: vec4<f32>) -> vec3<f32> {
    let ret = tex_color + (tex_color - vec3<f32>(1.0)) * factor.a;
    return max(ret, vec3<f32>(0.0)) + factor.rgb;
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
    out.uv = in.uv;
    out.view_depth = -(frame.view * world_p).z;
    out.inst_color = inst.color_tint;
    out.inst_emissive = inst.emissive_add;
    return out;
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.world_normal);
    if (!is_front) {
        n = -n;
    }
    let l = normalize(-frame.light_dir.xyz);
    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let ndl = dot(n, l);
    let shadow = sampleShadow(
        in.world_pos,
        in.view_depth,
        mat_u.params.y,
        frame,
        shadow_map,
        shadow_sampler,
    );

    // Sample all textures before discard so quad derivatives remain valid on alpha edges.
    let tex = textureSample(albedo_tex, linear_sampler, in.uv);
    let vn = normalize((frame.view * vec4<f32>(n, 0.0)).xyz);
    let suv = vec2<f32>(vn.x * 0.5 + 0.5, 0.5 - vn.y * 0.5);
    let sph_raw = textureSample(sphere_tex, linear_sampler, suv).rgb;
    let ln = clamp((ndl * 0.5 + 0.5) * mix(0.35, 1.0, shadow), 0.01, 0.99);
    let toon_raw = textureSample(toon_tex, linear_sampler, vec2<f32>(0.5, 1.0 - ln)).rgb;

    let alpha = tex.a * mat_u.base_color.a * in.inst_color.a;
    if (alpha < mat_u.ambient_color.w) {
        discard;
    }

    var tex_rgb = computeTexMulFactor(tex.rgb, mat_u.tex_mul_factor);
    tex_rgb = computeTexAddFactor(tex_rgb, mat_u.tex_add_factor);

    // Preserve HDR directional light intensity for bloom and tonemapping.
    var color = max(
        mat_u.base_color.rgb * in.inst_color.rgb * frame.light_color.rgb + mat_u.ambient_color.rgb * frame.ambient_color.rgb,
        vec3<f32>(0.0),
    );
    color = color * tex_rgb;

    let sphere_mode = i32(mat_u.params.x + 0.5);
    if (sphere_mode > 0) {
        var sph = computeTexMulFactor(sph_raw, mat_u.sphere_mul_factor);
        sph = computeTexAddFactor(sph, mat_u.sphere_add_factor);
        if (sphere_mode == 1) {
            color = color * sph;
        } else if (sphere_mode == 2) {
            color = color + sph;
        }
    }

    var toon_rgb = computeTexMulFactor(toon_raw, mat_u.toon_mul_factor);
    toon_rgb = computeTexAddFactor(toon_rgb, mat_u.toon_add_factor);
    color = color * toon_rgb;

    if (frame.flags.z > 0.5) {
        let cidx = clusterIndex(in.clip_pos.xy, in.view_depth, frame.inv_viewport, frame.cluster_params);
        let range = cluster_ranges[cidx];
        for (var i = 0u; i < range.count; i++) {
            let light = lights[cluster_indices[range.offset + i]];
            let to_l = light.pos_range.xyz - in.world_pos;
            let dist = length(to_l);
            if (dist < light.pos_range.w && dist > 1e-4) {
                let l_dir = to_l / dist;
                let p_ndl = max(dot(n, l_dir), 0.0);
                let atten = clamp(1.0 - (dist / light.pos_range.w), 0.0, 1.0);
                var falloff = atten * atten;
                if (light.dir_kind.w > 0.5) {
                    let spot_cos = dot(-l_dir, normalize(light.dir_kind.xyz));
                    falloff *= smoothstep(light.cone_pad.y, light.cone_pad.x, spot_cos);
                }
                color += tex_rgb * mat_u.base_color.rgb * light.color_intensity.rgb *
                    light.color_intensity.w * p_ndl * falloff;
            }
        }
    }

    if (mat_u.specular_power.w > 0.5) {
        let h = normalize(l + v);
        let spec = pow(max(dot(n, h), 0.0), mat_u.specular_power.w);
        color = color + mat_u.specular_power.xyz * frame.light_color.rgb * spec * mix(0.25, 1.0, shadow);
    }

    color = applyFog(color + in.inst_emissive.rgb, in.view_depth, frame);

    if (frame.flags.x > 0.5) {
        return vec4<f32>(color * alpha, alpha);
    }
    return vec4<f32>(color, alpha);
}
