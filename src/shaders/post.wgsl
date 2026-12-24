struct PostUniforms {
    params: vec4<f32>,       // x = bloom_threshold, y = bloom_intensity, z = exposure, w = premultiplied
    texel_size: vec4<f32>,   // xy = 1/width, 1/height, z = near_plane, w = far_plane
    tint_sat: vec4<f32>,     // xyz = tint rgb, w = saturation
    grade_vig: vec4<f32>,    // x = contrast, y = vignette_strength, z = vignette_softness, w = has_blur
    dof_params: vec4<f32>,   // x = focus_dist, y = focus_range, z = dof_strength, w = time_seconds
    mme_params: vec4<f32>,   // x = ssao_strength, y = ssao_radius, z = chromatic, w = glitch
    extra_params: vec4<f32>, // x = grain, y = tone_mapper, z = has_bloom, w = unused
    custom_params: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> post_u: PostUniforms;
@group(0) @binding(1) var scene_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var blur_tex: texture_2d<f32>;
@group(0) @binding(5) var bloom_tex: texture_2d<f32>;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
    var out: VertexOut;
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid >> 1u) * 4 - 1);
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn agxDefaultContrastApprox(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

fn agxToneMap(val_in: vec3<f32>) -> vec3<f32> {
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let min_ev: f32 = -12.47393;
    let max_ev: f32 = 4.026069;
    var val = agx_mat * max(val_in, vec3<f32>(1e-6));
    val = clamp(log2(val), vec3<f32>(min_ev), vec3<f32>(max_ev));
    val = (val - min_ev) / (max_ev - min_ev);
    val = agxDefaultContrastApprox(val);
    val = agx_mat_inv * val;
    return clamp(val, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linearizeDepth(z_ndc: f32, near_p: f32, far_p: f32) -> f32 {
    return (near_p * far_p) / max(far_p - z_ndc * (far_p - near_p), 1e-4);
}

fn computeSsao(px: vec2<i32>, dims: vec2<i32>, center_lin: f32, radius_px: f32) -> f32 {
    if (center_lin > post_u.texel_size.w * 0.95) {
        return 1.0;
    }
    let angle = hash12(vec2<f32>(px)) * 6.2831853;
    let ca = cos(angle);
    let sa = sin(angle);
    let kernel = array<vec2<f32>, 8>(
        vec2<f32>( 1.0,  0.0), vec2<f32>(-1.0,  0.0),
        vec2<f32>( 0.0,  1.0), vec2<f32>( 0.0, -1.0),
        vec2<f32>( 0.7,  0.7), vec2<f32>(-0.7,  0.7),
        vec2<f32>( 0.7, -0.7), vec2<f32>(-0.7, -0.7),
    );
    let rad = clamp(radius_px * (3.0 / max(center_lin, 0.4)), 1.0, 24.0);
    var occ: f32 = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let k = kernel[i];
        let rot = vec2<f32>(k.x * ca - k.y * sa, k.x * sa + k.y * ca) * rad;
        let spx = clamp(px + vec2<i32>(rot), vec2<i32>(0), dims - vec2<i32>(1));
        let s_raw = textureLoad(depth_tex, spx, 0);
        let s_lin = linearizeDepth(s_raw, post_u.texel_size.z, post_u.texel_size.w);
        let diff = center_lin - s_lin;
        let range_check = smoothstep(0.35, 0.02, abs(diff));
        if (diff > 0.008) {
            occ += range_check;
        }
    }
    return 1.0 - (occ / 8.0);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let time = post_u.dof_params.w;
    let premul = post_u.params.w > 0.5;
    let has_blur = post_u.grade_vig.w > 0.5;
    let has_bloom = post_u.extra_params.z > 0.5;
    let glitch = post_u.mme_params.w;

    var uv = in.uv;
    if (glitch > 0.001) {
        let band = floor(uv.y * 28.0);
        let n = hash12(vec2<f32>(band, floor(time * 24.0)));
        if (n > 1.0 - glitch * 0.45) {
            uv.x = clamp(uv.x + (n - 0.5) * 0.08 * glitch, 0.0, 1.0);
        }
    }

    let center = textureSample(scene_tex, linear_sampler, uv);
    var sharp_rgb = center.rgb;

    let chrom = post_u.mme_params.z + glitch * 0.006;
    if (chrom > 0.0001) {
        let dir = (uv - vec2<f32>(0.5, 0.5)) * chrom;
        let r_s = textureSample(scene_tex, linear_sampler, clamp(uv + dir, vec2<f32>(0.0), vec2<f32>(1.0))).r;
        let b_s = textureSample(scene_tex, linear_sampler, clamp(uv - dir, vec2<f32>(0.0), vec2<f32>(1.0))).b;
        sharp_rgb = vec3<f32>(r_s, center.g, b_s);
    }

    if (premul && center.a > 1e-4) {
        sharp_rgb = sharp_rgb / center.a;
    }

    var blur_sample = vec4<f32>(sharp_rgb, center.a);
    if (has_blur) {
        blur_sample = textureSample(blur_tex, linear_sampler, uv);
    }
    var blur_rgb = blur_sample.rgb;
    if (premul && blur_sample.a > 1e-4) {
        blur_rgb = blur_sample.rgb / blur_sample.a;
    }

    let ssao_strength = post_u.mme_params.x;
    let dof_strength = post_u.dof_params.z;
    var lin_depth: f32 = 0.0;
    let px = vec2<i32>(in.clip_pos.xy);
    if (ssao_strength > 0.001 || (has_blur && dof_strength > 0.001)) {
        let dims = vec2<i32>(textureDimensions(depth_tex));
        let clamped_px = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
        let raw_depth = textureLoad(depth_tex, clamped_px, 0);
        lin_depth = linearizeDepth(raw_depth, post_u.texel_size.z, post_u.texel_size.w);
    }

    if (ssao_strength > 0.001) {
        let dims = vec2<i32>(textureDimensions(depth_tex));
        let clamped_px = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
        let ao = computeSsao(clamped_px, dims, lin_depth, post_u.mme_params.y * 4.0);
        sharp_rgb = sharp_rgb * mix(1.0, ao, clamp(ssao_strength, 0.0, 1.0));
    }

    var rgb = sharp_rgb;
    var alpha = center.a;
    if (has_blur && dof_strength > 0.001) {
        let focus_dist = post_u.dof_params.x;
        let focus_range = max(post_u.dof_params.y, 0.05);
        let coc = clamp((abs(lin_depth - focus_dist) - focus_range) / focus_range, 0.0, 1.0) * dof_strength;
        rgb = mix(sharp_rgb, blur_rgb, coc);
        alpha = mix(center.a, blur_sample.a, coc);
    }

    // Bloom buffer holds bright pixels extracted before the Kawase blur chain.
    var bloom = vec3<f32>(0.0);
    let intensity = post_u.params.y;
    if (has_bloom && intensity > 0.001) {
        bloom = max(textureSample(bloom_tex, linear_sampler, uv).rgb, vec3<f32>(0.0)) * intensity;
        rgb = rgb + bloom;
    }

    // AgX outputs sRGB-encoded values; ACES and None remain linear until gamma encoding.
    rgb = max(rgb * post_u.params.z, vec3<f32>(0.0));
    let tm = i32(post_u.extra_params.y + 0.5);
    if (tm == 0) {
        rgb = agxToneMap(rgb);
    } else if (tm == 1) {
        rgb = (rgb * (2.51 * rgb + 0.03)) / (rgb * (2.43 * rgb + 0.59) + 0.14);
        rgb = pow(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    } else {
        rgb = pow(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    }

    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    rgb = mix(vec3<f32>(luma), rgb, post_u.tint_sat.w);
    rgb = (rgb - vec3<f32>(0.5)) * post_u.grade_vig.x + vec3<f32>(0.5);
    rgb = rgb * post_u.tint_sat.xyz;

    let vig_strength = post_u.grade_vig.y;
    if (vig_strength > 0.001) {
        let d = length(in.uv - vec2<f32>(0.5, 0.5)) * 1.41421356;
        let soft = clamp(post_u.grade_vig.z, 0.05, 0.99);
        let vig = 1.0 - smoothstep(1.0 - soft, 1.0, d) * vig_strength;
        rgb = rgb * vig;
    }

    let grain = post_u.extra_params.x;
    if (grain > 0.001) {
        let g = (hash12(in.clip_pos.xy + vec2<f32>(fract(time) * 173.0, fract(time * 1.7) * 97.0)) - 0.5) * grain;
        rgb = rgb + vec3<f32>(g);
    }

    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (premul) {
        let bloom_a = clamp(dot(bloom, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
        let out_a = clamp(max(alpha, bloom_a), 0.0, 1.0);
        return vec4<f32>(rgb * out_a, out_a);
    }
    return vec4<f32>(rgb, 1.0);
}
