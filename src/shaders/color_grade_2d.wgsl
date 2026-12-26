struct ColorGradeUniforms {
    tint_sat: vec4<f32>,      // xyz = tint rgb, w = saturation
    grade_exp: vec4<f32>,     // x = exposure, y = contrast, z = chromatic_aberration, w = grain
    vignette_time: vec4<f32>, // x = vignette_strength, y = vignette_softness, z = time_seconds, w = premultiplied
    texel_size: vec4<f32>,    // xy = 1/width, 1/height, zw = width, height
};

@group(0) @binding(0) var<uniform> grade_u: ColorGradeUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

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

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let premul = grade_u.vignette_time.w > 0.5;
    let center = textureSample(src_tex, linear_sampler, uv);
    var rgb = center.rgb;
    let alpha = center.a;

    let chrom = grade_u.grade_exp.z;
    if (chrom > 0.0001) {
        let dir = (uv - vec2<f32>(0.5, 0.5)) * chrom;
        let r_s = textureSample(src_tex, linear_sampler, clamp(uv + dir, vec2<f32>(0.0), vec2<f32>(1.0))).r;
        let b_s = textureSample(src_tex, linear_sampler, clamp(uv - dir, vec2<f32>(0.0), vec2<f32>(1.0))).b;
        rgb = vec3<f32>(r_s, center.g, b_s);
    }

    if (premul && alpha > 1e-4) {
        rgb = rgb / alpha;
    }

    rgb = max(rgb * grade_u.grade_exp.x, vec3<f32>(0.0));

    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    rgb = mix(vec3<f32>(luma), rgb, grade_u.tint_sat.w);
    rgb = (rgb - vec3<f32>(0.5)) * grade_u.grade_exp.y + vec3<f32>(0.5);
    rgb = rgb * grade_u.tint_sat.xyz;

    let vig_strength = grade_u.vignette_time.x;
    if (vig_strength > 0.001) {
        let d = length(uv - vec2<f32>(0.5, 0.5)) * 1.41421356;
        let soft = clamp(grade_u.vignette_time.y, 0.05, 0.99);
        let vig = 1.0 - smoothstep(1.0 - soft, 1.0, d) * vig_strength;
        rgb = rgb * vig;
    }

    let grain = grade_u.grade_exp.w;
    if (grain > 0.001) {
        let time = grade_u.vignette_time.z;
        let g = (hash12(in.clip_pos.xy + vec2<f32>(fract(time) * 173.0, fract(time * 1.7) * 97.0)) - 0.5) * grain;
        rgb = rgb + vec3<f32>(g);
    }

    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (premul) {
        return vec4<f32>(rgb * alpha, alpha);
    }
    return vec4<f32>(rgb, alpha);
}
