struct BlurUniforms {
    texel_size: vec4<f32>,   // xy = 1/src_w, 1/src_h, z = offset, w = mode (0=down, 1=up, 2=bright_down)
    bloom_params: vec4<f32>, // x = threshold, y = premultiplied, z = unused, w = unused
};

@group(0) @binding(0) var<uniform> blur_u: BlurUniforms;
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

fn extractBright(sample_in: vec4<f32>, threshold: f32, premul: bool) -> vec4<f32> {
    var c = max(sample_in.rgb, vec3<f32>(0.0));
    if (premul && sample_in.a > 1e-4) {
        c = c / sample_in.a;
    }
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let knee = max(luma - threshold, 0.0) / max(luma, 1e-4);
    let bright = c * knee;
    let bright_a = clamp(dot(bright, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    return vec4<f32>(bright, bright_a);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let hp = blur_u.texel_size.xy * blur_u.texel_size.z;
    let uv = in.uv;
    let mode = blur_u.texel_size.w;

    if (mode > 1.5) {
        // Bright-pass extraction before Dual Kawase downsample.
        let thr = blur_u.bloom_params.x;
        let premul = blur_u.bloom_params.y > 0.5;
        var sum = extractBright(textureSample(src_tex, linear_sampler, uv), thr, premul) * 4.0;
        sum += extractBright(textureSample(src_tex, linear_sampler, uv + vec2<f32>(-hp.x, -hp.y)), thr, premul);
        sum += extractBright(textureSample(src_tex, linear_sampler, uv + vec2<f32>( hp.x, -hp.y)), thr, premul);
        sum += extractBright(textureSample(src_tex, linear_sampler, uv + vec2<f32>(-hp.x,  hp.y)), thr, premul);
        sum += extractBright(textureSample(src_tex, linear_sampler, uv + vec2<f32>( hp.x,  hp.y)), thr, premul);
        return sum / 8.0;
    }

    if (mode < 0.5) {
        // Dual Kawase downsample (5-tap).
        var sum = textureSample(src_tex, linear_sampler, uv) * 4.0;
        sum += textureSample(src_tex, linear_sampler, uv + vec2<f32>(-hp.x, -hp.y));
        sum += textureSample(src_tex, linear_sampler, uv + vec2<f32>( hp.x, -hp.y));
        sum += textureSample(src_tex, linear_sampler, uv + vec2<f32>(-hp.x,  hp.y));
        sum += textureSample(src_tex, linear_sampler, uv + vec2<f32>( hp.x,  hp.y));
        return sum / 8.0;
    }

    // Dual Kawase upsample (8-tap tent).
    var sum = vec4<f32>(0.0);
    sum += textureSample(src_tex, linear_sampler, uv + vec2<f32>(-hp.x * 2.0, 0.0));
    sum += textureSample(src_tex, linear_sampler, uv + vec2<f32>( hp.x * 2.0, 0.0));
    sum += textureSample(src_tex, linear_sampler, uv + vec2<f32>(0.0, -hp.y * 2.0));
    sum += textureSample(src_tex, linear_sampler, uv + vec2<f32>(0.0,  hp.y * 2.0));
    sum += textureSample(src_tex, linear_sampler, uv + vec2<f32>(-hp.x, -hp.y)) * 2.0;
    sum += textureSample(src_tex, linear_sampler, uv + vec2<f32>( hp.x, -hp.y)) * 2.0;
    sum += textureSample(src_tex, linear_sampler, uv + vec2<f32>(-hp.x,  hp.y)) * 2.0;
    sum += textureSample(src_tex, linear_sampler, uv + vec2<f32>( hp.x,  hp.y)) * 2.0;
    return sum / 12.0;
}
