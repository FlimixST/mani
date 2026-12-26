struct TextureFilterUniforms {
    viewport: vec4<f32>, // x = width_px, y = height_px, z = 1/width_px, w = 1/height_px
    params: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> filter_u: TextureFilterUniforms;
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

// __USER_TEXTURE_FILTER__

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let color = textureSample(src_tex, linear_sampler, in.uv);
    return texture_filter(in.uv, color, filter_u.params);
}
