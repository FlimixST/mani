struct SpriteUniforms {
    view_proj: mat4x4<f32>,
    params: vec4<f32>, // x = premultiply_alpha, yzw = 0
};

@group(0) @binding(0) var<uniform> sprite_u: SpriteUniforms;
@group(0) @binding(1) var sprite_tex: texture_2d<f32>;
@group(0) @binding(2) var sprite_sampler: sampler;

struct SpriteIn {
    @location(0) pos_size: vec4<f32>,       // x, y, width, height
    @location(1) pivot_rot_flip: vec4<f32>, // pivot_x, pivot_y, rotation_rad, flip_bits
    @location(2) uv_rect: vec4<f32>,        // u0, v0, u1, v1
    @location(3) color: vec4<f32>,          // linear RGBA tint
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: SpriteIn) -> VertexOut {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vid];

    let pivot = inst.pivot_rot_flip.xy;
    let rot = inst.pivot_rot_flip.z;
    let local = (c - pivot) * inst.pos_size.zw;
    let cos_r = cos(rot);
    let sin_r = sin(rot);
    let rotated = vec2<f32>(
        local.x * cos_r - local.y * sin_r,
        local.x * sin_r + local.y * cos_r,
    );
    let world_pos = inst.pos_size.xy + rotated;

    let flip_bits = u32(inst.pivot_rot_flip.w + 0.5);
    let uv_x = select(c.x, 1.0 - c.x, (flip_bits & 1u) != 0u);
    let uv_y = select(c.y, 1.0 - c.y, (flip_bits & 2u) != 0u);

    var out: VertexOut;
    out.clip_pos = sprite_u.view_proj * vec4<f32>(world_pos, 0.0, 1.0);
    out.uv = mix(inst.uv_rect.xy, inst.uv_rect.zw, vec2<f32>(uv_x, uv_y));
    out.color = inst.color;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let tex_col = textureSample(sprite_tex, sprite_sampler, in.uv);
    let out_col = tex_col * in.color;
    if (out_col.a < 0.002) {
        discard;
    }
    if (sprite_u.params.x > 0.5) {
        return vec4<f32>(out_col.rgb * out_col.a, out_col.a);
    }
    return out_col;
}
