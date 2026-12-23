// #include "common.wgsl"

struct ShadowCascadeUniforms {
    light_view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> shadow_u: ShadowCascadeUniforms;

@group(1) @binding(0) var<uniform> mat_u: MaterialUniforms;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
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
};

struct MaskVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(in: VertexIn, inst: InstanceIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(inst.model_c0, inst.model_c1, inst.model_c2, inst.model_c3);
    let world_p = model * vec4<f32>(in.position, 1.0);
    return shadow_u.light_view_proj * world_p;
}

@vertex
fn vs_mask(in: VertexIn, inst: InstanceIn) -> MaskVertexOut {
    let model = mat4x4<f32>(inst.model_c0, inst.model_c1, inst.model_c2, inst.model_c3);
    let world_p = model * vec4<f32>(in.position, 1.0);
    var out: MaskVertexOut;
    out.clip_pos = shadow_u.light_view_proj * world_p;
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_mask(in: MaskVertexOut) {
    let tex_alpha = textureSample(albedo_tex, linear_sampler, in.uv).a;
    let alpha = tex_alpha * mat_u.base_color.a;
    if (alpha < mat_u.ambient_color.w) {
        discard;
    }
}
