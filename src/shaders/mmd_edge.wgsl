// #include "common.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(1) @binding(0) var<uniform> mat_u: MaterialUniforms;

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

@vertex
fn vs_main(in: VertexIn, inst: InstanceIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(inst.model_c0, inst.model_c1, inst.model_c2, inst.model_c3);
    let world_p = model * vec4<f32>(in.position, 1.0);
    let wn_raw = normalMatrix(model) * in.normal;
    let wn_len = length(wn_raw);
    let world_n = select(vec3<f32>(0.0, 1.0, 0.0), wn_raw / wn_len, wn_len > 1e-6);
    var clip = frame.view_proj * world_p;

    let view_n = (frame.view * vec4<f32>(world_n, 0.0)).xy;
    let vn_len = length(view_n);
    if (vn_len > 1e-5) {
        let screen_n = view_n / vn_len;
        let px_width = clamp(mat_u.params.z * in.edge_scale * 900.0, 0.0, 4.0);
        clip.x += screen_n.x * px_width * (2.0 * frame.inv_viewport.x) * clip.w;
        clip.y += screen_n.y * px_width * (2.0 * frame.inv_viewport.y) * clip.w;
    }
    return clip;
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    let a = mat_u.edge_color.a * mat_u.base_color.a;
    if (a < 0.05) {
        discard;
    }
    let rgb = max(mat_u.edge_color.rgb, vec3<f32>(0.0));
    if (frame.flags.x > 0.5) {
        return vec4<f32>(rgb * a, a);
    }
    return vec4<f32>(rgb, a);
}
