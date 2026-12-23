// #include "common.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

struct ParticleIn {
    @location(0) pos_size: vec4<f32>,
    @location(1) color: vec4<f32>,
    @location(2) params: vec4<f32>, // x = rotation_rad, y = shape
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) shape: f32,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: ParticleIn) -> VertexOut {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[vid];
    let c = cos(inst.params.x);
    let s = sin(inst.params.x);
    let rot_corner = vec2<f32>(corner.x * c - corner.y * s, corner.x * s + corner.y * c);

    // Extract camera right and up axes from view matrix rows.
    let right = vec3<f32>(frame.view[0][0], frame.view[1][0], frame.view[2][0]);
    let up = vec3<f32>(frame.view[0][1], frame.view[1][1], frame.view[2][1]);
    let world_p = inst.pos_size.xyz + (right * rot_corner.x + up * rot_corner.y) * inst.pos_size.w;

    var out: VertexOut;
    out.clip_pos = frame.view_proj * vec4<f32>(world_p, 1.0);
    out.local_uv = corner;
    out.color = inst.color;
    out.shape = inst.params.y;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let p = in.local_uv;
    let r2 = dot(p, p);
    let shape_id = i32(in.shape + 0.5);
    var mask: f32 = 0.0;

    if (shape_id == 1) {
        let ap = abs(p);
        let cross_arm = exp(-ap.x * 14.0) * smoothstep(1.0, 0.0, ap.y) +
            exp(-ap.y * 14.0) * smoothstep(1.0, 0.0, ap.x);
        let core = exp(-r2 * 8.0);
        mask = clamp(cross_arm * 0.75 + core, 0.0, 1.0);
    } else if (shape_id == 2) {
        let q = vec2<f32>(p.x * 1.45, p.y);
        let notch = smoothstep(0.18, 0.0, abs(q.x)) * smoothstep(0.25, 0.85, q.y) * 0.35;
        let d = length(q) + notch;
        mask = smoothstep(0.95, 0.55, d);
    } else if (shape_id == 3) {
        let r = sqrt(r2);
        mask = smoothstep(0.32, 0.0, abs(r - 0.68));
    } else if (shape_id == 4) {
        let r = sqrt(r2);
        mask = pow(clamp(1.0 - r, 0.0, 1.0), 2.2) * 0.65;
    } else {
        if (r2 > 1.0) {
            discard;
        }
        mask = smoothstep(1.0, 0.15, r2);
    }

    if (mask < 0.005) {
        discard;
    }
    let alpha = in.color.a * mask;
    return vec4<f32>(in.color.rgb * alpha, alpha);
}
