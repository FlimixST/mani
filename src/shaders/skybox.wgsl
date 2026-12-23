// #include "common.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(6) var ibl_sampler: sampler;
@group(0) @binding(10) var env_cube: texture_cube<f32>;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
    var out: VertexOut;
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid >> 1u) * 4 - 1);
    out.clip_pos = vec4<f32>(x, y, 1.0, 1.0);
    out.ndc = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let world_h = frame.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(world_h.xyz / world_h.w - frame.camera_pos.xyz);

    if (frame.sky_ground.w > 1.5) {
        let env_rgb = textureSample(env_cube, ibl_sampler, dir).rgb;
        return vec4<f32>(env_rgb, 1.0);
    }

    let y = dir.y;
    var sky: vec3<f32>;
    if (y >= 0.0) {
        let t = pow(clamp(y, 0.0, 1.0), 0.55);
        sky = mix(frame.sky_horizon.xyz, frame.sky_zenith.xyz, t);
    } else {
        let t = pow(clamp(-y, 0.0, 1.0), 0.5);
        sky = mix(frame.sky_horizon.xyz, frame.sky_ground.xyz, t);
    }

    let sun_dir = normalize(-frame.light_dir.xyz);
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let halo = pow(sun_dot, 24.0) * 0.25;
    let disk = smoothstep(frame.sky_horizon.w, min(frame.sky_horizon.w + 0.0025, 0.9999), sun_dot);
    sky += frame.light_color.xyz * (halo + disk * 1.8);

    return vec4<f32>(sky, 1.0);
}
