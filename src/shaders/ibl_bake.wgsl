struct BakeParams {
    zenith: vec4<f32>,
    horizon: vec4<f32>,
    ground: vec4<f32>,
    extra: vec4<f32>, // x = roughness, y = face_size, z = use_equirect, w = unused
};

@group(0) @binding(0) var<uniform> bake_u: BakeParams;
@group(0) @binding(1) var equirect_tex: texture_2d<f32>;
@group(0) @binding(2) var env_cube_tex: texture_cube<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var dst_cube: texture_storage_2d_array<rgba16float, write>;

const PI: f32 = 3.14159265359;

fn cubeDir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let u = uv.x * 2.0 - 1.0;
    let v = 1.0 - uv.y * 2.0;
    switch (face) {
        case 0u: { return normalize(vec3<f32>( 1.0,  v,   -u)); }
        case 1u: { return normalize(vec3<f32>(-1.0,  v,    u)); }
        case 2u: { return normalize(vec3<f32>(   u,  1.0, -v)); }
        case 3u: { return normalize(vec3<f32>(   u, -1.0,  v)); }
        case 4u: { return normalize(vec3<f32>(   u,  v,   1.0)); }
        default: { return normalize(vec3<f32>(  -u,  v,  -1.0)); }
    }
}

fn evalProceduralSky(dir: vec3<f32>) -> vec3<f32> {
    if (dir.y >= 0.0) {
        let t = pow(clamp(dir.y, 0.0, 1.0), 0.55);
        return mix(bake_u.horizon.xyz, bake_u.zenith.xyz, t);
    }
    let t = pow(clamp(-dir.y, 0.0, 1.0), 0.5);
    return mix(bake_u.horizon.xyz, bake_u.ground.xyz, t);
}

fn dirToEquirectUv(dir: vec3<f32>) -> vec2<f32> {
    let phi = atan2(dir.z, dir.x);
    let theta = asin(clamp(dir.y, -1.0, 1.0));
    return vec2<f32>(phi / (2.0 * PI) + 0.5, 0.5 - theta / PI);
}

fn radicalInverseVdc(bits_in: u32) -> f32 {
    var bits = (bits_in << 16u) | (bits_in >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radicalInverseVdc(i));
}

fn importanceSampleGgx(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let h = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return normalize(tangent * h.x + bitangent * h.y + n * h.z);
}

@compute @workgroup_size(8, 8, 1)
fn cs_env_cube(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = u32(bake_u.extra.y);
    if (gid.x >= size || gid.y >= size || gid.z >= 6u) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / f32(size);
    let dir = cubeDir(gid.z, uv);
    var rgb: vec3<f32>;
    if (bake_u.extra.z > 0.5) {
        rgb = textureSampleLevel(equirect_tex, linear_sampler, dirToEquirectUv(dir), 0.0).rgb;
    } else {
        rgb = evalProceduralSky(dir);
    }
    textureStore(dst_cube, vec2<i32>(gid.xy), i32(gid.z), vec4<f32>(rgb, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_irradiance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = u32(bake_u.extra.y);
    if (gid.x >= size || gid.y >= size || gid.z >= 6u) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / f32(size);
    let n = cubeDir(gid.z, uv);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.999);
    let right = normalize(cross(up, n));
    let ortho_up = cross(n, right);

    var irr = vec3<f32>(0.0);
    var samples: f32 = 0.0;
    let delta: f32 = 0.15;
    for (var phi: f32 = 0.0; phi < 2.0 * PI; phi += delta) {
        for (var theta: f32 = 0.0; theta < 0.5 * PI; theta += delta) {
            let sin_t = sin(theta);
            let cos_t = cos(theta);
            let t_sample = vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
            let s_dir = t_sample.x * right + t_sample.y * ortho_up + t_sample.z * n;
            irr += textureSampleLevel(env_cube_tex, linear_sampler, s_dir, 0.0).rgb * cos_t * sin_t;
            samples += 1.0;
        }
    }
    irr = PI * irr / max(samples, 1.0);
    textureStore(dst_cube, vec2<i32>(gid.xy), i32(gid.z), vec4<f32>(irr, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_prefilter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = u32(bake_u.extra.y);
    if (gid.x >= size || gid.y >= size || gid.z >= 6u) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / f32(size);
    let n = cubeDir(gid.z, uv);
    let r = n;
    let v = r;
    let roughness = bake_u.extra.x;

    var prefiltered = vec3<f32>(0.0);
    var total_weight: f32 = 0.0;
    const SAMPLE_COUNT: u32 = 64u;
    for (var i = 0u; i < SAMPLE_COUNT; i++) {
        let xi = hammersley(i, SAMPLE_COUNT);
        let h = importanceSampleGgx(xi, n, roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);
        let ndl = max(dot(n, l), 0.0);
        if (ndl > 0.0) {
            prefiltered += textureSampleLevel(env_cube_tex, linear_sampler, l, 0.0).rgb * ndl;
            total_weight += ndl;
        }
    }
    prefiltered = prefiltered / max(total_weight, 1e-4);
    textureStore(dst_cube, vec2<i32>(gid.xy), i32(gid.z), vec4<f32>(prefiltered, 1.0));
}
