@group(0) @binding(0) var brdf_lut: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265359;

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

fn importanceSampleGgx(xi: vec2<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    return vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
}

fn geometrySchlickGgx(ndv: f32, roughness: f32) -> f32 {
    let a = roughness;
    let k = (a * a) * 0.5;
    return ndv / (ndv * (1.0 - k) + k);
}

fn geometrySmith(ndv: f32, ndl: f32, roughness: f32) -> f32 {
    return geometrySchlickGgx(ndv, roughness) * geometrySchlickGgx(ndl, roughness);
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(brdf_lut);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let ndv = max((f32(gid.x) + 0.5) / f32(dims.x), 0.001);
    let roughness = max((f32(gid.y) + 0.5) / f32(dims.y), 0.001);

    let v = vec3<f32>(sqrt(max(1.0 - ndv * ndv, 0.0)), 0.0, ndv);
    var a: f32 = 0.0;
    var b: f32 = 0.0;

    const SAMPLE_COUNT: u32 = 64u;
    for (var i = 0u; i < SAMPLE_COUNT; i++) {
        let xi = hammersley(i, SAMPLE_COUNT);
        let h = importanceSampleGgx(xi, roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);
        let ndl = max(l.z, 0.0);
        let ndh = max(h.z, 0.0);
        let vdh = max(dot(v, h), 0.0);
        if (ndl > 0.0) {
            let g = geometrySmith(ndv, ndl, roughness);
            let g_vis = (g * vdh) / max(ndh * ndv, 1e-4);
            let fc = pow(1.0 - vdh, 5.0);
            a += (1.0 - fc) * g_vis;
            b += fc * g_vis;
        }
    }
    let scale = 1.0 / f32(SAMPLE_COUNT);
    textureStore(brdf_lut, vec2<i32>(gid.xy), vec4<f32>(a * scale, b * scale, 0.0, 1.0));
}
