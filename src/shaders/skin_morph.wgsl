struct SkinParams {
    vertex_count: u32,
    has_morphs: u32,
    has_sdef: u32,
    pad1: u32,
};

struct BaseVertex {
    pos_u: vec4<f32>,
    norm_v: vec4<f32>,
    tangent: vec4<f32>,
    joints_edge: vec4<u32>,
    weights: vec4<f32>,
};

struct MorphDelta {
    morph_index: u32,
    dx: f32,
    dy: f32,
    dz: f32,
    du: f32,
    dv: f32,
};

struct SdefVertex {
    c_flag: vec4<f32>,
    cr0_pad: vec4<f32>,
    cr1_pad: vec4<f32>,
};

struct SkinnedVertex {
    px: f32,
    py: f32,
    pz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
    u: f32,
    v: f32,
    edge_scale: f32,
    tx: f32,
    ty: f32,
    tz: f32,
    tw: f32,
};

@group(0) @binding(0) var<uniform> params: SkinParams;
@group(0) @binding(1) var<storage, read> base_vertices: array<BaseVertex>;
@group(0) @binding(2) var<storage, read> bones: array<mat4x4<f32>>;
@group(0) @binding(3) var<storage, read> morph_ranges: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> morph_deltas: array<MorphDelta>;
@group(0) @binding(5) var<storage, read> morph_weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_vertices: array<SkinnedVertex>;
@group(0) @binding(7) var<storage, read> sdef_vertices: array<SdefVertex>;

fn safeNormalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    return select(fallback, v / l, l > 1e-6);
}

fn mat3ToQuat(m: mat4x4<f32>) -> vec4<f32> {
    let c0 = safeNormalize(m[0].xyz, vec3<f32>(1.0, 0.0, 0.0));
    let c1 = safeNormalize(m[1].xyz, vec3<f32>(0.0, 1.0, 0.0));
    let c2 = safeNormalize(m[2].xyz, vec3<f32>(0.0, 0.0, 1.0));
    let trace = c0.x + c1.y + c2.z;
    if (trace > 0.0) {
        let s = sqrt(trace + 1.0) * 2.0;
        return normalize(vec4<f32>(
            (c1.z - c2.y) / s,
            (c2.x - c0.z) / s,
            (c0.y - c1.x) / s,
            0.25 * s,
        ));
    }
    if (c0.x > c1.y && c0.x > c2.z) {
        let s = sqrt(max(1.0 + c0.x - c1.y - c2.z, 1e-8)) * 2.0;
        return normalize(vec4<f32>(
            0.25 * s,
            (c1.x + c0.y) / s,
            (c2.x + c0.z) / s,
            (c1.z - c2.y) / s,
        ));
    }
    if (c1.y > c2.z) {
        let s = sqrt(max(1.0 + c1.y - c0.x - c2.z, 1e-8)) * 2.0;
        return normalize(vec4<f32>(
            (c1.x + c0.y) / s,
            0.25 * s,
            (c2.y + c1.z) / s,
            (c2.x - c0.z) / s,
        ));
    }
    let s = sqrt(max(1.0 + c2.z - c0.x - c1.y, 1e-8)) * 2.0;
    return normalize(vec4<f32>(
        (c2.x + c0.z) / s,
        (c2.y + c1.z) / s,
        0.25 * s,
        (c0.y - c1.x) / s,
    ));
}

fn quatSlerp(a: vec4<f32>, b_in: vec4<f32>, t: f32) -> vec4<f32> {
    var b = b_in;
    var d = dot(a, b);
    if (d < 0.0) {
        d = -d;
        b = -b;
    }
    if (d > 0.9995) {
        return normalize(mix(a, b, t));
    }
    let theta = acos(clamp(d, -1.0, 1.0));
    let sin_t = sin(theta);
    let w0 = sin((1.0 - t) * theta) / sin_t;
    let w1 = sin(t * theta) / sin_t;
    return normalize(a * w0 + b * w1);
}

fn quatRotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn computeSkinMatrix(joints_packed: vec2<u32>, weights: vec4<f32>) -> mat4x4<f32> {
    let max_idx = arrayLength(&bones) - 1u;
    let j0 = min(joints_packed.x & 0xffffu, max_idx);
    let j1 = min(joints_packed.x >> 16u, max_idx);
    let j2 = min(joints_packed.y & 0xffffu, max_idx);
    let j3 = min(joints_packed.y >> 16u, max_idx);
    return bones[j0] * weights.x +
        bones[j1] * weights.y +
        bones[j2] * weights.z +
        bones[j3] * weights.w;
}

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.vertex_count) {
        return;
    }

    let bv = base_vertices[idx];
    var pos = bv.pos_u.xyz;
    var uv = vec2<f32>(bv.pos_u.w, bv.norm_v.w);

    if (params.has_morphs != 0u) {
        let range = morph_ranges[idx];
        let end = range.x + range.y;
        for (var i = range.x; i < end; i = i + 1u) {
            let d = morph_deltas[i];
            let w = morph_weights[d.morph_index];
            if (abs(w) > 1e-5) {
                pos += vec3<f32>(d.dx, d.dy, d.dz) * w;
                uv += vec2<f32>(d.du, d.dv) * w;
            }
        }
    }

    var skinned_p: vec3<f32>;
    var skinned_n: vec3<f32>;
    var skinned_t = vec3<f32>(0.0);
    var used_sdef = false;
    let has_tangent = abs(bv.tangent.w) > 0.5;

    if (params.has_sdef != 0u) {
        let sd = sdef_vertices[idx];
        if (sd.c_flag.w > 0.5) {
            let max_idx = arrayLength(&bones) - 1u;
            let j0 = min(bv.joints_edge.x & 0xffffu, max_idx);
            let j1 = min(bv.joints_edge.x >> 16u, max_idx);
            let w0 = bv.weights.x;
            let w1 = 1.0 - w0;
            let m0 = bones[j0];
            let m1 = bones[j1];
            let q0 = mat3ToQuat(m0);
            let q1 = mat3ToQuat(m1);
            let q = quatSlerp(q0, q1, w1);
            let c = sd.c_flag.xyz;
            let p0 = (m0 * vec4<f32>(sd.cr0_pad.xyz, 1.0)).xyz;
            let p1 = (m1 * vec4<f32>(sd.cr1_pad.xyz, 1.0)).xyz;
            skinned_p = quatRotate(q, pos - c) + p0 * w0 + p1 * w1;
            skinned_n = safeNormalize(quatRotate(q, bv.norm_v.xyz), vec3<f32>(0.0, 1.0, 0.0));
            if (has_tangent) {
                skinned_t = safeNormalize(quatRotate(q, bv.tangent.xyz), vec3<f32>(1.0, 0.0, 0.0));
            }
            used_sdef = true;
        }
    }

    if (!used_sdef) {
        let skin = computeSkinMatrix(bv.joints_edge.xy, bv.weights);
        skinned_p = (skin * vec4<f32>(pos, 1.0)).xyz;
        let skinned_n_raw = (skin * vec4<f32>(bv.norm_v.xyz, 0.0)).xyz;
        skinned_n = safeNormalize(skinned_n_raw, vec3<f32>(0.0, 1.0, 0.0));
        if (has_tangent) {
            let skinned_t_raw = (skin * vec4<f32>(bv.tangent.xyz, 0.0)).xyz;
            skinned_t = safeNormalize(skinned_t_raw, vec3<f32>(1.0, 0.0, 0.0));
        }
    }

    out_vertices[idx] = SkinnedVertex(
        skinned_p.x,
        skinned_p.y,
        skinned_p.z,
        skinned_n.x,
        skinned_n.y,
        skinned_n.z,
        uv.x,
        uv.y,
        bitcast<f32>(bv.joints_edge.z),
        skinned_t.x,
        skinned_t.y,
        skinned_t.z,
        bv.tangent.w,
    );
}
