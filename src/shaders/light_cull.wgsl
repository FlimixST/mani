// #include "common.wgsl"

struct ClusterCullUniforms {
    view: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    params: vec4<f32>, // x = near, y = far, z = light_count, w = log(far/near)
    grid: vec4<u32>,   // x = cx, y = cy, z = cz, w = max_per_cluster
};

@group(0) @binding(0) var<uniform> cull_u: ClusterCullUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2) var<storage, read_write> cluster_ranges: array<ClusterRange>;
@group(0) @binding(3) var<storage, read_write> cluster_indices: array<u32>;

fn unprojectNdc(ndc_xy: vec2<f32>, z_ndc: f32) -> vec3<f32> {
    let p = cull_u.inv_proj * vec4<f32>(ndc_xy, z_ndc, 1.0);
    return p.xyz / p.w;
}

fn intersectRayZ(dir: vec3<f32>, target_z: f32) -> vec3<f32> {
    return dir * (target_z / min(dir.z, -1e-5));
}

fn sphereIntersectsAabb(
    center: vec3<f32>,
    radius: f32,
    aabb_min: vec3<f32>,
    aabb_max: vec3<f32>,
) -> bool {
    let closest = clamp(center, aabb_min, aabb_max);
    let diff = center - closest;
    return dot(diff, diff) <= radius * radius;
}

@compute @workgroup_size(4, 4, 4)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cx = cull_u.grid.x;
    let cy = cull_u.grid.y;
    let cz = cull_u.grid.z;
    if (gid.x >= cx || gid.y >= cy || gid.z >= cz) {
        return;
    }

    let tile_idx = gid.x + gid.y * cx + gid.z * cx * cy;
    let max_per_cluster = cull_u.grid.w;
    let base_offset = tile_idx * max_per_cluster;

    let near_p = cull_u.params.x;
    let far_p = cull_u.params.y;
    let light_count = u32(cull_u.params.z + 0.5);

    if (light_count == 0u) {
        cluster_ranges[tile_idx] = ClusterRange(base_offset, 0u);
        return;
    }

    // Exponential depth slices in right-handed view space (-Z forward).
    let z_near = -near_p * pow(far_p / near_p, f32(gid.z) / f32(cz));
    let z_far = -near_p * pow(far_p / near_p, f32(gid.z + 1u) / f32(cz));

    let min_x = (f32(gid.x) / f32(cx)) * 2.0 - 1.0;
    let max_x = (f32(gid.x + 1u) / f32(cx)) * 2.0 - 1.0;
    let max_y = 1.0 - (f32(gid.y) / f32(cy)) * 2.0;
    let min_y = 1.0 - (f32(gid.y + 1u) / f32(cy)) * 2.0;

    let ray_bl = unprojectNdc(vec2<f32>(min_x, min_y), 1.0);
    let ray_tr = unprojectNdc(vec2<f32>(max_x, max_y), 1.0);

    let p_min_near = intersectRayZ(ray_bl, z_near);
    let p_min_far = intersectRayZ(ray_bl, z_far);
    let p_max_near = intersectRayZ(ray_tr, z_near);
    let p_max_far = intersectRayZ(ray_tr, z_far);

    let aabb_min = min(min(p_min_near, p_min_far), min(p_max_near, p_max_far));
    let aabb_max = max(max(p_min_near, p_min_far), max(p_max_near, p_max_far));

    var count: u32 = 0u;
    for (var i = 0u; i < light_count; i++) {
        let light = lights[i];
        let view_pos = (cull_u.view * vec4<f32>(light.pos_range.xyz, 1.0)).xyz;
        if (sphereIntersectsAabb(view_pos, light.pos_range.w, aabb_min, aabb_max)) {
            if (count < max_per_cluster) {
                cluster_indices[base_offset + count] = i;
                count += 1u;
            }
        }
    }

    cluster_ranges[tile_idx] = ClusterRange(base_offset, count);
}
