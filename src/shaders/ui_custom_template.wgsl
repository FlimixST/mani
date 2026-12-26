struct UiUniforms {
    viewport: vec4<f32>, // x = width_px, y = height_px, z = premultiply_alpha, w = time_sec
};

@group(0) @binding(0) var<uniform> ui_u: UiUniforms;
@group(0) @binding(2) var ui_texture: texture_2d<f32>;
@group(0) @binding(3) var ui_sampler: sampler;

struct QuadIn {
    @location(0) rect: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) color: vec4<f32>,
    @location(3) border_color: vec4<f32>,
    @location(4) radii: vec4<f32>,
    @location(5) clip_rect: vec4<f32>,
    @location(6) params: vec4<f32>,
    @location(7) clip_radii: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) px_pos: vec2<f32>,
    @location(1) local_pos: vec2<f32>,
    @location(2) half_size: vec2<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(5) extra: vec4<f32>,
    @location(6) radii: vec4<f32>,
    @location(7) clip_rect: vec4<f32>,
    @location(8) params: vec4<f32>,
    @location(9) clip_radii: vec4<f32>,
};

struct UiShaderInput {
    px_pos: vec2<f32>,
    local_pos: vec2<f32>,
    half_size: vec2<f32>,
    uv: vec2<f32>,
    color: vec4<f32>,
    extra: vec4<f32>,
    radii: vec4<f32>,
    params: vec4<f32>,
    tex_color: vec4<f32>,
    viewport: vec2<f32>,
    time: f32,
};

fn sdRoundedBox(p: vec2<f32>, b: vec2<f32>, r: vec4<f32>) -> f32 {
    let rx = select(r.xw, r.yz, p.x > 0.0);
    let raw_rad = select(rx.x, rx.y, p.y > 0.0);
    let rad = clamp(raw_rad, 0.0, max(min(b.x, b.y), 0.0));
    let q = abs(p) - b + vec2<f32>(rad);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0))) - rad;
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, q: QuadIn) -> VertexOut {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vid];
    let raw_min = q.rect.xy;
    let raw_max = q.rect.xy + q.rect.zw;
    // Clamp quad geometry to clip rect (+1px AA margin) to avoid off-clip overdraw.
    let vis_min = max(raw_min, q.clip_rect.xy - vec2<f32>(1.0));
    let vis_max = min(raw_max, q.clip_rect.zw + vec2<f32>(1.0));
    let has_area = vis_max.x > vis_min.x && vis_max.y > vis_min.y;
    let pos = select(vec2<f32>(0.0), mix(vis_min, vis_max, c), has_area);

    let ndc_x = (pos.x / max(ui_u.viewport.x, 1.0)) * 2.0 - 1.0;
    let ndc_y = 1.0 - (pos.y / max(ui_u.viewport.y, 1.0)) * 2.0;

    let half_size = q.rect.zw * 0.5;
    let center = q.rect.xy + half_size;
    let uv_t = (pos - q.rect.xy) / max(q.rect.zw, vec2<f32>(1.0));

    var out: VertexOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.px_pos = pos;
    out.local_pos = pos - center;
    out.half_size = half_size;
    out.uv = mix(q.uv_rect.xy, q.uv_rect.zw, uv_t);
    out.color = q.color;
    out.extra = q.border_color;
    out.radii = q.radii;
    out.clip_rect = q.clip_rect;
    out.params = q.params;
    out.clip_radii = q.clip_radii;
    return out;
}

// __USER_UI_SHADER__

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Sample before any non-uniform discard to satisfy WGSL uniformity rules.
    let tex_color = textureSample(ui_texture, ui_sampler, in.uv);

    let in_bounds = in.px_pos.x >= in.clip_rect.x && in.px_pos.y >= in.clip_rect.y &&
        in.px_pos.x <= in.clip_rect.z && in.px_pos.y <= in.clip_rect.w;
    var clip_mask: f32 = select(0.0, 1.0, in_bounds);

    let max_cr = max(
        max(in.clip_radii.x, in.clip_radii.y),
        max(in.clip_radii.z, in.clip_radii.w),
    );
    if (clip_mask > 0.0 && max_cr > 0.0) {
        let clip_half = max((in.clip_rect.zw - in.clip_rect.xy) * 0.5, vec2<f32>(0.0));
        let clip_center = in.clip_rect.xy + clip_half;
        let clip_d = sdRoundedBox(in.px_pos - clip_center, clip_half, in.clip_radii);
        clip_mask = smoothstep(0.5, -0.5, clip_d);
    }

    var s_in: UiShaderInput;
    s_in.px_pos = in.px_pos;
    s_in.local_pos = in.local_pos;
    s_in.half_size = in.half_size;
    s_in.uv = in.uv;
    s_in.color = in.color;
    s_in.extra = in.extra;
    s_in.radii = in.radii;
    s_in.params = in.params;
    s_in.tex_color = tex_color;
    s_in.viewport = ui_u.viewport.xy;
    s_in.time = ui_u.viewport.w;

    var out_col = ui_shader(s_in);
    out_col.a = out_col.a * clip_mask;
    if (out_col.a < 0.002) {
        discard;
    }
    if (ui_u.viewport.z > 0.5) {
        return vec4<f32>(out_col.rgb * out_col.a, out_col.a);
    }
    return out_col;
}
