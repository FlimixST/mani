struct UiUniforms {
    viewport: vec4<f32>, // x = width_px, y = height_px, z = premultiply_alpha, w = 0
};

@group(0) @binding(0) var<uniform> ui_u: UiUniforms;
@group(0) @binding(1) var glyph_atlas: texture_2d<f32>;
@group(0) @binding(2) var icon_atlas: texture_2d<f32>;
@group(0) @binding(3) var ui_sampler: sampler;

struct QuadIn {
    @location(0) rect: vec4<f32>,         // x, y, w, h
    @location(1) uv_rect: vec4<f32>,      // u0, v0, u1, v1
    @location(2) color: vec4<f32>,        // fill / tint / gradient start
    @location(3) border_color: vec4<f32>, // border rgba / gradient end
    @location(4) radii: vec4<f32>,        // tl, tr, br, bl
    @location(5) clip_rect: vec4<f32>,    // x0, y0, x1, y1
    @location(6) params: vec4<f32>,       // x = kind (0=rect,1=glyph,2=icon,3=shadow,4=gradient)
    @location(7) clip_radii: vec4<f32>,   // rounded clip tl, tr, br, bl
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) px_pos: vec2<f32>,
    @location(1) local_pos: vec2<f32>,
    @location(2) half_size: vec2<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(5) border_color: vec4<f32>,
    @location(6) radii: vec4<f32>,
    @location(7) clip_rect: vec4<f32>,
    @location(8) params: vec4<f32>,
    @location(9) clip_radii: vec4<f32>,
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
    let is_shadow = abs(q.params.x - 3.0) < 0.5;
    let pad = select(0.0, q.params.z * 2.0, is_shadow);
    let raw_min = q.rect.xy - vec2<f32>(pad);
    let raw_max = q.rect.xy + q.rect.zw + vec2<f32>(pad);
    // Clamp quad geometry to the clip rect (+1px AA margin) to eliminate off-clip overdraw.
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
    out.border_color = q.border_color;
    out.radii = q.radii;
    out.clip_rect = q.clip_rect;
    out.params = q.params;
    out.clip_radii = q.clip_radii;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Sample before any non-uniform discard to satisfy WGSL uniformity rules.
    let glyph_cov = textureSample(glyph_atlas, ui_sampler, in.uv).r;
    let icon_col = textureSample(icon_atlas, ui_sampler, in.uv);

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

    let kind = i32(in.params.x + 0.5);
    var out_col = vec4<f32>(0.0);

    if (kind == 1) {
        // Compensate sRGB blending gamma so light text on dark surfaces keeps
        // uniform stem weight across subpixel phases without bloating dark text.
        let fg_luma = dot(in.color.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let gamma_exp = mix(1.15, 0.58, fg_luma);
        let alpha = pow(max(glyph_cov, 0.0), gamma_exp) * in.color.a;
        out_col = vec4<f32>(in.color.rgb, alpha);
    } else if (kind == 2) {
        let d = sdRoundedBox(in.local_pos, in.half_size, in.radii);
        let mask = smoothstep(0.5, -0.5, d);
        let sample_a = select(icon_col.a, 1.0, in.params.y > 0.5);
        let c = vec4<f32>(icon_col.rgb, sample_a) * in.color;
        out_col = vec4<f32>(c.rgb, c.a * mask);
    } else if (kind == 3) {
        let d = sdRoundedBox(in.local_pos, in.half_size, in.radii);
        let blur = max(in.params.z, 1.0);
        let a = (1.0 - smoothstep(-blur * 0.5, blur * 1.5, d)) * in.color.a;
        out_col = vec4<f32>(in.color.rgb, a);
    } else if (kind == 4) {
        let d = sdRoundedBox(in.local_pos, in.half_size, in.radii);
        let outer_a = smoothstep(0.5, -0.5, d);
        let np = in.local_pos / max(in.half_size, vec2<f32>(1.0));
        var t: f32;
        if (in.params.z > 0.5) {
            t = clamp(length(np), 0.0, 1.0);
        } else {
            let dir = vec2<f32>(cos(in.params.y), sin(in.params.y));
            t = clamp(dot(np, dir) * 0.5 + 0.5, 0.0, 1.0);
        }
        let grad = mix(in.color, in.border_color, t);
        out_col = vec4<f32>(grad.rgb, grad.a * outer_a);
    } else {
        let d = sdRoundedBox(in.local_pos, in.half_size, in.radii);
        let outer_a = smoothstep(0.5, -0.5, d);
        let bw = in.params.y;
        if (bw > 0.0 && in.border_color.a > 0.0) {
            let inner_a = smoothstep(0.5, -0.5, d + bw);
            let fill_pre = vec4<f32>(in.color.rgb * in.color.a, in.color.a);
            let border_pre = vec4<f32>(in.border_color.rgb * in.border_color.a, in.border_color.a);
            let blended = mix(border_pre, fill_pre, inner_a);
            let final_a = blended.a * outer_a;
            let rgb = select(vec3<f32>(0.0), blended.rgb / max(blended.a, 1e-4), blended.a > 1e-4);
            out_col = vec4<f32>(rgb, final_a);
        } else {
            out_col = vec4<f32>(in.color.rgb, in.color.a * outer_a);
        }
    }

    out_col.a = out_col.a * clip_mask;
    if (out_col.a < 0.002) {
        discard;
    }
    if (ui_u.viewport.z > 0.5) {
        return vec4<f32>(out_col.rgb * out_col.a, out_col.a);
    }
    return out_col;
}
