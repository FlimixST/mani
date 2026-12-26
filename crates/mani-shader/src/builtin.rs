use crate::registry::ShaderRegistry;

pub const WGSL_FULLSCREEN: &str = r#"
struct FullscreenOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: FullscreenOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}
"#;

pub const WGSL_COLOR: &str = r#"
fn srgb_to_linear_channel(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    let clamped = max(c, 0.0);
    if (clamped <= 0.0031308) {
        return clamped * 12.92;
    }
    return 1.055 * pow(clamped, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_channel(rgb.x),
        linear_to_srgb_channel(rgb.y),
        linear_to_srgb_channel(rgb.z),
    );
}
"#;

pub const WGSL_TONEMAP: &str = r#"
fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn tonemap_agx(color: vec3<f32>) -> vec3<f32> {
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var v = agx_mat * max(color, vec3<f32>(0.0));
    v = clamp(log2(max(v, vec3<f32>(1e-10))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    v = (v - min_ev) / (max_ev - min_ev);
    v = agx_default_contrast_approx(v);
    return clamp(agx_mat_inv * v, vec3<f32>(0.0), vec3<f32>(1.0));
}
"#;

pub fn register_builtins(registry: &mut ShaderRegistry) {
    registry.register_module("mani::fullscreen", WGSL_FULLSCREEN);
    registry.register_module("mani::color", WGSL_COLOR);
    registry.register_module("mani::tonemap", WGSL_TONEMAP);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_wgsl_modules_compile_and_validate() {
        let mut reg = ShaderRegistry::new();
        let id = reg.register_source(
            "builtin_smoke",
            r#"
// #import "mani::fullscreen"
// #import "mani::color"
// #import "mani::tonemap"

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let mapped = tonemap_agx(vec3<f32>(in.uv, 0.5));
    return vec4<f32>(linear_to_srgb(mapped), 1.0);
}
"#,
        );
        let compiled = reg.compile(id, &[]).unwrap();
        assert_eq!(compiled.reflection.entry_points.len(), 2);
    }
}
