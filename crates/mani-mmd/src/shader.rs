use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use mani_gpu::BlendMode;
use mani_shader::{Material, ShaderId, ShaderRegistry, TextureSlot};

use crate::morphs::MmdMaterialOverride;
use crate::pmx::{MmdMaterial, MmdSphereMode};

/// Registry module and shader name for MMD toon shading.
pub const SHADER_MMD_TOON: &str = "mani::mmd_toon";

/// Registry module and shader name for MMD inverted-hull outline edges.
pub const SHADER_MMD_EDGE: &str = "mani::mmd_edge";

/// Registry module and shader name for MMD GPU compute skinning (BDEF + SDEF).
pub const SHADER_MMD_SKINNING: &str = "mani::mmd_skinning";

/// WGSL shader source for MMD toon shading (diffuse/ambient, view-space sphere matcap, toon ramp, specular).
pub const WGSL_MMD_TOON: &str = r#"
struct FrameUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_params: vec4<f32>,
};

struct ModelUniforms {
    model: mat4x4<f32>,
};

struct MmdToonUniforms {
    diffuse_color: vec4<f32>,
    specular_color_power: vec4<f32>,
    ambient_color_pad: vec4<f32>,
    edge_color: vec4<f32>,
    light_dir_edge_size: vec4<f32>,
    light_color_pad: vec4<f32>,
    flags: vec4<u32>,
    tex_tint: vec4<f32>,
    tex_add_tint: vec4<f32>,
    sphere_tint: vec4<f32>,
    sphere_add_tint: vec4<f32>,
    toon_tint: vec4<f32>,
    toon_add_tint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(1) @binding(0) var<uniform> model: ModelUniforms;
@group(2) @binding(0) var<uniform> mat: MmdToonUniforms;
@group(2) @binding(1) var albedo_tex: texture_2d<f32>;
@group(2) @binding(2) var toon_tex: texture_2d<f32>;
@group(2) @binding(3) var sphere_tex: texture_2d<f32>;
@group(2) @binding(4) var mat_sampler: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) view_normal: vec3<f32>,
    @location(3) uv: vec2<f32>,
};

fn compute_tex_mul(tex_rgb: vec3<f32>, factor: vec4<f32>) -> vec3<f32> {
    let mul = tex_rgb * factor.rgb;
    return mix(vec3<f32>(1.0), mul, factor.a);
}

fn compute_tex_add(tex_rgb: vec3<f32>, factor: vec4<f32>) -> vec3<f32> {
    let ret = tex_rgb + (tex_rgb - vec3<f32>(1.0)) * factor.a;
    return clamp(ret, vec3<f32>(0.0), vec3<f32>(1.0)) + factor.rgb;
}

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    let world = model.model * vec4<f32>(v.position, 1.0);
    let normal_mat = mat3x3<f32>(
        model.model[0].xyz,
        model.model[1].xyz,
        model.model[2].xyz,
    );
    let view_mat = mat3x3<f32>(
        frame.view[0].xyz,
        frame.view[1].xyz,
        frame.view[2].xyz,
    );
    let world_n = normalize(normal_mat * v.normal);
    var out: VertexOut;
    out.clip_pos = frame.view_proj * world;
    out.world_pos = world.xyz;
    out.world_normal = world_n;
    out.view_normal = normalize(view_mat * world_n);
    out.uv = v.uv;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let vn = normalize(in.view_normal);
    let l = normalize(-mat.light_dir_edge_size.xyz);

    var color = clamp(
        mat.diffuse_color.rgb * mat.light_color_pad.rgb + mat.ambient_color_pad.rgb,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    var alpha = mat.diffuse_color.a;

    if (mat.flags.y != 0u) {
        let tex_sample = textureSample(albedo_tex, mat_sampler, in.uv);
        var tex_rgb = compute_tex_mul(tex_sample.rgb, mat.tex_tint);
        tex_rgb = compute_tex_add(tex_rgb, mat.tex_add_tint);
        color = color * tex_rgb;
        alpha = alpha * tex_sample.a;
    }
    if (alpha <= 0.0) {
        discard;
    }

    if (mat.flags.w != 0u && mat.flags.x != 0u) {
        let sphere_uv = vec2<f32>(vn.x * 0.5 + 0.5, 1.0 - (vn.y * 0.5 + 0.5));
        var sphere_rgb = textureSample(sphere_tex, mat_sampler, sphere_uv).rgb;
        sphere_rgb = compute_tex_mul(sphere_rgb, mat.sphere_tint);
        sphere_rgb = compute_tex_add(sphere_rgb, mat.sphere_add_tint);
        if (mat.flags.x == 1u) {
            color = color * sphere_rgb;
        } else if (mat.flags.x == 2u) {
            color = color + sphere_rgb;
        }
    }

    let half_lambert = clamp(dot(n, l) * 0.5 + 0.5, 0.0, 1.0);
    var toon_rgb = vec3<f32>(smoothstep(0.45, 0.55, half_lambert));
    if (mat.flags.z != 0u) {
        toon_rgb = textureSample(toon_tex, mat_sampler, vec2<f32>(0.5, 1.0 - half_lambert)).rgb;
    }
    toon_rgb = compute_tex_mul(toon_rgb, mat.toon_tint);
    toon_rgb = compute_tex_add(toon_rgb, mat.toon_add_tint);
    color = color * toon_rgb;

    if (mat.specular_color_power.w > 0.0 && any(mat.specular_color_power.rgb > vec3<f32>(0.0))) {
        let v = normalize(frame.camera_pos.xyz - in.world_pos);
        let h = normalize(l + v);
        let spec = pow(max(dot(n, h), 0.0), mat.specular_color_power.w);
        color = color + mat.specular_color_power.rgb * mat.light_color_pad.rgb * spec;
    }

    return vec4<f32>(color, alpha);
}
"#;

/// WGSL shader source for MMD screen-space inverted-hull outline edges.
pub const WGSL_MMD_EDGE: &str = r#"
struct FrameUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_params: vec4<f32>,
};

struct ModelUniforms {
    model: mat4x4<f32>,
};

struct MmdToonUniforms {
    diffuse_color: vec4<f32>,
    specular_color_power: vec4<f32>,
    ambient_color_pad: vec4<f32>,
    edge_color: vec4<f32>,
    light_dir_edge_size: vec4<f32>,
    light_color_pad: vec4<f32>,
    flags: vec4<u32>,
    tex_tint: vec4<f32>,
    tex_add_tint: vec4<f32>,
    sphere_tint: vec4<f32>,
    sphere_add_tint: vec4<f32>,
    toon_tint: vec4<f32>,
    toon_add_tint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(1) @binding(0) var<uniform> model: ModelUniforms;
@group(2) @binding(0) var<uniform> mat: MmdToonUniforms;

struct EdgeVertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) edge_scale: f32,
};

struct EdgeVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs_edge(v: EdgeVertexIn) -> EdgeVertexOut {
    let world = model.model * vec4<f32>(v.position, 1.0);
    let normal_mat = mat3x3<f32>(
        model.model[0].xyz,
        model.model[1].xyz,
        model.model[2].xyz,
    );
    let view_mat = mat3x3<f32>(
        frame.view[0].xyz,
        frame.view[1].xyz,
        frame.view[2].xyz,
    );
    let view_n = view_mat * normalize(normal_mat * v.normal);
    var clip = frame.view_proj * world;

    let screen_len = length(view_n.xy);
    let edge_width = mat.light_dir_edge_size.w * max(v.edge_scale, 0.0);
    if (screen_len > 1e-5 && edge_width > 0.0) {
        let screen_n = view_n.xy / screen_len;
        let viewport = max(frame.camera_params.zw, vec2<f32>(1.0, 1.0));
        let px = edge_width * 600.0;
        clip.x = clip.x + screen_n.x * (px / (viewport.x * 0.5)) * clip.w;
        clip.y = clip.y + screen_n.y * (px / (viewport.y * 0.5)) * clip.w;
    }

    var out: EdgeVertexOut;
    out.clip_pos = clip;
    return out;
}

@fragment
fn fs_edge() -> @location(0) vec4<f32> {
    if (mat.edge_color.a <= 0.0) {
        discard;
    }
    return mat.edge_color;
}
"#;

/// WGSL compute shader for MMD GPU skinning supporting both SDEF and 4-bone LBS.
pub const WGSL_MMD_SKINNING: &str = r#"
struct RawVertex {
    px: f32, py: f32, pz: f32,
    nx: f32, ny: f32, nz: f32,
    u: f32, v: f32,
    tx: f32, ty: f32, tz: f32, tw: f32,
};

struct RawSkinWeights {
    j01: u32,
    j23: u32,
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
};

struct RawSdefVertex {
    c_flag: vec4<f32>,
    cr0_pad: vec4<f32>,
    cr1_pad: vec4<f32>,
};

struct MmdSkinParams {
    vertex_count: u32,
    bone_count: u32,
    has_sdef: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: MmdSkinParams;
@group(0) @binding(1) var<storage, read> src_vertices: array<RawVertex>;
@group(0) @binding(2) var<storage, read> skin_weights: array<RawSkinWeights>;
@group(0) @binding(3) var<storage, read> sdef_vertices: array<RawSdefVertex>;
@group(0) @binding(4) var<storage, read> bone_matrices: array<mat4x4<f32>>;
@group(0) @binding(5) var<storage, read> bone_world_quats: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> dst_vertices: array<RawVertex>;

fn quat_slerp(q0_in: vec4<f32>, q1_in: vec4<f32>, t: f32) -> vec4<f32> {
    var q0 = normalize(q0_in);
    var q1 = normalize(q1_in);
    var cos_theta = dot(q0, q1);
    if (cos_theta < 0.0) {
        q1 = -q1;
        cos_theta = -cos_theta;
    }
    if (cos_theta > 0.9995) {
        return normalize(mix(q0, q1, t));
    }
    let theta = acos(clamp(cos_theta, -1.0, 1.0));
    let sin_theta = sin(theta);
    let w0 = sin((1.0 - t) * theta) / sin_theta;
    let w1 = sin(t * theta) / sin_theta;
    return normalize(q0 * w0 + q1 * w1);
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@compute @workgroup_size(64)
fn cs_mmd_skin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.vertex_count) {
        return;
    }

    let v = src_vertices[idx];
    let sw = skin_weights[idx];
    let max_bone = max(params.bone_count, 1u) - 1u;

    let j0 = min(sw.j01 & 0xFFFFu, max_bone);
    let j1 = min(sw.j01 >> 16u, max_bone);
    let j2 = min(sw.j23 & 0xFFFFu, max_bone);
    let j3 = min(sw.j23 >> 16u, max_bone);

    let in_pos = vec3<f32>(v.px, v.py, v.pz);
    let in_nor = vec3<f32>(v.nx, v.ny, v.nz);
    let in_tan = vec3<f32>(v.tx, v.ty, v.tz);

    var pos: vec3<f32>;
    var n: vec3<f32>;
    var t: vec3<f32>;

    if (params.has_sdef != 0u && sdef_vertices[idx].c_flag.w > 0.5) {
        let sdef = sdef_vertices[idx];
        let w0 = sw.w0;
        let w1 = 1.0 - w0;
        let q = quat_slerp(bone_world_quats[j0], bone_world_quats[j1], w1);
        let p0 = (bone_matrices[j0] * vec4<f32>(sdef.cr0_pad.xyz, 1.0)).xyz;
        let p1 = (bone_matrices[j1] * vec4<f32>(sdef.cr1_pad.xyz, 1.0)).xyz;
        pos = quat_rotate(q, in_pos - sdef.c_flag.xyz) + p0 * w0 + p1 * w1;
        n = normalize(quat_rotate(q, in_nor));
        t = normalize(quat_rotate(q, in_tan));
    } else {
        let m = bone_matrices[j0] * sw.w0
            + bone_matrices[j1] * sw.w1
            + bone_matrices[j2] * sw.w2
            + bone_matrices[j3] * sw.w3;
        pos = (m * vec4<f32>(in_pos, 1.0)).xyz;
        let rot = mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz);
        n = normalize(rot * in_nor);
        t = normalize(rot * in_tan);
    }

    dst_vertices[idx] = RawVertex(
        pos.x, pos.y, pos.z,
        n.x, n.y, n.z,
        v.u, v.v,
        t.x, t.y, t.z, v.tw,
    );
}
"#;

/// Shader IDs registered by [`register_mmd_shaders`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MmdShaders {
    pub toon: ShaderId,
    pub edge: ShaderId,
    pub skinning: ShaderId,
}

/// Registers `mani::mmd_toon`, `mani::mmd_edge`, and `mani::mmd_skinning` in `registry`.
pub fn register_mmd_shaders(registry: &mut ShaderRegistry) -> MmdShaders {
    registry.register_module(SHADER_MMD_TOON, WGSL_MMD_TOON);
    registry.register_module(SHADER_MMD_EDGE, WGSL_MMD_EDGE);
    registry.register_module(SHADER_MMD_SKINNING, WGSL_MMD_SKINNING);
    let toon = registry.register_source(SHADER_MMD_TOON, WGSL_MMD_TOON);
    let edge = registry.register_source(SHADER_MMD_EDGE, WGSL_MMD_EDGE);
    let skinning = registry.register_source(SHADER_MMD_SKINNING, WGSL_MMD_SKINNING);
    MmdShaders {
        toon,
        edge,
        skinning,
    }
}

/// Generates a 1x256 RGBA8 fallback ramp matching MMD shared `toon01.bmp`..`toon10.bmp` (`index` in `0..10`).
#[must_use]
pub fn generate_shared_toon_rgba(index: u8) -> ([u8; 256 * 4], u32, u32) {
    // Shadow tint RGB and ramp transition center matching standard MMD shared toon ramps.
    const RAMPS: [([f32; 3], f32, f32); 10] = [
        ([0.75, 0.75, 0.75], 0.45, 0.55), // toon01: soft gray
        ([0.82, 0.72, 0.70], 0.45, 0.55), // toon02: warm skin shadow
        ([0.78, 0.72, 0.80], 0.45, 0.55), // toon03: soft lavender
        ([0.70, 0.70, 0.78], 0.45, 0.55), // toon04: cool slate
        ([0.65, 0.65, 0.65], 0.48, 0.52), // toon05: sharper gray
        ([0.85, 0.75, 0.68], 0.48, 0.52), // toon06: peach skin
        ([0.60, 0.60, 0.60], 0.49, 0.51), // toon07: hard cel shadow
        ([0.50, 0.50, 0.55], 0.45, 0.55), // toon08: deep cool shadow
        ([0.72, 0.62, 0.58], 0.40, 0.60), // toon09: broad warm shadow
        ([0.55, 0.55, 0.55], 0.35, 0.65), // toon10: smooth dark gradient
    ];

    let (shadow_rgb, lo, hi) = RAMPS[usize::from(index.min(9))];
    let mut pixels = [255u8; 256 * 4];
    for row in 0..256usize {
        // Row 0 is lit (v=0), row 255 is shadow (v=1).
        let lit = 1.0 - (row as f32) / 255.0;
        let t = ((lit - lo) / (hi - lo)).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        let base = row * 4;
        for c in 0..3 {
            let v = shadow_rgb[c] + (1.0 - shadow_rgb[c]) * smooth;
            pixels[base + c] = unit_f32_to_u8(v);
        }
        pixels[base + 3] = 255;
    }
    (pixels, 1, 256)
}

#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is clamped to [0.0, 255.0] before casting to u8"
)]
fn unit_f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// GPU uniform block for `mani::mmd_toon` and `mani::mmd_edge`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MmdToonUniforms {
    pub diffuse_color: [f32; 4],
    pub specular_color_power: [f32; 4],
    pub ambient_color_pad: [f32; 4],
    pub edge_color: [f32; 4],
    /// XYZ: directional light direction (toward surface), W: edge extrusion width in meters.
    pub light_dir_edge_size: [f32; 4],
    /// RGB: directional light color (default MMD light `[0.6, 0.6, 0.6]`), W: unused.
    pub light_color_pad: [f32; 4],
    /// `[sphere_mode, has_albedo_tex, has_toon_tex, has_sphere_tex]`.
    pub flags: [u32; 4],
    pub tex_tint: [f32; 4],
    pub tex_add_tint: [f32; 4],
    pub sphere_tint: [f32; 4],
    pub sphere_add_tint: [f32; 4],
    pub toon_tint: [f32; 4],
    pub toon_add_tint: [f32; 4],
}

const _: () = assert!(size_of::<MmdToonUniforms>() == 208);

const DEFAULT_LIGHT_DIR: [f32; 3] = [-0.408_248_3, -0.816_496_6, -0.408_248_3];
// Default MMD directional light color (154/255 ~= 0.604) balances diffuse + ambient.
const DEFAULT_LIGHT_COLOR: [f32; 3] = [0.604, 0.604, 0.604];
const MAX_TEXTURE_SLOTS: usize = 3;

impl Default for MmdToonUniforms {
    fn default() -> Self {
        Self {
            diffuse_color: [1.0, 1.0, 1.0, 1.0],
            specular_color_power: [0.0, 0.0, 0.0, 5.0],
            ambient_color_pad: [0.25, 0.25, 0.25, 0.0],
            edge_color: [0.0, 0.0, 0.0, 1.0],
            light_dir_edge_size: [
                DEFAULT_LIGHT_DIR[0],
                DEFAULT_LIGHT_DIR[1],
                DEFAULT_LIGHT_DIR[2],
                0.0,
            ],
            light_color_pad: [
                DEFAULT_LIGHT_COLOR[0],
                DEFAULT_LIGHT_COLOR[1],
                DEFAULT_LIGHT_COLOR[2],
                0.0,
            ],
            flags: [0, 0, 0, 0],
            tex_tint: [1.0, 1.0, 1.0, 1.0],
            tex_add_tint: [0.0, 0.0, 0.0, 0.0],
            sphere_tint: [1.0, 1.0, 1.0, 1.0],
            sphere_add_tint: [0.0, 0.0, 0.0, 0.0],
            toon_tint: [1.0, 1.0, 1.0, 1.0],
            toon_add_tint: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

#[derive(Debug, Clone)]
struct InlineTextureSlots {
    slots: Option<[TextureSlot; MAX_TEXTURE_SLOTS]>,
    len: usize,
}

impl InlineTextureSlots {
    const fn new() -> Self {
        Self {
            slots: None,
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[TextureSlot] {
        match &self.slots {
            Some(arr) => &arr[..self.len],
            None => &[],
        }
    }

    fn insert_or_replace(&mut self, slot: TextureSlot) {
        match &mut self.slots {
            None => {
                self.slots = Some([slot; MAX_TEXTURE_SLOTS]);
                self.len = 1;
            }
            Some(arr) => {
                if let Some(existing) = arr[..self.len]
                    .iter_mut()
                    .find(|t| t.binding == slot.binding)
                {
                    *existing = slot;
                    return;
                }
                if self.len < MAX_TEXTURE_SLOTS {
                    arr[self.len] = slot;
                    self.len += 1;
                    arr[..self.len].sort_by_key(|t| t.binding);
                }
            }
        }
    }
}

impl PartialEq for InlineTextureSlots {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

/// MMD toon material implementing [`mani_shader::Material`] without modifying `PbrMaterial`.
#[derive(Debug, Clone, PartialEq)]
pub struct MmdToonMaterial {
    shader_id: ShaderId,
    uniforms: MmdToonUniforms,
    textures: InlineTextureSlots,
    blend_mode: BlendMode,
    cull_mode: Option<wgpu::Face>,
}

impl MmdToonMaterial {
    /// Creates a toon material from PMX sidecar data and a registered `mani::mmd_toon` shader ID.
    #[must_use]
    pub fn from_pmx_material(shader_id: ShaderId, mat: &MmdMaterial) -> Self {
        let sphere_mode_flag = match mat.sphere_mode {
            MmdSphereMode::None | MmdSphereMode::SubTexture => 0u32,
            MmdSphereMode::Multiply => 1u32,
            MmdSphereMode::Add => 2u32,
        };
        let blend_mode = if mat.diffuse[3] < 0.999 {
            BlendMode::AlphaStraight
        } else {
            BlendMode::Opaque
        };
        let cull_mode = if mat.double_sided {
            None
        } else {
            Some(wgpu::Face::Back)
        };

        let edge_size = if mat.draw_edge && mat.edge_size_meters > 0.0 && mat.edge_color[3] > 0.0 {
            mat.edge_size_meters
        } else {
            0.0
        };
        let uniforms = MmdToonUniforms {
            diffuse_color: mat.diffuse,
            specular_color_power: [
                mat.specular[0],
                mat.specular[1],
                mat.specular[2],
                mat.specular_power.max(1.0),
            ],
            ambient_color_pad: [mat.ambient[0], mat.ambient[1], mat.ambient[2], 0.0],
            edge_color: mat.edge_color,
            light_dir_edge_size: [
                DEFAULT_LIGHT_DIR[0],
                DEFAULT_LIGHT_DIR[1],
                DEFAULT_LIGHT_DIR[2],
                edge_size,
            ],
            light_color_pad: [
                DEFAULT_LIGHT_COLOR[0],
                DEFAULT_LIGHT_COLOR[1],
                DEFAULT_LIGHT_COLOR[2],
                0.0,
            ],
            flags: [sphere_mode_flag, 0, 0, 0],
            tex_tint: [1.0, 1.0, 1.0, 1.0],
            tex_add_tint: [0.0, 0.0, 0.0, 0.0],
            sphere_tint: [1.0, 1.0, 1.0, 1.0],
            sphere_add_tint: [0.0, 0.0, 0.0, 0.0],
            toon_tint: [1.0, 1.0, 1.0, 1.0],
            toon_add_tint: [0.0, 0.0, 0.0, 0.0],
        };

        Self {
            shader_id,
            uniforms,
            textures: InlineTextureSlots::new(),
            blend_mode,
            cull_mode,
        }
    }

    /// Updates GPU uniforms and blend mode from an evaluated [`MmdMaterialOverride`].
    pub fn apply_override(&mut self, base: &MmdMaterial, ov: &MmdMaterialOverride) {
        self.uniforms.diffuse_color = ov.diffuse;
        self.uniforms.specular_color_power = [
            ov.specular[0],
            ov.specular[1],
            ov.specular[2],
            ov.specular_power.max(1.0),
        ];
        self.uniforms.ambient_color_pad = [ov.ambient[0], ov.ambient[1], ov.ambient[2], 0.0];
        self.uniforms.edge_color = ov.edge_color;
        self.uniforms.light_dir_edge_size[3] =
            if base.draw_edge && ov.edge_size_meters > 0.0 && ov.edge_color[3] > 0.0 {
                ov.edge_size_meters
            } else {
                0.0
            };
        self.uniforms.tex_tint = ov.tex_tint;
        self.uniforms.tex_add_tint = ov.tex_add_tint;
        self.uniforms.sphere_tint = ov.sphere_tint;
        self.uniforms.sphere_add_tint = ov.sphere_add_tint;
        self.uniforms.toon_tint = ov.toon_tint;
        self.uniforms.toon_add_tint = ov.toon_add_tint;
        self.blend_mode = if ov.diffuse[3] < 0.999 {
            BlendMode::AlphaStraight
        } else {
            BlendMode::Opaque
        };
    }

    /// Sets the directional light color (non-negative finite RGB).
    pub fn set_light_color(&mut self, color: Vec3) {
        if color.is_finite() {
            self.uniforms.light_color_pad[0] = color.x.max(0.0);
            self.uniforms.light_color_pad[1] = color.y.max(0.0);
            self.uniforms.light_color_pad[2] = color.z.max(0.0);
        }
    }

    /// Sets the directional light direction (normalized; falls back to downward if zero).
    pub fn set_light_direction(&mut self, dir: Vec3) {
        let n = dir.try_normalize().unwrap_or(Vec3::NEG_Y);
        self.uniforms.light_dir_edge_size[0] = n.x;
        self.uniforms.light_dir_edge_size[1] = n.y;
        self.uniforms.light_dir_edge_size[2] = n.z;
    }

    /// Attaches or replaces a texture slot (`1`: albedo, `2`: toon, `3`: sphere).
    pub fn set_texture_slot(&mut self, slot: TextureSlot) {
        self.textures.insert_or_replace(slot);
        match slot.binding {
            1 => self.uniforms.flags[1] = 1,
            2 => self.uniforms.flags[2] = 1,
            3 => self.uniforms.flags[3] = 1,
            _ => {}
        }
    }

    pub fn set_blend_mode(&mut self, blend_mode: BlendMode) {
        self.blend_mode = blend_mode;
    }

    pub fn set_cull_mode(&mut self, cull_mode: Option<wgpu::Face>) {
        self.cull_mode = cull_mode;
    }
}

impl Material for MmdToonMaterial {
    type Uniforms = MmdToonUniforms;

    #[inline]
    fn shader_id(&self) -> ShaderId {
        self.shader_id
    }

    #[inline]
    fn uniforms(&self) -> Self::Uniforms {
        self.uniforms
    }

    #[inline]
    fn textures(&self) -> &[TextureSlot] {
        self.textures.as_slice()
    }

    #[inline]
    fn blend_mode(&self) -> BlendMode {
        self.blend_mode
    }

    #[inline]
    fn cull_mode(&self) -> Option<wgpu::Face> {
        self.cull_mode
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmd_toon_edge_and_skinning_wgsl_validate_with_naga() {
        let mut registry = ShaderRegistry::new();
        let shaders = register_mmd_shaders(&mut registry);

        let toon = registry.compile(shaders.toon, &[]).unwrap();
        assert_eq!(toon.reflection.entry_points.len(), 2);

        let edge = registry.compile(shaders.edge, &[]).unwrap();
        assert_eq!(edge.reflection.entry_points.len(), 2);

        let skinning = registry.compile(shaders.skinning, &[]).unwrap();
        assert_eq!(skinning.reflection.entry_points.len(), 1);
    }

    #[test]
    fn shared_toon_ramps_transition_from_lit_top_to_shadow_bottom() {
        let (pixels, w, h) = generate_shared_toon_rgba(0);
        assert_eq!((w, h), (1, 256));
        // Top texel (v=0, lit) is white; bottom texel (v=1, shadow) is darker.
        assert_eq!(&pixels[0..4], &[255, 255, 255, 255]);
        assert!(pixels[255 * 4] < 210);
        assert_eq!(pixels[255 * 4 + 3], 255);
    }

    #[test]
    fn toon_material_apply_override_updates_tints_blend_and_edge() {
        let mut registry = ShaderRegistry::new();
        let shaders = register_mmd_shaders(&mut registry);
        let base = MmdMaterial {
            name: "mat".to_owned(),
            diffuse: [1.0, 1.0, 1.0, 1.0],
            specular: [0.5, 0.5, 0.5],
            specular_power: 10.0,
            ambient: [0.2, 0.2, 0.2],
            double_sided: false,
            cast_shadow: true,
            receive_shadow: true,
            draw_edge: true,
            edge_color: [0.0, 0.0, 0.0, 0.0],
            edge_size_meters: 0.0,
            albedo_texture: None,
            sphere_texture: None,
            sphere_mode: MmdSphereMode::None,
            toon_texture: None,
            shared_toon_index: None,
        };

        let mut mat = MmdToonMaterial::from_pmx_material(shaders.toon, &base);
        assert_eq!(mat.blend_mode(), BlendMode::Opaque);
        assert_eq!(mat.uniforms().light_dir_edge_size[3], 0.0);

        let ov = MmdMaterialOverride {
            diffuse: [0.8, 0.7, 0.6, 0.5],
            specular: [0.1, 0.2, 0.3],
            specular_power: 20.0,
            ambient: [0.1, 0.1, 0.1],
            edge_color: [0.2, 0.3, 0.4, 1.0],
            edge_size_meters: 0.005,
            tex_tint: [0.5, 0.6, 0.7, 0.8],
            tex_add_tint: [0.1, 0.0, 0.0, 0.5],
            sphere_tint: [0.9, 0.8, 0.7, 1.0],
            sphere_add_tint: [0.0, 0.1, 0.0, 0.25],
            toon_tint: [0.4, 0.5, 0.6, 1.0],
            toon_add_tint: [0.0, 0.0, 0.1, 0.0],
        };
        mat.apply_override(&base, &ov);

        assert_eq!(mat.blend_mode(), BlendMode::AlphaStraight);
        assert_eq!(mat.uniforms().tex_tint, ov.tex_tint);
        assert_eq!(mat.uniforms().tex_add_tint, ov.tex_add_tint);
        assert_eq!(mat.uniforms().sphere_tint, ov.sphere_tint);
        assert_eq!(mat.uniforms().sphere_add_tint, ov.sphere_add_tint);
        assert_eq!(mat.uniforms().toon_tint, ov.toon_tint);
        assert_eq!(mat.uniforms().toon_add_tint, ov.toon_add_tint);
        assert!((mat.uniforms().light_dir_edge_size[3] - 0.005).abs() < 1e-6);
    }
}
