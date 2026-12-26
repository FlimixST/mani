use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use mani_gpu::BlendMode;
use mani_shader::{Material, ShaderId, ShaderRegistry, TextureSlot};

use crate::pmx::{MmdMaterial, MmdSphereMode};

/// Registry module and shader name for MMD toon shading.
pub const SHADER_MMD_TOON: &str = "mani::mmd_toon";

/// Registry module and shader name for MMD inverted-hull outline edges.
pub const SHADER_MMD_EDGE: &str = "mani::mmd_edge";

/// WGSL shader source for MMD toon shading (diffuse ramp, specular, and sphere matcap).
pub const WGSL_MMD_TOON: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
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
    flags: vec4<u32>,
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
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    let world = model.model * vec4<f32>(v.position, 1.0);
    let normal_mat = mat3x3<f32>(
        model.model[0].xyz,
        model.model[1].xyz,
        model.model[2].xyz,
    );
    var out: VertexOut;
    out.clip_pos = frame.view_proj * world;
    out.world_pos = world.xyz;
    out.world_normal = normalize(normal_mat * v.normal);
    out.uv = v.uv;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let l = normalize(-mat.light_dir_edge_size.xyz);
    let v = normalize(frame.camera_pos.xyz - in.world_pos);

    var albedo = mat.diffuse_color;
    if (mat.flags.y != 0u) {
        albedo = albedo * textureSample(albedo_tex, mat_sampler, in.uv);
    }

    let half_lambert = clamp(dot(n, l) * 0.5 + 0.5, 0.0, 1.0);
    var toon_factor = vec3<f32>(smoothstep(0.45, 0.55, half_lambert));
    if (mat.flags.z != 0u) {
        toon_factor = textureSample(toon_tex, mat_sampler, vec2<f32>(0.5, 1.0 - half_lambert)).rgb;
    }

    var color = albedo.rgb * (mat.ambient_color_pad.rgb + toon_factor);

    let h = normalize(l + v);
    let spec_pow = max(mat.specular_color_power.w, 1.0);
    let spec = pow(max(dot(n, h), 0.0), spec_pow);
    color = color + mat.specular_color_power.rgb * spec;

    if (mat.flags.w != 0u && mat.flags.x != 0u) {
        let sphere_uv = n.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);
        let sphere_sample = textureSample(sphere_tex, mat_sampler, sphere_uv).rgb;
        if (mat.flags.x == 1u) {
            color = color * sphere_sample;
        } else if (mat.flags.x == 2u) {
            color = color + sphere_sample;
        }
    }

    return vec4<f32>(color, albedo.a);
}
"#;

/// WGSL shader source for MMD inverted-hull outline edges.
pub const WGSL_MMD_EDGE: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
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
    flags: vec4<u32>,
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
    let extrude = mat.light_dir_edge_size.w * max(v.edge_scale, 0.0);
    let displaced = v.position + normalize(v.normal) * extrude;
    let world = model.model * vec4<f32>(displaced, 1.0);
    var out: EdgeVertexOut;
    out.clip_pos = frame.view_proj * world;
    return out;
}

@fragment
fn fs_edge() -> @location(0) vec4<f32> {
    return mat.edge_color;
}
"#;

/// Shader IDs registered by [`register_mmd_shaders`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MmdShaders {
    pub toon: ShaderId,
    pub edge: ShaderId,
}

/// Registers `mani::mmd_toon` and `mani::mmd_edge` in `registry` as both modules and shaders.
pub fn register_mmd_shaders(registry: &mut ShaderRegistry) -> MmdShaders {
    registry.register_module(SHADER_MMD_TOON, WGSL_MMD_TOON);
    registry.register_module(SHADER_MMD_EDGE, WGSL_MMD_EDGE);
    let toon = registry.register_source(SHADER_MMD_TOON, WGSL_MMD_TOON);
    let edge = registry.register_source(SHADER_MMD_EDGE, WGSL_MMD_EDGE);
    MmdShaders { toon, edge }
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
    /// `[sphere_mode, has_albedo_tex, has_toon_tex, has_sphere_tex]`.
    pub flags: [u32; 4],
}

const _: () = assert!(size_of::<MmdToonUniforms>() == 96);

impl Default for MmdToonUniforms {
    fn default() -> Self {
        Self {
            diffuse_color: [1.0, 1.0, 1.0, 1.0],
            specular_color_power: [0.0, 0.0, 0.0, 5.0],
            ambient_color_pad: [0.25, 0.25, 0.25, 0.0],
            edge_color: [0.0, 0.0, 0.0, 1.0],
            light_dir_edge_size: [-0.5, -1.0, -0.5, 0.0],
            flags: [0, 0, 0, 0],
        }
    }
}

/// MMD toon material implementing [`mani_shader::Material`] without modifying `PbrMaterial`.
#[derive(Debug, Clone, PartialEq)]
pub struct MmdToonMaterial {
    shader_id: ShaderId,
    uniforms: MmdToonUniforms,
    textures: Vec<TextureSlot>,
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
            light_dir_edge_size: [-0.5, -1.0, -0.5, mat.edge_size_meters],
            flags: [sphere_mode_flag, 0, 0, 0],
        };

        Self {
            shader_id,
            uniforms,
            textures: Vec::new(),
            blend_mode,
            cull_mode,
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
        if let Some(existing) = self.textures.iter_mut().find(|t| t.binding == slot.binding) {
            *existing = slot;
        } else {
            self.textures.push(slot);
            self.textures.sort_by_key(|t| t.binding);
        }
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
        &self.textures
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
    fn mmd_toon_and_edge_wgsl_validate_with_naga() {
        let mut registry = ShaderRegistry::new();
        let shaders = register_mmd_shaders(&mut registry);

        let toon = registry.compile(shaders.toon, &[]).unwrap();
        assert_eq!(toon.reflection.entry_points.len(), 2);

        let edge = registry.compile(shaders.edge, &[]).unwrap();
        assert_eq!(edge.reflection.entry_points.len(), 2);
    }
}
