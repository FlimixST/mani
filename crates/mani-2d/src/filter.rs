use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use mani_core::{LinearColor, Version};
use mani_gpu::{
    BlendMode, FrameUniformRing, GpuContext, GpuTexture, PipelineCache, SamplerKey, TextureId,
};
use mani_shader::{ShaderId, ShaderRegistry};
use rustc_hash::FxHashMap;

use crate::error::Error2D;

const INITIAL_UNIFORM_RING_BYTES: u64 = 16 * 1024;
const FULLSCREEN_BG_CACHE_MAX: usize = 256;

/// WGSL color grading fragment shader importing `mani::fullscreen`.
pub const WGSL_COLOR_GRADE: &str = r#"
// #import "mani::fullscreen"

struct ColorGradeUniform {
    brightness: f32,
    contrast: f32,
    saturation: f32,
    exposure_scale: f32,
    inv_gamma: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    tint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: ColorGradeUniform;
@group(1) @binding(0) var src_tex: texture_2d<f32>;
@group(1) @binding(1) var src_sampler: sampler;

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let sampled = textureSample(src_tex, src_sampler, in.uv);
    var rgb = sampled.rgb * params.exposure_scale;
    rgb = (rgb - vec3<f32>(0.5)) * params.contrast + vec3<f32>(0.5) + vec3<f32>(params.brightness);
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    rgb = mix(vec3<f32>(luma), rgb, params.saturation);
    rgb = rgb * params.tint.rgb;
    if (params.inv_gamma != 1.0) {
        rgb = pow(max(rgb, vec3<f32>(0.0)), vec3<f32>(params.inv_gamma));
    }
    return vec4<f32>(rgb, sampled.a * params.tint.a);
}
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct FullscreenPipelineKey {
    shader_id: ShaderId,
    shader_version: Version,
    target_format: wgpu::TextureFormat,
    blend: BlendMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct FullscreenTexKey {
    texture_id: TextureId,
    sampler_key: SamplerKey,
}

#[derive(Debug)]
struct CachedFullscreenBg {
    bind_group: Arc<wgpu::BindGroup>,
    last_used_frame: u64,
}

/// Shared fullscreen triangle pass built on `mani::fullscreen`, [`PipelineCache`], and [`FrameUniformRing`].
#[derive(Debug)]
pub struct FullscreenPass {
    uniform_layout: wgpu::BindGroupLayout,
    texture_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipelines: PipelineCache<FullscreenPipelineKey>,
    uniform_ring: FrameUniformRing,
    uniform_bind_group: wgpu::BindGroup,
    texture_bind_groups: FxHashMap<FullscreenTexKey, CachedFullscreenBg>,
    frame_index: u64,
}

impl FullscreenPass {
    pub fn new(ctx: &GpuContext) -> Self {
        let device = ctx.device();
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_2d_fullscreen_uniform_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_2d_fullscreen_texture_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mani_2d_fullscreen_pipeline_layout"),
            bind_group_layouts: &[&uniform_layout, &texture_layout],
            push_constant_ranges: &[],
        });

        let uniform_ring = FrameUniformRing::new(ctx, INITIAL_UNIFORM_RING_BYTES);
        let uniform_bind_group = create_uniform_bind_group(device, &uniform_layout, &uniform_ring);

        Self {
            uniform_layout,
            texture_layout,
            pipeline_layout,
            pipelines: PipelineCache::new(),
            uniform_ring,
            uniform_bind_group,
            texture_bind_groups: FxHashMap::default(),
            frame_index: 0,
        }
    }

    /// Resets the dynamic uniform ring for a new frame.
    pub fn begin_frame(&mut self) {
        self.frame_index = self.frame_index.wrapping_add(1);
        self.uniform_ring.reset();
    }

    /// Appends a typed uniform payload and returns its dynamic byte offset.
    pub fn push_uniform<T: Pod>(&mut self, value: &T) -> Result<u32, Error2D> {
        Ok(self.uniform_ring.push(value)?)
    }

    /// Appends raw uniform bytes and returns the dynamic byte offset.
    pub fn push_uniform_bytes(&mut self, bytes: &[u8]) -> Result<u32, Error2D> {
        Ok(self.uniform_ring.push_bytes(bytes)?)
    }

    /// Uploads staged uniform bytes to the GPU and refreshes the bind group if the buffer grew.
    pub fn flush_uniforms(&mut self, ctx: &GpuContext) {
        if self.uniform_ring.flush(ctx) {
            self.uniform_bind_group =
                create_uniform_bind_group(ctx.device(), &self.uniform_layout, &self.uniform_ring);
        }
    }

    /// Returns a cached render pipeline for `shader_id`, `target_format`, and `blend`.
    pub fn prepare_pipeline(
        &mut self,
        ctx: &GpuContext,
        shaders: &ShaderRegistry,
        shader_id: ShaderId,
        target_format: wgpu::TextureFormat,
        blend: BlendMode,
    ) -> Result<Arc<wgpu::RenderPipeline>, Error2D> {
        let shader_version = shaders.version(shader_id).ok_or(Error2D::MissingShader {
            shader_id: shader_id.raw(),
        })?;
        let key = FullscreenPipelineKey {
            shader_id,
            shader_version,
            target_format,
            blend,
        };

        let pipeline_layout = &self.pipeline_layout;
        self.pipelines.get_or_create_render(key, || {
            let module = shaders.get_or_create_wgpu_module(ctx.device(), shader_id, &[])?;
            let pipeline = ctx
                .device()
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("mani_2d_fullscreen_pipeline"),
                    layout: Some(pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_fullscreen"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_format,
                            blend: blend.to_wgpu(),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                });
            Ok(pipeline)
        })
    }

    /// Creates an uncached texture-and-sampler bind group for group 1.
    pub fn create_texture_bind_group(
        &self,
        ctx: &GpuContext,
        view: &wgpu::TextureView,
        sampler_key: SamplerKey,
    ) -> wgpu::BindGroup {
        let sampler = ctx.sampler(sampler_key);
        ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani_2d_fullscreen_tex_bg"),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        })
    }

    /// Returns a cached texture-and-sampler bind group keyed by `(texture_id, sampler_key)`.
    pub fn get_or_create_texture_bind_group(
        &mut self,
        ctx: &GpuContext,
        texture_id: TextureId,
        view: &wgpu::TextureView,
        sampler_key: SamplerKey,
    ) -> Arc<wgpu::BindGroup> {
        let key = FullscreenTexKey {
            texture_id,
            sampler_key,
        };
        if let Some(entry) = self.texture_bind_groups.get_mut(&key) {
            entry.last_used_frame = self.frame_index;
            return Arc::clone(&entry.bind_group);
        }
        if self.texture_bind_groups.len() >= FULLSCREEN_BG_CACHE_MAX
            && let Some((&oldest_key, _)) = self
                .texture_bind_groups
                .iter()
                .min_by_key(|(_, entry)| entry.last_used_frame)
        {
            self.texture_bind_groups.remove(&oldest_key);
        }
        let bind_group = Arc::new(self.create_texture_bind_group(ctx, view, sampler_key));
        self.texture_bind_groups.insert(
            key,
            CachedFullscreenBg {
                bind_group: Arc::clone(&bind_group),
                last_used_frame: self.frame_index,
            },
        );
        bind_group
    }

    /// Removes all cached bind groups referencing `texture_id`.
    pub fn evict_texture(&mut self, texture_id: TextureId) {
        self.texture_bind_groups
            .retain(|key, _| key.texture_id != texture_id);
    }

    /// Encodes a single fullscreen triangle draw inside an active render pass.
    pub fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        pipeline: &'a wgpu::RenderPipeline,
        texture_bind_group: &'a wgpu::BindGroup,
        uniform_offset: u32,
    ) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.uniform_bind_group, &[uniform_offset]);
        pass.set_bind_group(1, texture_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Clears all cached fullscreen pipelines.
    pub fn invalidate_pipelines(&mut self) {
        self.pipelines.invalidate_all();
    }
}

fn create_uniform_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    ring: &FrameUniformRing,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_2d_fullscreen_uniform_bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ring.dynamic_binding(ring.alignment()),
        }],
    })
}

/// Parameters for [`ColorGradePass`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ColorGradeParams {
    pub brightness: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub exposure: f32,
    pub gamma: f32,
    pub _pad: [f32; 3],
    pub tint: LinearColor,
}

const _: () = assert!(size_of::<ColorGradeParams>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ColorGradeUniform {
    brightness: f32,
    contrast: f32,
    saturation: f32,
    exposure_scale: f32,
    inv_gamma: f32,
    _pad: [f32; 3],
    tint: LinearColor,
}

const _: () = assert!(size_of::<ColorGradeUniform>() == 48);

impl ColorGradeUniform {
    #[inline]
    fn from_params(params: &ColorGradeParams) -> Self {
        Self {
            brightness: params.brightness,
            contrast: params.contrast,
            saturation: params.saturation,
            exposure_scale: params.exposure.exp2(),
            inv_gamma: 1.0 / params.gamma.max(0.001),
            _pad: [0.0; 3],
            tint: params.tint,
        }
    }
}

impl Default for ColorGradeParams {
    fn default() -> Self {
        Self {
            brightness: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            exposure: 0.0,
            gamma: 1.0,
            _pad: [0.0; 3],
            tint: LinearColor::WHITE,
        }
    }
}

/// Built-in color grading pass running on top of [`FullscreenPass`].
#[derive(Debug, Clone, Copy)]
pub struct ColorGradePass {
    shader_id: ShaderId,
}

impl ColorGradePass {
    /// Registers and CPU-validates the color grade WGSL shader in `shaders`.
    pub fn new(shaders: &mut ShaderRegistry) -> Result<Self, Error2D> {
        let shader_id = shaders.register_source("mani_2d_color_grade", WGSL_COLOR_GRADE);
        let _ = shaders.compile(shader_id, &[])?;
        Ok(Self { shader_id })
    }

    #[inline]
    pub const fn shader_id(&self) -> ShaderId {
        self.shader_id
    }

    /// Encodes a color grading pass from `source_view` into `target_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        shaders: &ShaderRegistry,
        fullscreen: &mut FullscreenPass,
        source_view: &wgpu::TextureView,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        blend: BlendMode,
        params: &ColorGradeParams,
    ) -> Result<(), Error2D> {
        let uniform = ColorGradeUniform::from_params(params);
        let uniform_offset = fullscreen.push_uniform(&uniform)?;
        fullscreen.flush_uniforms(ctx);
        let pipeline =
            fullscreen.prepare_pipeline(ctx, shaders, self.shader_id, target_format, blend)?;
        let tex_bg =
            fullscreen.create_texture_bind_group(ctx, source_view, SamplerKey::LINEAR_CLAMP);
        encode_fullscreen_pass(
            encoder,
            "mani_2d_color_grade_pass",
            target_view,
            fullscreen,
            &pipeline,
            &tex_bg,
            uniform_offset,
        );
        Ok(())
    }

    /// Encodes a color grading pass from a [`GpuTexture`], reusing its cached bind group.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_texture(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        shaders: &ShaderRegistry,
        fullscreen: &mut FullscreenPass,
        source: &GpuTexture,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        blend: BlendMode,
        params: &ColorGradeParams,
    ) -> Result<(), Error2D> {
        let uniform = ColorGradeUniform::from_params(params);
        let uniform_offset = fullscreen.push_uniform(&uniform)?;
        fullscreen.flush_uniforms(ctx);
        let pipeline =
            fullscreen.prepare_pipeline(ctx, shaders, self.shader_id, target_format, blend)?;
        let tex_bg = fullscreen.get_or_create_texture_bind_group(
            ctx,
            source.id(),
            source.view(),
            SamplerKey::LINEAR_CLAMP,
        );
        encode_fullscreen_pass(
            encoder,
            "mani_2d_color_grade_pass",
            target_view,
            fullscreen,
            &pipeline,
            &tex_bg,
            uniform_offset,
        );
        Ok(())
    }
}

/// Custom WGSL texture filter pass validated on CPU via `naga` through [`ShaderRegistry`].
#[derive(Debug, Clone, Copy)]
pub struct TextureFilterPass {
    shader_id: ShaderId,
}

impl TextureFilterPass {
    /// Registers and validates `wgsl_source` on CPU without stalling the GPU queue.
    pub fn new(
        shaders: &mut ShaderRegistry,
        name: impl Into<String>,
        wgsl_source: impl Into<String>,
    ) -> Result<Self, Error2D> {
        let shader_id = shaders.register_source(name, wgsl_source);
        let _ = shaders.compile(shader_id, &[])?;
        Ok(Self { shader_id })
    }

    #[inline]
    pub const fn shader_id(&self) -> ShaderId {
        self.shader_id
    }

    /// Replaces the filter WGSL source and validates it on CPU via `naga`.
    pub fn update_source(
        &self,
        shaders: &mut ShaderRegistry,
        wgsl_source: impl Into<String>,
    ) -> Result<Version, Error2D> {
        let version = shaders.update_source(self.shader_id, wgsl_source)?;
        let _ = shaders.compile(self.shader_id, &[])?;
        Ok(version)
    }

    /// Encodes the custom filter from `source_view` into `target_view` with `uniform_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        shaders: &ShaderRegistry,
        fullscreen: &mut FullscreenPass,
        source_view: &wgpu::TextureView,
        sampler_key: SamplerKey,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        blend: BlendMode,
        uniform_bytes: &[u8],
    ) -> Result<(), Error2D> {
        let payload = if uniform_bytes.is_empty() {
            &[0u8; 16][..]
        } else {
            uniform_bytes
        };
        let uniform_offset = fullscreen.push_uniform_bytes(payload)?;
        fullscreen.flush_uniforms(ctx);
        let pipeline =
            fullscreen.prepare_pipeline(ctx, shaders, self.shader_id, target_format, blend)?;
        let tex_bg = fullscreen.create_texture_bind_group(ctx, source_view, sampler_key);
        encode_fullscreen_pass(
            encoder,
            "mani_2d_texture_filter_pass",
            target_view,
            fullscreen,
            &pipeline,
            &tex_bg,
            uniform_offset,
        );
        Ok(())
    }

    /// Encodes the custom filter from a [`GpuTexture`], reusing its cached bind group.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_texture(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        shaders: &ShaderRegistry,
        fullscreen: &mut FullscreenPass,
        source: &GpuTexture,
        sampler_key: SamplerKey,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        blend: BlendMode,
        uniform_bytes: &[u8],
    ) -> Result<(), Error2D> {
        let payload = if uniform_bytes.is_empty() {
            &[0u8; 16][..]
        } else {
            uniform_bytes
        };
        let uniform_offset = fullscreen.push_uniform_bytes(payload)?;
        fullscreen.flush_uniforms(ctx);
        let pipeline =
            fullscreen.prepare_pipeline(ctx, shaders, self.shader_id, target_format, blend)?;
        let tex_bg = fullscreen.get_or_create_texture_bind_group(
            ctx,
            source.id(),
            source.view(),
            sampler_key,
        );
        encode_fullscreen_pass(
            encoder,
            "mani_2d_texture_filter_pass",
            target_view,
            fullscreen,
            &pipeline,
            &tex_bg,
            uniform_offset,
        );
        Ok(())
    }
}

fn encode_fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &'static str,
    target_view: &wgpu::TextureView,
    fullscreen: &FullscreenPass,
    pipeline: &wgpu::RenderPipeline,
    tex_bg: &wgpu::BindGroup,
    uniform_offset: u32,
) {
    // LoadOp::DontCare is unsafe in wgpu 24; keep safe LoadOp::Load to preserve blended targets.
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target_view,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        occlusion_query_set: None,
        timestamp_writes: None,
    });
    fullscreen.draw(&mut pass, pipeline, tex_bg, uniform_offset);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_grade_and_custom_filter_validate_via_shader_registry() {
        let mut shaders = ShaderRegistry::new();
        let grade = ColorGradePass::new(&mut shaders).unwrap();
        let compiled = shaders.compile(grade.shader_id(), &[]).unwrap();
        assert_eq!(compiled.reflection.entry_points.len(), 2);

        let custom_wgsl = r#"
// #import "mani::fullscreen"
struct Params { amount: f32, _p0: f32, _p1: f32, _p2: f32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(1) @binding(0) var src_tex: texture_2d<f32>;
@group(1) @binding(1) var src_sampler: sampler;
@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let c = textureSample(src_tex, src_sampler, in.uv);
    return vec4<f32>(mix(c.rgb, vec3<f32>(1.0) - c.rgb, params.amount), c.a);
}
"#;
        let filter = TextureFilterPass::new(&mut shaders, "invert", custom_wgsl).unwrap();
        assert!(shaders.compile(filter.shader_id(), &[]).is_ok());

        // Broken WGSL is rejected immediately on CPU by naga.
        let invalid = TextureFilterPass::new(&mut shaders, "broken", "fn broken( {");
        assert!(matches!(invalid, Err(Error2D::Shader(_))));
    }
}
