use std::num::{NonZeroU32, NonZeroU64};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use mani_core::LinearColor;
use mani_gpu::{
    BlendMode, GpuContext, MsaaSamples, PipelineCache, PooledTexture, RenderPipelineKey,
    SamplerKey, TransientTextureDesc, align_up,
};
use mani_shader::{ShaderId, ShaderRegistry};

use crate::error::RenderError;
use crate::post::{PostContext, PostEffect};
use crate::shaders::BuiltinShaders;

const BLOOM_PASSES_MAX: u32 = 8;
const BLOOM_PASSES_MAX_USIZE: usize = BLOOM_PASSES_MAX as usize;
const BLOOM_SLOTS_MAX: u64 = 2 + 2 * (BLOOM_PASSES_MAX as u64);
const SSAO_COMPOSITE_SHADER_BIT: u64 = 1u64 << 62;

/// Configuration for [`BloomEffect`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BloomConfig {
    pub enabled: bool,
    pub threshold: f32,
    pub knee: f32,
    pub intensity: f32,
    pub passes: u32,
    pub radius: f32,
}

impl Default for BloomConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: 1.0,
            knee: 0.5,
            intensity: 0.35,
            passes: 4,
            radius: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BloomUniforms {
    threshold: f32,
    knee: f32,
    intensity: f32,
    radius: f32,
    inv_width: f32,
    inv_height: f32,
    _pad0: f32,
    _pad1: f32,
}

const _: () = assert!(size_of::<BloomUniforms>() == 32);

/// Bright-pass extract + Dual Kawase downsample/upsample pyramid + additive bloom composite.
#[derive(Debug)]
pub struct BloomEffect {
    extract_shader: ShaderId,
    downsample_shader: ShaderId,
    upsample_shader: ShaderId,
    composite_shader: ShaderId,
    single_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    uniform_stride: u64,
    pyramid_format: wgpu::TextureFormat,
    staging: Vec<u8>,
    cached_extract_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    cached_mip_bgs: [Option<(wgpu::TextureView, wgpu::BindGroup)>; BLOOM_PASSES_MAX_USIZE],
    cached_composite_bg: Option<(wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup)>,
    pub config: BloomConfig,
}

impl BloomEffect {
    pub fn new(ctx: &GpuContext, shaders: &BuiltinShaders, config: BloomConfig) -> Self {
        let device = ctx.device();
        let align = u64::from(ctx.limits().min_uniform_buffer_offset_alignment).max(256);
        let uniform_size = u64::try_from(size_of::<BloomUniforms>()).unwrap_or(32);
        let uniform_stride = align_up(uniform_size, align);
        let buffer_bytes = uniform_stride * BLOOM_SLOTS_MAX;

        let single_bgl = create_bloom_single_bgl(device, uniform_size);
        let composite_bgl = create_bloom_composite_bgl(device, uniform_size);
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani_post_bloom_uniforms"),
            size: buffer_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_len = usize::try_from(buffer_bytes).unwrap_or(4608);
        let pyramid_format = if device
            .features()
            .contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE)
        {
            wgpu::TextureFormat::Rg11b10Ufloat
        } else {
            wgpu::TextureFormat::Rgba16Float
        };

        Self {
            extract_shader: shaders.post_bloom_extract,
            downsample_shader: shaders.post_bloom_downsample,
            upsample_shader: shaders.post_bloom_upsample,
            composite_shader: shaders.post_bloom_composite,
            single_bgl,
            composite_bgl,
            uniform_buffer,
            uniform_stride,
            pyramid_format,
            staging: vec![0u8; staging_len],
            cached_extract_bg: None,
            cached_mip_bgs: std::array::from_fn(|_| None),
            cached_composite_bg: None,
            config,
        }
    }

    fn write_slot(&mut self, slot: u64, uniforms: &BloomUniforms) -> u32 {
        let byte_offset = slot * self.uniform_stride;
        let start = usize::try_from(byte_offset).unwrap_or(0);
        let bytes = bytemuck::bytes_of(uniforms);
        if start + bytes.len() <= self.staging.len() {
            self.staging[start..start + bytes.len()].copy_from_slice(bytes);
        }
        u32::try_from(byte_offset).unwrap_or(0)
    }

    fn make_uniforms(&self, width: u32, height: u32) -> BloomUniforms {
        BloomUniforms {
            threshold: self.config.threshold,
            knee: self.config.knee,
            intensity: self.config.intensity,
            radius: self.config.radius,
            inv_width: 1.0 / (width.max(1) as f32),
            inv_height: 1.0 / (height.max(1) as f32),
            _pad0: 0.0,
            _pad1: 0.0,
        }
    }
}

impl PostEffect for BloomEffect {
    fn name(&self) -> &str {
        "bloom"
    }

    fn enabled(&self) -> bool {
        self.config.enabled && self.config.intensity > 0.0
    }

    fn execute(&mut self, ctx: &mut PostContext<'_>) -> Result<(), RenderError> {
        let passes = self.config.passes.clamp(1, BLOOM_PASSES_MAX) as usize;
        let mut mip_sizes = [(0u32, 0u32); BLOOM_PASSES_MAX_USIZE];
        let mut mip_w = (ctx.width / 2).max(1);
        let mut mip_h = (ctx.height / 2).max(1);
        for size in mip_sizes.iter_mut().take(passes) {
            *size = (mip_w, mip_h);
            mip_w = (mip_w / 2).max(1);
            mip_h = (mip_h / 2).max(1);
        }

        let mut mips: [Option<Arc<PooledTexture>>; BLOOM_PASSES_MAX_USIZE] =
            std::array::from_fn(|_| None);
        for i in 0..passes {
            let (w, h) = mip_sizes[i];
            let desc = TransientTextureDesc {
                width: NonZeroU32::new(w).unwrap_or(NonZeroU32::MIN),
                height: NonZeroU32::new(h).unwrap_or(NonZeroU32::MIN),
                format: self.pyramid_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
            };
            mips[i] = Some(ctx.transient.acquire(ctx.ctx, desc));
        }

        // Stage all per-pass uniform slots before encoding so one write_buffer feeds every pass.
        let mut slot_index: u64 = 0;
        let extract_u = self.make_uniforms(ctx.width, ctx.height);
        let extract_offset = self.write_slot(slot_index, &extract_u);
        slot_index += 1;

        let step_count = passes.saturating_sub(1);
        let mut down_offsets = [0u32; BLOOM_PASSES_MAX_USIZE];
        for i in 0..step_count {
            let (w, h) = mip_sizes[i];
            let u = self.make_uniforms(w, h);
            down_offsets[i] = self.write_slot(slot_index, &u);
            slot_index += 1;
        }

        let mut up_offsets = [0u32; BLOOM_PASSES_MAX_USIZE];
        for (step_idx, offset_slot) in up_offsets.iter_mut().enumerate().take(step_count) {
            let src_idx = passes - 1 - step_idx;
            let (w, h) = mip_sizes[src_idx];
            let u = self.make_uniforms(w, h);
            *offset_slot = self.write_slot(slot_index, &u);
            slot_index += 1;
        }

        let composite_u = self.make_uniforms(ctx.width, ctx.height);
        let composite_offset = self.write_slot(slot_index, &composite_u);
        slot_index += 1;

        let used_bytes = usize::try_from(slot_index * self.uniform_stride)
            .unwrap_or(self.staging.len())
            .min(self.staging.len());
        ctx.ctx
            .queue()
            .write_buffer(&self.uniform_buffer, 0, &self.staging[..used_bytes]);

        let sampler = ctx.ctx.sampler(SamplerKey::LINEAR_CLAMP);
        let uniform_size = NonZeroU64::new(u64::try_from(size_of::<BloomUniforms>()).unwrap_or(32));

        let extract_pipe = get_or_create_fullscreen_pipeline(
            ctx.ctx,
            ctx.pipelines,
            ctx.shaders,
            self.extract_shader,
            &[],
            0,
            self.pyramid_format,
            &self.single_bgl,
            "mani_post_bloom_extract",
        )?;
        let down_pipe = get_or_create_fullscreen_pipeline(
            ctx.ctx,
            ctx.pipelines,
            ctx.shaders,
            self.downsample_shader,
            &[],
            0,
            self.pyramid_format,
            &self.single_bgl,
            "mani_post_bloom_downsample",
        )?;
        let up_pipe = get_or_create_fullscreen_pipeline(
            ctx.ctx,
            ctx.pipelines,
            ctx.shaders,
            self.upsample_shader,
            &[],
            0,
            self.pyramid_format,
            &self.single_bgl,
            "mani_post_bloom_upsample",
        )?;
        let composite_pipe = get_or_create_fullscreen_pipeline(
            ctx.ctx,
            ctx.pipelines,
            ctx.shaders,
            self.composite_shader,
            &[],
            0,
            ctx.output_format,
            &self.composite_bgl,
            "mani_post_bloom_composite",
        )?;

        if !matches!(&self.cached_extract_bg, Some((v, _)) if v == ctx.input_view) {
            let bg = create_bloom_single_bg(
                ctx.ctx.device(),
                &self.single_bgl,
                ctx.input_view,
                &sampler,
                &self.uniform_buffer,
                uniform_size,
            );
            self.cached_extract_bg = Some((ctx.input_view.clone(), bg));
        }

        for i in 0..passes {
            if let Some(ref mip) = mips[i]
                && !matches!(&self.cached_mip_bgs[i], Some((v, _)) if v == &mip.view)
            {
                let bg = create_bloom_single_bg(
                    ctx.ctx.device(),
                    &self.single_bgl,
                    &mip.view,
                    &sampler,
                    &self.uniform_buffer,
                    uniform_size,
                );
                self.cached_mip_bgs[i] = Some((mip.view.clone(), bg));
            }
        }

        if let (Some((_, extract_bg)), Some(mip0)) = (&self.cached_extract_bg, &mips[0]) {
            encode_fullscreen_draw(
                ctx.encoder,
                &mip0.view,
                &extract_pipe,
                extract_bg,
                &[extract_offset],
                "mani_bloom_extract_pass",
            );
        }

        for (i, &offset) in down_offsets.iter().take(step_count).enumerate() {
            if let (Some((_, bg)), Some(dst)) = (&self.cached_mip_bgs[i], &mips[i + 1]) {
                encode_fullscreen_draw(
                    ctx.encoder,
                    &dst.view,
                    &down_pipe,
                    bg,
                    &[offset],
                    "mani_bloom_down_pass",
                );
            }
        }

        for (step_idx, &offset) in up_offsets.iter().take(step_count).enumerate() {
            let src_idx = passes - 1 - step_idx;
            let dst_idx = src_idx - 1;
            if let (Some((_, bg)), Some(dst)) = (&self.cached_mip_bgs[src_idx], &mips[dst_idx]) {
                encode_fullscreen_draw(
                    ctx.encoder,
                    &dst.view,
                    &up_pipe,
                    bg,
                    &[offset],
                    "mani_bloom_up_pass",
                );
            }
        }

        if let Some(ref mip0) = mips[0] {
            let needs_comp = !matches!(
                &self.cached_composite_bg,
                Some((in_v, m0_v, _)) if in_v == ctx.input_view && m0_v == &mip0.view
            );
            if needs_comp {
                let bg = ctx
                    .ctx
                    .device()
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("mani_post_bloom_composite_bg"),
                        layout: &self.composite_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(ctx.input_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&mip0.view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(&sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &self.uniform_buffer,
                                    offset: 0,
                                    size: uniform_size,
                                }),
                            },
                        ],
                    });
                self.cached_composite_bg = Some((ctx.input_view.clone(), mip0.view.clone(), bg));
            }
            if let Some((_, _, ref composite_bg)) = self.cached_composite_bg {
                encode_fullscreen_draw(
                    ctx.encoder,
                    ctx.output_view,
                    &composite_pipe,
                    composite_bg,
                    &[composite_offset],
                    "mani_bloom_composite_pass",
                );
            }
        }

        Ok(())
    }
}

/// Configuration for [`DofEffect`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DofConfig {
    pub enabled: bool,
    pub focus_distance: f32,
    pub focus_range: f32,
    pub max_blur: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for DofConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            focus_distance: 10.0,
            focus_range: 5.0,
            max_blur: 6.0,
            near: 0.1,
            far: 200.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DofUniforms {
    focus_distance: f32,
    focus_range: f32,
    max_blur: f32,
    near: f32,
    far: f32,
    inv_width: f32,
    inv_height: f32,
    has_depth: u32,
}

const _: () = assert!(size_of::<DofUniforms>() == 32);

/// Depth/CoC-aware bokeh blur post effect with screen-space radial fallback when depth is absent.
#[derive(Debug)]
pub struct DofEffect {
    shader_id: ShaderId,
    bgl: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    _fallback_depth_tex: wgpu::Texture,
    fallback_depth_view: wgpu::TextureView,
    cached_bg: Option<(wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup)>,
    pub config: DofConfig,
}

impl DofEffect {
    pub fn new(ctx: &GpuContext, shader_id: ShaderId, config: DofConfig) -> Self {
        let device = ctx.device();
        let size = u64::try_from(size_of::<DofUniforms>()).unwrap_or(32);
        let bgl = create_depth_post_bgl(device, "mani_post_dof_bgl", size);
        let uniform_buffer = create_uniform_buffer(device, "mani_post_dof_uniforms", size);
        let (_fallback_depth_tex, fallback_depth_view) = create_fallback_depth_texture(device);
        Self {
            shader_id,
            bgl,
            uniform_buffer,
            _fallback_depth_tex,
            fallback_depth_view,
            cached_bg: None,
            config,
        }
    }
}

impl PostEffect for DofEffect {
    fn name(&self) -> &str {
        "dof"
    }

    fn enabled(&self) -> bool {
        self.config.enabled && self.config.max_blur > 0.1
    }

    fn execute(&mut self, ctx: &mut PostContext<'_>) -> Result<(), RenderError> {
        let (depth_view, has_depth) = match ctx.depth_view {
            Some(view) => (view, 1u32),
            None => (&self.fallback_depth_view, 0u32),
        };
        let uniforms = DofUniforms {
            focus_distance: self.config.focus_distance,
            focus_range: self.config.focus_range,
            max_blur: self.config.max_blur,
            near: self.config.near,
            far: self.config.far,
            inv_width: 1.0 / (ctx.width.max(1) as f32),
            inv_height: 1.0 / (ctx.height.max(1) as f32),
            has_depth,
        };
        ctx.ctx
            .queue()
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let needs_rebuild = !matches!(
            &self.cached_bg,
            Some((in_v, dep_v, _)) if in_v == ctx.input_view && dep_v == depth_view
        );
        if needs_rebuild {
            let sampler = ctx.ctx.sampler(SamplerKey::LINEAR_CLAMP);
            let bg = create_depth_post_bg(
                ctx.ctx.device(),
                "mani_post_dof_bg",
                &self.bgl,
                ctx.input_view,
                depth_view,
                &sampler,
                &self.uniform_buffer,
            );
            self.cached_bg = Some((ctx.input_view.clone(), depth_view.clone(), bg));
        }

        let pipeline = get_or_create_fullscreen_pipeline(
            ctx.ctx,
            ctx.pipelines,
            ctx.shaders,
            self.shader_id,
            &[],
            0,
            ctx.output_format,
            &self.bgl,
            "mani_post_dof",
        )?;
        if let Some((_, _, ref bind_group)) = self.cached_bg {
            encode_fullscreen_draw(
                ctx.encoder,
                ctx.output_view,
                &pipeline,
                bind_group,
                &[],
                "mani_post_dof_pass",
            );
        }
        Ok(())
    }
}

/// Configuration for [`SsaoEffect`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsaoConfig {
    pub enabled: bool,
    pub radius: f32,
    pub bias: f32,
    pub intensity: f32,
    pub power: f32,
}

impl Default for SsaoConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            radius: 0.5,
            bias: 0.025,
            intensity: 1.0,
            power: 1.5,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SsaoUniforms {
    radius: f32,
    bias: f32,
    intensity: f32,
    power: f32,
    inv_width: f32,
    inv_height: f32,
    has_depth: u32,
    _pad: u32,
}

const _: () = assert!(size_of::<SsaoUniforms>() == 32);

/// Half-resolution hemisphere screen-space ambient occlusion post effect.
#[derive(Debug)]
pub struct SsaoEffect {
    shader_id: ShaderId,
    ao_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    _fallback_depth_tex: wgpu::Texture,
    fallback_depth_view: wgpu::TextureView,
    cached_ao_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    cached_composite_bg: Option<(wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup)>,
    pub config: SsaoConfig,
}

impl SsaoEffect {
    pub fn new(ctx: &GpuContext, shader_id: ShaderId, config: SsaoConfig) -> Self {
        let device = ctx.device();
        let size = u64::try_from(size_of::<SsaoUniforms>()).unwrap_or(32);
        let ao_bgl = create_ssao_ao_bgl(device, size);
        let composite_bgl = create_ssao_composite_bgl(device);
        let uniform_buffer = create_uniform_buffer(device, "mani_post_ssao_uniforms", size);
        let (_fallback_depth_tex, fallback_depth_view) = create_fallback_depth_texture(device);
        Self {
            shader_id,
            ao_bgl,
            composite_bgl,
            uniform_buffer,
            _fallback_depth_tex,
            fallback_depth_view,
            cached_ao_bg: None,
            cached_composite_bg: None,
            config,
        }
    }
}

impl PostEffect for SsaoEffect {
    fn name(&self) -> &str {
        "ssao"
    }

    fn enabled(&self) -> bool {
        self.config.enabled && self.config.intensity > 0.0
    }

    fn execute(&mut self, ctx: &mut PostContext<'_>) -> Result<(), RenderError> {
        let (depth_view, has_depth) = match ctx.depth_view {
            Some(view) => (view, 1u32),
            None => (&self.fallback_depth_view, 0u32),
        };
        let half_w = (ctx.width / 2).max(1);
        let half_h = (ctx.height / 2).max(1);
        let ao_tex = ctx.transient.acquire(
            ctx.ctx,
            TransientTextureDesc {
                width: NonZeroU32::new(half_w).unwrap_or(NonZeroU32::MIN),
                height: NonZeroU32::new(half_h).unwrap_or(NonZeroU32::MIN),
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
            },
        );

        let uniforms = SsaoUniforms {
            radius: self.config.radius,
            bias: self.config.bias,
            intensity: self.config.intensity,
            power: self.config.power,
            inv_width: 1.0 / (half_w as f32),
            inv_height: 1.0 / (half_h as f32),
            has_depth,
            _pad: 0,
        };
        ctx.ctx
            .queue()
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        if !matches!(&self.cached_ao_bg, Some((v, _)) if v == depth_view) {
            let bg = ctx
                .ctx
                .device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mani_post_ssao_ao_bg"),
                    layout: &self.ao_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.uniform_buffer.as_entire_binding(),
                        },
                    ],
                });
            self.cached_ao_bg = Some((depth_view.clone(), bg));
        }

        let ao_pipeline = get_or_create_fullscreen_pipeline(
            ctx.ctx,
            ctx.pipelines,
            ctx.shaders,
            self.shader_id,
            &[],
            0,
            wgpu::TextureFormat::R8Unorm,
            &self.ao_bgl,
            "mani_post_ssao_ao",
        )?;
        if let Some((_, ref ao_bg)) = self.cached_ao_bg {
            encode_fullscreen_draw(
                ctx.encoder,
                &ao_tex.view,
                &ao_pipeline,
                ao_bg,
                &[],
                "mani_post_ssao_ao_pass",
            );
        }

        let needs_comp = !matches!(
            &self.cached_composite_bg,
            Some((in_v, ao_v, _)) if in_v == ctx.input_view && ao_v == &ao_tex.view
        );
        if needs_comp {
            let sampler = ctx.ctx.sampler(SamplerKey::LINEAR_CLAMP);
            let bg = ctx
                .ctx
                .device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mani_post_ssao_composite_bg"),
                    layout: &self.composite_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(ctx.input_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&ao_tex.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&sampler),
                        },
                    ],
                });
            self.cached_composite_bg = Some((ctx.input_view.clone(), ao_tex.view.clone(), bg));
        }

        let composite_pipeline = get_or_create_fullscreen_pipeline(
            ctx.ctx,
            ctx.pipelines,
            ctx.shaders,
            self.shader_id,
            &["SSAO_COMPOSITE"],
            SSAO_COMPOSITE_SHADER_BIT,
            ctx.output_format,
            &self.composite_bgl,
            "mani_post_ssao_composite",
        )?;
        if let Some((_, _, ref comp_bg)) = self.cached_composite_bg {
            encode_fullscreen_draw(
                ctx.encoder,
                ctx.output_view,
                &composite_pipeline,
                comp_bg,
                &[],
                "mani_post_ssao_composite_pass",
            );
        }
        Ok(())
    }
}

/// Configuration for [`ChromaticVignetteEffect`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChromaticVignetteConfig {
    pub enabled: bool,
    pub chromatic_aberration: f32,
    pub vignette_intensity: f32,
    pub vignette_smoothness: f32,
    pub saturation: f32,
    pub contrast: f32,
    pub brightness: f32,
    pub exposure: f32,
}

impl Default for ChromaticVignetteConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            chromatic_aberration: 0.003,
            vignette_intensity: 0.25,
            vignette_smoothness: 0.45,
            saturation: 1.0,
            contrast: 1.0,
            brightness: 0.0,
            exposure: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ChromaticVignetteUniforms {
    chromatic_aberration: f32,
    vignette_intensity: f32,
    vignette_smoothness: f32,
    saturation: f32,
    contrast: f32,
    brightness: f32,
    exposure: f32,
    _pad: f32,
}

const _: () = assert!(size_of::<ChromaticVignetteUniforms>() == 32);

/// Chromatic aberration, radial vignette, and color grading post effect.
#[derive(Debug)]
pub struct ChromaticVignetteEffect {
    shader_id: ShaderId,
    bgl: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    cached_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    pub config: ChromaticVignetteConfig,
}

impl ChromaticVignetteEffect {
    pub fn new(ctx: &GpuContext, shader_id: ShaderId, config: ChromaticVignetteConfig) -> Self {
        let device = ctx.device();
        let size = u64::try_from(size_of::<ChromaticVignetteUniforms>()).unwrap_or(32);
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_post_chromatic_vignette_bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size),
                    },
                    count: None,
                },
            ],
        });
        let uniform_buffer =
            create_uniform_buffer(device, "mani_post_chromatic_vignette_uniforms", size);
        Self {
            shader_id,
            bgl,
            uniform_buffer,
            cached_bg: None,
            config,
        }
    }
}

impl PostEffect for ChromaticVignetteEffect {
    fn name(&self) -> &str {
        "chromatic_vignette"
    }

    fn enabled(&self) -> bool {
        self.config.enabled
            && (self.config.chromatic_aberration.abs() > 1e-6
                || self.config.vignette_intensity > 0.0
                || (self.config.saturation - 1.0).abs() > 1e-5
                || (self.config.contrast - 1.0).abs() > 1e-5
                || self.config.brightness.abs() > 1e-5
                || (self.config.exposure - 1.0).abs() > 1e-5)
    }

    fn execute(&mut self, ctx: &mut PostContext<'_>) -> Result<(), RenderError> {
        let uniforms = ChromaticVignetteUniforms {
            chromatic_aberration: self.config.chromatic_aberration,
            vignette_intensity: self.config.vignette_intensity,
            vignette_smoothness: self.config.vignette_smoothness,
            saturation: self.config.saturation,
            contrast: self.config.contrast,
            brightness: self.config.brightness,
            exposure: self.config.exposure,
            _pad: 0.0,
        };
        ctx.ctx
            .queue()
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        if !matches!(&self.cached_bg, Some((v, _)) if v == ctx.input_view) {
            let sampler = ctx.ctx.sampler(SamplerKey::LINEAR_CLAMP);
            let bg = ctx
                .ctx
                .device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mani_post_chromatic_vignette_bg"),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(ctx.input_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.uniform_buffer.as_entire_binding(),
                        },
                    ],
                });
            self.cached_bg = Some((ctx.input_view.clone(), bg));
        }

        let pipeline = get_or_create_fullscreen_pipeline(
            ctx.ctx,
            ctx.pipelines,
            ctx.shaders,
            self.shader_id,
            &[],
            0,
            ctx.output_format,
            &self.bgl,
            "mani_post_chromatic_vignette",
        )?;
        if let Some((_, ref bind_group)) = self.cached_bg {
            encode_fullscreen_draw(
                ctx.encoder,
                ctx.output_view,
                &pipeline,
                bind_group,
                &[],
                "mani_post_chromatic_vignette_pass",
            );
        }
        Ok(())
    }
}

/// Distance attenuation curve for [`FogEffect`].
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FogMode {
    #[default]
    Linear = 0,
    Exp = 1,
    Exp2 = 2,
}

impl FogMode {
    #[inline]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Configuration for [`FogEffect`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FogConfig {
    pub enabled: bool,
    pub color: LinearColor,
    pub start: f32,
    pub end: f32,
    pub density: f32,
    pub mode: FogMode,
}

impl Default for FogConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            color: LinearColor::rgb(0.6, 0.7, 0.8),
            start: 10.0,
            end: 120.0,
            density: 0.02,
            mode: FogMode::Linear,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FogUniforms {
    color: [f32; 4],
    start: f32,
    end: f32,
    density: f32,
    near: f32,
    far: f32,
    _pad0: f32,
    mode: u32,
    has_depth: u32,
}

const _: () = assert!(size_of::<FogUniforms>() == 48);

/// Distance fog post effect supporting linear, exponential, and squared-exponential falloff.
#[derive(Debug)]
pub struct FogEffect {
    shader_id: ShaderId,
    bgl: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    _fallback_depth_tex: wgpu::Texture,
    fallback_depth_view: wgpu::TextureView,
    cached_bg: Option<(wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup)>,
    pub config: FogConfig,
    pub near: f32,
    pub far: f32,
}

impl FogEffect {
    pub fn new(ctx: &GpuContext, shader_id: ShaderId, config: FogConfig) -> Self {
        let device = ctx.device();
        let size = u64::try_from(size_of::<FogUniforms>()).unwrap_or(48);
        let bgl = create_depth_post_bgl(device, "mani_post_fog_bgl", size);
        let uniform_buffer = create_uniform_buffer(device, "mani_post_fog_uniforms", size);
        let (_fallback_depth_tex, fallback_depth_view) = create_fallback_depth_texture(device);
        Self {
            shader_id,
            bgl,
            uniform_buffer,
            _fallback_depth_tex,
            fallback_depth_view,
            cached_bg: None,
            config,
            near: 0.1,
            far: 200.0,
        }
    }
}

impl PostEffect for FogEffect {
    fn name(&self) -> &str {
        "fog"
    }

    fn enabled(&self) -> bool {
        self.config.enabled && (self.config.mode == FogMode::Linear || self.config.density > 0.0)
    }

    fn execute(&mut self, ctx: &mut PostContext<'_>) -> Result<(), RenderError> {
        let (depth_view, has_depth) = match ctx.depth_view {
            Some(view) => (view, 1u32),
            None => (&self.fallback_depth_view, 0u32),
        };
        let uniforms = FogUniforms {
            color: self.config.color.to_array(),
            start: self.config.start,
            end: self.config.end,
            density: self.config.density,
            near: self.near,
            far: self.far,
            _pad0: 0.0,
            mode: self.config.mode.as_u32(),
            has_depth,
        };
        ctx.ctx
            .queue()
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let needs_rebuild = !matches!(
            &self.cached_bg,
            Some((in_v, dep_v, _)) if in_v == ctx.input_view && dep_v == depth_view
        );
        if needs_rebuild {
            let sampler = ctx.ctx.sampler(SamplerKey::LINEAR_CLAMP);
            let bg = create_depth_post_bg(
                ctx.ctx.device(),
                "mani_post_fog_bg",
                &self.bgl,
                ctx.input_view,
                depth_view,
                &sampler,
                &self.uniform_buffer,
            );
            self.cached_bg = Some((ctx.input_view.clone(), depth_view.clone(), bg));
        }

        let pipeline = get_or_create_fullscreen_pipeline(
            ctx.ctx,
            ctx.pipelines,
            ctx.shaders,
            self.shader_id,
            &[],
            0,
            ctx.output_format,
            &self.bgl,
            "mani_post_fog",
        )?;
        if let Some((_, _, ref bind_group)) = self.cached_bg {
            encode_fullscreen_draw(
                ctx.encoder,
                ctx.output_view,
                &pipeline,
                bind_group,
                &[],
                "mani_post_fog_pass",
            );
        }
        Ok(())
    }
}

fn create_bloom_single_bgl(device: &wgpu::Device, uniform_size: u64) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani_post_bloom_single_bgl"),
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
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(uniform_size),
                },
                count: None,
            },
        ],
    })
}

fn create_bloom_composite_bgl(device: &wgpu::Device, uniform_size: u64) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani_post_bloom_composite_bgl"),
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
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(uniform_size),
                },
                count: None,
            },
        ],
    })
}

fn create_bloom_single_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    input_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    uniform_buffer: &wgpu::Buffer,
    uniform_size: Option<NonZeroU64>,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_post_bloom_single_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(input_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: uniform_buffer,
                    offset: 0,
                    size: uniform_size,
                }),
            },
        ],
    })
}

fn create_depth_post_bgl(
    device: &wgpu::Device,
    label: &'static str,
    uniform_size: u64,
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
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
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(uniform_size),
                },
                count: None,
            },
        ],
    })
}

fn create_depth_post_bg(
    device: &wgpu::Device,
    label: &'static str,
    layout: &wgpu::BindGroupLayout,
    input_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    uniform_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(input_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: uniform_buffer.as_entire_binding(),
            },
        ],
    })
}

fn create_uniform_buffer(device: &wgpu::Device, label: &'static str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_fallback_depth_texture(device: &wgpu::Device) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mani_post_fallback_depth"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_ssao_ao_bgl(device: &wgpu::Device, uniform_size: u64) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani_post_ssao_ao_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(uniform_size),
                },
                count: None,
            },
        ],
    })
}

fn create_ssao_composite_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani_post_ssao_composite_bgl"),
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
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn get_or_create_fullscreen_pipeline(
    ctx: &GpuContext,
    pipelines: &mut PipelineCache<RenderPipelineKey>,
    shaders: &ShaderRegistry,
    shader_id: ShaderId,
    defines: &[&str],
    shader_key_bits: u64,
    output_format: wgpu::TextureFormat,
    bgl: &wgpu::BindGroupLayout,
    label: &'static str,
) -> Result<std::sync::Arc<wgpu::RenderPipeline>, RenderError> {
    let key = RenderPipelineKey {
        shader_id: shader_id.raw() | shader_key_bits,
        target_format: output_format,
        depth_format: None,
        msaa: MsaaSamples::Off,
        blend: BlendMode::Opaque,
        cull_mode: None,
    };
    pipelines.get_or_create_render(key, || -> Result<_, RenderError> {
        let module = shaders.get_or_create_wgpu_module(ctx.device(), shader_id, defines)?;
        let layout = ctx
            .device()
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            });
        Ok(ctx
            .device()
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: output_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            }))
    })
}

fn encode_fullscreen_draw(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    dynamic_offsets: &[u32],
    label: &'static str,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, dynamic_offsets);
    pass.draw(0..3, 0..1);
}

#[cfg(test)]
mod tests {
    use mani_gpu::{GpuConfig, TransientTexturePool};

    use super::*;
    use crate::post::{AgxTonemapEffect, PostProcessStack};
    use crate::shaders::register_builtin_3d_shaders;

    #[test]
    fn post_stack_executes_bloom_chromatic_vignette_and_agx_on_headless_gpu() {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };

        let mut registry = ShaderRegistry::new();
        let shaders = register_builtin_3d_shaders(&mut registry);

        let mut stack = PostProcessStack::new();
        stack.push(Box::new(BloomEffect::new(
            &ctx,
            &shaders,
            BloomConfig {
                passes: 3,
                ..BloomConfig::default()
            },
        )));
        stack.push(Box::new(ChromaticVignetteEffect::new(
            &ctx,
            shaders.post_chromatic_vignette,
            ChromaticVignetteConfig::default(),
        )));
        stack.push(Box::new(AgxTonemapEffect::new(&ctx, shaders.post_agx)));

        let desc = TransientTextureDesc {
            width: NonZeroU32::new(64).unwrap(),
            height: NonZeroU32::new(64).unwrap(),
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        };
        let out_desc = TransientTextureDesc {
            format: wgpu::TextureFormat::Rgba8Unorm,
            ..desc
        };

        let mut transient = TransientTexturePool::new(4);
        transient.begin_frame();
        let scene_in = transient.acquire(&ctx, desc);
        let final_out = transient.acquire(&ctx, out_desc);

        let mut pipelines = PipelineCache::new();
        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

        stack
            .execute(
                &ctx,
                &mut encoder,
                &mut transient,
                &mut pipelines,
                &registry,
                &scene_in.view,
                &final_out.view,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureFormat::Rgba8Unorm,
                64,
                64,
            )
            .unwrap();

        ctx.queue().submit(std::iter::once(encoder.finish()));
    }

    #[test]
    fn post_stack_executes_depth_aware_effects_with_and_without_depth_view() {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };

        let mut registry = ShaderRegistry::new();
        let shaders = register_builtin_3d_shaders(&mut registry);

        let mut stack = PostProcessStack::new();
        stack.push(Box::new(SsaoEffect::new(
            &ctx,
            shaders.post_ssao,
            SsaoConfig::default(),
        )));
        stack.push(Box::new(FogEffect::new(
            &ctx,
            shaders.post_fog,
            FogConfig {
                mode: FogMode::Exp2,
                ..FogConfig::default()
            },
        )));
        stack.push(Box::new(DofEffect::new(
            &ctx,
            shaders.post_dof,
            DofConfig::default(),
        )));

        let color_desc = TransientTextureDesc {
            width: NonZeroU32::new(32).unwrap(),
            height: NonZeroU32::new(32).unwrap(),
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        };
        let depth_tex = ctx.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("test_post_depth"),
            size: wgpu::Extent3d {
                width: 32,
                height: 32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut transient = TransientTexturePool::new(4);
        let mut pipelines = PipelineCache::new();

        for depth in [None, Some(&depth_view)] {
            transient.begin_frame();
            let scene_in = transient.acquire(&ctx, color_desc);
            let final_out = transient.acquire(&ctx, color_desc);
            let mut encoder = ctx
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

            stack
                .execute_with_depth(
                    &ctx,
                    &mut encoder,
                    &mut transient,
                    &mut pipelines,
                    &registry,
                    &scene_in.view,
                    &final_out.view,
                    depth,
                    wgpu::TextureFormat::Rgba16Float,
                    wgpu::TextureFormat::Rgba16Float,
                    32,
                    32,
                )
                .unwrap();

            ctx.queue().submit(std::iter::once(encoder.finish()));
        }
    }
}
