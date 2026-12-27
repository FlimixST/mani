use std::num::NonZeroU32;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use mani_gpu::{
    BlendMode, GpuContext, GpuTexture, PooledTexture, SamplerKey, TextureId, TransientTextureDesc,
    TransientTexturePool,
};
use mani_shader::{ShaderId, ShaderRegistry};

use crate::error::Error2D;
use crate::filter::FullscreenPass;

const MAX_BLUR_PASSES: u32 = 8;
const MAX_BLUR_PASSES_USIZE: usize = MAX_BLUR_PASSES as usize;

/// Dual Kawase downsample shader importing `mani::fullscreen`.
pub const WGSL_KAWASE_DOWN: &str = r#"
// #import "mani::fullscreen"

struct KawaseUniform {
    half_px: vec2<f32>,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> params: KawaseUniform;
@group(1) @binding(0) var src_tex: texture_2d<f32>;
@group(1) @binding(1) var src_sampler: sampler;

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let half_px = params.half_px;
    var sum = textureSample(src_tex, src_sampler, in.uv) * 4.0;
    sum += textureSample(src_tex, src_sampler, in.uv - half_px);
    sum += textureSample(src_tex, src_sampler, in.uv + half_px);
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(half_px.x, -half_px.y));
    sum += textureSample(src_tex, src_sampler, in.uv - vec2<f32>(half_px.x, -half_px.y));
    return sum * 0.125;
}
"#;

/// Dual Kawase upsample shader importing `mani::fullscreen`.
pub const WGSL_KAWASE_UP: &str = r#"
// #import "mani::fullscreen"

struct KawaseUniform {
    half_px: vec2<f32>,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> params: KawaseUniform;
@group(1) @binding(0) var src_tex: texture_2d<f32>;
@group(1) @binding(1) var src_sampler: sampler;

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let half_px = params.half_px;
    var sum = vec4<f32>(0.0);
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(-half_px.x * 2.0, 0.0));
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(-half_px.x, half_px.y)) * 2.0;
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(0.0, half_px.y * 2.0));
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(half_px.x, half_px.y)) * 2.0;
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(half_px.x * 2.0, 0.0));
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(half_px.x, -half_px.y)) * 2.0;
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(0.0, -half_px.y * 2.0));
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(-half_px.x, -half_px.y)) * 2.0;
    return sum / 12.0;
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct KawaseUniform {
    half_px: [f32; 2],
    _pad: [f32; 2],
}

const _: () = assert!(size_of::<KawaseUniform>() == 16);

/// Dual Kawase blur pyramid backed by [`FullscreenPass`] and [`TransientTexturePool`].
#[derive(Debug, Clone, Copy)]
pub struct KawaseBlur {
    down_shader: ShaderId,
    up_shader: ShaderId,
}

impl KawaseBlur {
    /// Registers and CPU-validates both Dual Kawase shaders in `shaders`.
    pub fn new(shaders: &mut ShaderRegistry) -> Result<Self, Error2D> {
        let down_shader = shaders.register_source("mani_2d_kawase_down", WGSL_KAWASE_DOWN);
        let up_shader = shaders.register_source("mani_2d_kawase_up", WGSL_KAWASE_UP);
        let _ = shaders.compile(down_shader, &[])?;
        let _ = shaders.compile(up_shader, &[])?;
        Ok(Self {
            down_shader,
            up_shader,
        })
    }

    #[inline]
    pub const fn down_shader_id(&self) -> ShaderId {
        self.down_shader
    }

    #[inline]
    pub const fn up_shader_id(&self) -> ShaderId {
        self.up_shader
    }

    /// Blurs `source_view` into `target_view` using `passes` downsample/upsample pyramid levels.
    ///
    /// Intermediate pyramid targets are acquired from `pool` with zero per-frame allocations
    /// once warmed up.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        shaders: &ShaderRegistry,
        fullscreen: &mut FullscreenPass,
        pool: &mut TransientTexturePool,
        source_view: &wgpu::TextureView,
        source_size: (u32, u32),
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        passes: u32,
        offset: f32,
    ) -> Result<(), Error2D> {
        self.apply_inner(
            ctx,
            encoder,
            shaders,
            fullscreen,
            pool,
            None,
            source_view,
            source_size,
            target_view,
            target_format,
            passes,
            offset,
        )
    }

    /// Blurs a [`GpuTexture`] into `target_view`, reusing cached bind groups for all passes.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_texture(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        shaders: &ShaderRegistry,
        fullscreen: &mut FullscreenPass,
        pool: &mut TransientTexturePool,
        source: &GpuTexture,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        passes: u32,
        offset: f32,
    ) -> Result<(), Error2D> {
        self.apply_inner(
            ctx,
            encoder,
            shaders,
            fullscreen,
            pool,
            Some(source.id()),
            source.view(),
            source.size(),
            target_view,
            target_format,
            passes,
            offset,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_inner(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        shaders: &ShaderRegistry,
        fullscreen: &mut FullscreenPass,
        pool: &mut TransientTexturePool,
        source_id: Option<TextureId>,
        source_view: &wgpu::TextureView,
        source_size: (u32, u32),
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        passes: u32,
        offset: f32,
    ) -> Result<(), Error2D> {
        if source_size.0 == 0 || source_size.1 == 0 {
            return Err(Error2D::InvalidDimensions {
                width: source_size.0,
                height: source_size.1,
            });
        }
        if passes == 0 || passes > MAX_BLUR_PASSES {
            return Err(Error2D::InvalidBlurPasses(passes));
        }

        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let mut pyramid: [Option<Arc<PooledTexture>>; MAX_BLUR_PASSES_USIZE] =
            [const { None }; MAX_BLUR_PASSES_USIZE];
        let mut level_count = 0usize;
        let mut cur_w = source_size.0;
        let mut cur_h = source_size.1;
        for _ in 0..passes {
            cur_w = (cur_w / 2).max(1);
            cur_h = (cur_h / 2).max(1);
            let width = NonZeroU32::new(cur_w).ok_or(Error2D::InvalidDimensions {
                width: cur_w,
                height: cur_h,
            })?;
            let height = NonZeroU32::new(cur_h).ok_or(Error2D::InvalidDimensions {
                width: cur_w,
                height: cur_h,
            })?;
            let tex = pool.acquire(
                ctx,
                TransientTextureDesc {
                    width,
                    height,
                    format: target_format,
                    usage,
                },
            );
            pyramid[level_count] = Some(tex);
            level_count += 1;
            if cur_w == 1 && cur_h == 1 {
                break;
            }
        }

        let down_pipeline = fullscreen.prepare_pipeline(
            ctx,
            shaders,
            self.down_shader,
            target_format,
            BlendMode::Opaque,
        )?;
        let up_pipeline = fullscreen.prepare_pipeline(
            ctx,
            shaders,
            self.up_shader,
            target_format,
            BlendMode::Opaque,
        )?;

        let half_scale = 0.5 + offset;
        let mut down_offsets = [0u32; MAX_BLUR_PASSES_USIZE];
        let mut src_dims = source_size;
        for (idx, slot) in pyramid.iter().take(level_count).enumerate() {
            let Some(level) = slot else {
                continue;
            };
            let uniform = KawaseUniform {
                half_px: [
                    half_scale / src_dims.0 as f32,
                    half_scale / src_dims.1 as f32,
                ],
                _pad: [0.0; 2],
            };
            down_offsets[idx] = fullscreen.push_uniform(&uniform)?;
            src_dims = (level.desc.width.get(), level.desc.height.get());
        }

        let mut up_offsets = [0u32; MAX_BLUR_PASSES_USIZE];
        for (step, idx) in (0..level_count).rev().enumerate() {
            let Some(level) = &pyramid[idx] else {
                continue;
            };
            let uniform = KawaseUniform {
                half_px: [
                    half_scale / level.desc.width.get() as f32,
                    half_scale / level.desc.height.get() as f32,
                ],
                _pad: [0.0; 2],
            };
            up_offsets[step] = fullscreen.push_uniform(&uniform)?;
        }

        fullscreen.flush_uniforms(ctx);

        // Downsample chain: source_view -> pyramid[0] -> ... -> pyramid[level_count - 1].
        for idx in 0..level_count {
            let Some(level) = &pyramid[idx] else {
                continue;
            };
            if idx == 0 {
                if let Some(tex_id) = source_id {
                    let tex_bg = fullscreen.get_or_create_texture_bind_group(
                        ctx,
                        tex_id,
                        source_view,
                        SamplerKey::LINEAR_CLAMP,
                    );
                    record_blur_pass(
                        encoder,
                        "mani_2d_kawase_down_pass",
                        &level.view,
                        fullscreen,
                        &down_pipeline,
                        &tex_bg,
                        down_offsets[idx],
                    );
                } else {
                    let tex_bg = fullscreen.create_texture_bind_group(
                        ctx,
                        source_view,
                        SamplerKey::LINEAR_CLAMP,
                    );
                    record_blur_pass(
                        encoder,
                        "mani_2d_kawase_down_pass",
                        &level.view,
                        fullscreen,
                        &down_pipeline,
                        &tex_bg,
                        down_offsets[idx],
                    );
                }
            } else if let Some(prev) = &pyramid[idx - 1] {
                let tex_bg = fullscreen.get_or_create_texture_bind_group(
                    ctx,
                    prev.id,
                    &prev.view,
                    SamplerKey::LINEAR_CLAMP,
                );
                record_blur_pass(
                    encoder,
                    "mani_2d_kawase_down_pass",
                    &level.view,
                    fullscreen,
                    &down_pipeline,
                    &tex_bg,
                    down_offsets[idx],
                );
            }
        }

        // Upsample chain: pyramid[level_count - 1] -> ... -> pyramid[0] -> target_view.
        for (step, idx) in (0..level_count).rev().enumerate() {
            let Some(level) = &pyramid[idx] else {
                continue;
            };
            let dst_view = if idx == 0 {
                target_view
            } else if let Some(prev) = &pyramid[idx - 1] {
                &prev.view
            } else {
                continue;
            };
            let tex_bg = fullscreen.get_or_create_texture_bind_group(
                ctx,
                level.id,
                &level.view,
                SamplerKey::LINEAR_CLAMP,
            );
            record_blur_pass(
                encoder,
                "mani_2d_kawase_up_pass",
                dst_view,
                fullscreen,
                &up_pipeline,
                &tex_bg,
                up_offsets[step],
            );
        }

        Ok(())
    }
}

fn record_blur_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &'static str,
    target_view: &wgpu::TextureView,
    fullscreen: &FullscreenPass,
    pipeline: &wgpu::RenderPipeline,
    tex_bg: &wgpu::BindGroup,
    uniform_offset: u32,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        occlusion_query_set: None,
        timestamp_writes: None,
        multiview_mask: None,
    });
    fullscreen.draw(&mut pass, pipeline, tex_bg, uniform_offset);
}

#[cfg(test)]
mod tests {
    use super::*;
    use mani_gpu::GpuConfig;

    #[test]
    fn kawase_shaders_validate_via_shader_registry() -> Result<(), Box<dyn std::error::Error>> {
        let mut shaders = ShaderRegistry::new();
        let blur = KawaseBlur::new(&mut shaders)?;
        let down = shaders.compile(blur.down_shader_id(), &[])?;
        let up = shaders.compile(blur.up_shader_id(), &[])?;
        assert_eq!(down.reflection.entry_points.len(), 2);
        assert_eq!(up.reflection.entry_points.len(), 2);
        Ok(())
    }

    #[test]
    fn kawase_apply_multi_pass_validates_dynamic_offsets_on_gpu()
    -> Result<(), Box<dyn std::error::Error>> {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return Ok(());
        };
        let mut shaders = ShaderRegistry::new();
        let blur = KawaseBlur::new(&mut shaders)?;
        let mut fullscreen = FullscreenPass::new(&ctx);
        let mut pool = TransientTexturePool::default();
        pool.begin_frame();
        fullscreen.begin_frame();

        let format = wgpu::TextureFormat::Rgba8Unorm;
        let desc = wgpu::TextureDescriptor {
            label: Some("kawase_test_tex"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        };
        let src_tex = ctx.device().create_texture(&desc);
        let dst_tex = ctx.device().create_texture(&desc);
        let src_view = src_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let dst_view = dst_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kawase_test_enc"),
            });
        blur.apply(
            &ctx,
            &mut encoder,
            &shaders,
            &mut fullscreen,
            &mut pool,
            &src_view,
            (64, 64),
            &dst_view,
            format,
            3,
            1.0,
        )?;
        ctx.queue().submit(std::iter::once(encoder.finish()));
        let _ = ctx.device().poll(wgpu::PollType::wait_indefinitely());
        Ok(())
    }
}
