use std::num::NonZeroU32;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use mani_gpu::{
    BlendMode, GpuContext, PooledTexture, SamplerKey, TransientTextureDesc, TransientTexturePool,
};
use mani_shader::{ShaderId, ShaderRegistry};

use crate::error::Error2D;
use crate::filter::FullscreenPass;

const MAX_BLUR_PASSES: u32 = 8;

/// Dual Kawase downsample shader importing `mani::fullscreen`.
pub const WGSL_KAWASE_DOWN: &str = r#"
// #import "mani::fullscreen"

struct KawaseUniform {
    texel_size: vec2<f32>,
    offset: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> params: KawaseUniform;
@group(1) @binding(0) var src_tex: texture_2d<f32>;
@group(1) @binding(1) var src_sampler: sampler;

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let half_px = params.texel_size * (0.5 + params.offset);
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
    texel_size: vec2<f32>,
    offset: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> params: KawaseUniform;
@group(1) @binding(0) var src_tex: texture_2d<f32>;
@group(1) @binding(1) var src_sampler: sampler;

@fragment
fn fs_main(in: FullscreenOut) -> @location(0) vec4<f32> {
    let half_px = params.texel_size * (0.5 + params.offset);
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
    texel_size: [f32; 2],
    offset: f32,
    _pad: f32,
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
        let mut pyramid: Vec<Arc<PooledTexture>> = Vec::with_capacity(passes as usize);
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
            pyramid.push(tex);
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

        // Stage all downsample and upsample uniforms before encoding so one flush covers all passes.
        let mut down_offsets = Vec::with_capacity(pyramid.len());
        let mut src_dims = source_size;
        for level in &pyramid {
            let uniform = KawaseUniform {
                texel_size: [1.0 / src_dims.0 as f32, 1.0 / src_dims.1 as f32],
                offset,
                _pad: 0.0,
            };
            down_offsets.push(fullscreen.push_uniform(&uniform)?);
            src_dims = (level.desc.width.get(), level.desc.height.get());
        }

        let mut up_offsets = Vec::with_capacity(pyramid.len());
        for idx in (0..pyramid.len()).rev() {
            let level = &pyramid[idx];
            let uniform = KawaseUniform {
                texel_size: [
                    1.0 / level.desc.width.get() as f32,
                    1.0 / level.desc.height.get() as f32,
                ],
                offset,
                _pad: 0.0,
            };
            up_offsets.push(fullscreen.push_uniform(&uniform)?);
        }

        fullscreen.flush_uniforms(ctx);

        // Downsample chain: source_view -> pyramid[0] -> ... -> pyramid[n - 1].
        for (idx, level) in pyramid.iter().enumerate() {
            let input_view = if idx == 0 {
                source_view
            } else {
                &pyramid[idx - 1].view
            };
            let tex_bg =
                fullscreen.create_texture_bind_group(ctx, input_view, SamplerKey::LINEAR_CLAMP);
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

        // Upsample chain: pyramid[n - 1] -> ... -> pyramid[0] -> target_view.
        for (step, idx) in (0..pyramid.len()).rev().enumerate() {
            let input_view = &pyramid[idx].view;
            let dst_view = if idx == 0 {
                target_view
            } else {
                &pyramid[idx - 1].view
            };
            let tex_bg =
                fullscreen.create_texture_bind_group(ctx, input_view, SamplerKey::LINEAR_CLAMP);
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
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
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
    use mani_gpu::GpuConfig;

    #[test]
    fn kawase_shaders_validate_via_shader_registry() {
        let mut shaders = ShaderRegistry::new();
        let blur = KawaseBlur::new(&mut shaders).unwrap();
        let down = shaders.compile(blur.down_shader_id(), &[]).unwrap();
        let up = shaders.compile(blur.up_shader_id(), &[]).unwrap();
        assert_eq!(down.reflection.entry_points.len(), 2);
        assert_eq!(up.reflection.entry_points.len(), 2);
    }

    #[test]
    fn kawase_apply_multi_pass_validates_dynamic_offsets_on_gpu() {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };
        let mut shaders = ShaderRegistry::new();
        let blur = KawaseBlur::new(&mut shaders).unwrap();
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
        )
        .unwrap();
        ctx.queue().submit(std::iter::once(encoder.finish()));
        ctx.device().poll(wgpu::Maintain::Wait);
    }
}
