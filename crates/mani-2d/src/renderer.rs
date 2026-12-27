use std::fmt;

use mani_gpu::GpuContext;
use rustc_hash::FxHashMap;
use wgpu::util::TextureBlitter;

use crate::error::Error2D;

struct IntermediateTarget {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

/// GPU 2D vector renderer wrapping [`vello::Renderer`].
///
/// Vello compute shaders require an `Rgba8Unorm` texture with `STORAGE_BINDING`.
/// [`Renderer2D::render_to_view`] manages an intermediate storage texture and blits
/// to arbitrary target formats such as `Bgra8UnormSrgb` swapchain views.
pub struct Renderer2D {
    inner: vello::Renderer,
    intermediate: Option<IntermediateTarget>,
    blitters: FxHashMap<wgpu::TextureFormat, TextureBlitter>,
}

impl fmt::Debug for Renderer2D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let size = self.intermediate.as_ref().map(|t| (t.width, t.height));
        f.debug_struct("Renderer2D")
            .field("intermediate_size", &size)
            .field("cached_blitter_formats", &self.blitters.len())
            .finish_non_exhaustive()
    }
}

impl Renderer2D {
    /// Creates a new 2D renderer on `ctx` with explicit Vello options.
    pub fn new(ctx: &GpuContext, options: vello::RendererOptions) -> Result<Self, Error2D> {
        let inner = vello::Renderer::new(ctx.device(), options)?;
        Ok(Self {
            inner,
            intermediate: None,
            blitters: FxHashMap::default(),
        })
    }

    /// Creates a new 2D renderer on `ctx` with default Vello options.
    pub fn with_default_options(ctx: &GpuContext) -> Result<Self, Error2D> {
        Self::new(ctx, vello::RendererOptions::default())
    }

    /// Renders `scene` directly into an `Rgba8Unorm` texture view with `STORAGE_BINDING`.
    pub fn render_to_storage_texture(
        &mut self,
        ctx: &GpuContext,
        scene: &vello::Scene,
        target_view: &wgpu::TextureView,
        params: &vello::RenderParams,
    ) -> Result<(), Error2D> {
        validate_dimensions(params.width, params.height)?;
        self.inner
            .render_to_texture(ctx.device(), ctx.queue(), scene, target_view, params)?;
        Ok(())
    }

    /// Renders `scene` into `target_view` of any `RENDER_ATTACHMENT` format and submits the blit.
    pub fn render_to_view(
        &mut self,
        ctx: &GpuContext,
        scene: &vello::Scene,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        params: &vello::RenderParams,
    ) -> Result<(), Error2D> {
        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mani_2d_vello_blit_encoder"),
            });
        self.render_to_view_in_encoder(
            ctx,
            &mut encoder,
            scene,
            target_view,
            target_format,
            params,
        )?;
        ctx.queue().submit(std::iter::once(encoder.finish()));
        Ok(())
    }

    /// Renders `scene` to the internal storage texture and records the blit onto `encoder`.
    pub fn render_to_view_in_encoder(
        &mut self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        scene: &vello::Scene,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        params: &vello::RenderParams,
    ) -> Result<(), Error2D> {
        validate_dimensions(params.width, params.height)?;

        let device = ctx.device();
        let queue = ctx.queue();
        let needs_alloc = self
            .intermediate
            .as_ref()
            .is_none_or(|t| t.width != params.width || t.height != params.height);
        if needs_alloc {
            self.intermediate = Some(create_intermediate_target(
                device,
                params.width,
                params.height,
            ));
        }

        if let Some(target) = self.intermediate.as_ref() {
            self.inner
                .render_to_texture(device, queue, scene, &target.view, params)?;
            let blitter = self
                .blitters
                .entry(target_format)
                .or_insert_with(|| TextureBlitter::new(device, target_format));
            blitter.copy(device, encoder, &target.view, target_view);
        }
        Ok(())
    }

    /// Registers an external `Rgba8Unorm` texture (`COPY_SRC`) so it can be drawn in a [`vello::Scene`].
    pub fn register_texture(&mut self, texture: wgpu::Texture) -> peniko::ImageData {
        self.inner.register_texture(texture)
    }

    /// Unregisters a texture previously registered with [`Self::register_texture`].
    pub fn unregister_texture(&mut self, handle: peniko::ImageData) {
        self.inner.unregister_texture(handle);
    }

    /// Marks an override texture dirty so Vello re-copies it into the image atlas on the next render.
    pub fn mark_override_image_dirty(&mut self, image: &peniko::ImageData) {
        self.inner.mark_override_image_dirty(image);
    }

    /// Returns a shared reference to the underlying [`vello::Renderer`].
    #[inline]
    pub fn inner(&self) -> &vello::Renderer {
        &self.inner
    }

    /// Returns a mutable reference to the underlying [`vello::Renderer`].
    #[inline]
    pub fn inner_mut(&mut self) -> &mut vello::Renderer {
        &mut self.inner
    }
}

fn validate_dimensions(width: u32, height: u32) -> Result<(), Error2D> {
    if width == 0 || height == 0 {
        return Err(Error2D::InvalidDimensions { width, height });
    }
    Ok(())
}

fn create_intermediate_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> IntermediateTarget {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mani_2d_vello_intermediate"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    IntermediateTarget {
        _texture: texture,
        view,
        width,
        height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mani_gpu::GpuConfig;
    use vello::kurbo::{Affine, Circle};

    #[test]
    fn render_to_view_rejects_zero_dimensions_and_renders_to_bgra8_srgb()
    -> Result<(), Box<dyn std::error::Error>> {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return Ok(());
        };
        let mut renderer = Renderer2D::new(
            &ctx,
            vello::RendererOptions {
                antialiasing_support: vello::AaSupport::area_only(),
                ..Default::default()
            },
        )?;

        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let target = ctx.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("mani_2d_test_target"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());

        let mut scene = vello::Scene::new();
        scene.fill(
            peniko::Fill::NonZero,
            Affine::IDENTITY,
            peniko::Color::from_rgb8(240, 100, 120),
            None,
            &Circle::new((32.0, 32.0), 20.0),
        );

        let zero_params = vello::RenderParams {
            base_color: peniko::Color::BLACK,
            width: 0,
            height: 64,
            antialiasing_method: vello::AaConfig::Area,
        };
        assert!(matches!(
            renderer.render_to_view(&ctx, &scene, &view, format, &zero_params),
            Err(Error2D::InvalidDimensions {
                width: 0,
                height: 64
            })
        ));

        let params = vello::RenderParams {
            base_color: peniko::Color::BLACK,
            width: 64,
            height: 64,
            antialiasing_method: vello::AaConfig::Area,
        };
        renderer.render_to_view(&ctx, &scene, &view, format, &params)?;
        let _ = ctx.device().poll(wgpu::PollType::wait_indefinitely());
        Ok(())
    }
}
