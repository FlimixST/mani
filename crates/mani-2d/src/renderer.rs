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
    scratch_scene: vello::Scene,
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
            scratch_scene: vello::Scene::new(),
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
        self.render_scene_preserving_atlas(ctx.device(), ctx.queue(), scene, target_view, params)?;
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

        let target_view_opt = self.intermediate.as_ref().map(|t| t.view.clone());
        if let Some(intermediate_view) = target_view_opt {
            self.render_scene_preserving_atlas(device, queue, scene, &intermediate_view, params)?;
            let blitter = self
                .blitters
                .entry(target_format)
                .or_insert_with(|| TextureBlitter::new(device, target_format));
            blitter.copy(device, encoder, &intermediate_view, target_view);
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

    /// Works around a vello 0.10 bug where a scene with no resource patches makes
    /// `Resolver::resolve` return a 0x0 `Images`, freeing the GPU image atlas while
    /// leaving previously uploaded images marked clean (so they render blank later).
    fn render_scene_preserving_atlas(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &vello::Scene,
        target_view: &wgpu::TextureView,
        params: &vello::RenderParams,
    ) -> Result<(), Error2D> {
        if !scene.encoding().resources.patches.is_empty() {
            self.inner
                .render_to_texture(device, queue, scene, target_view, params)?;
            return Ok(());
        }

        self.scratch_scene.reset();
        self.scratch_scene.append(scene, None);
        let noop_gradient = peniko::Gradient::new_linear((0.0, 0.0), (1.0, 0.0)).with_stops([
            (0.0, peniko::Color::from_rgba8(0, 0, 0, 0)),
            (1.0, peniko::Color::from_rgba8(255, 255, 255, 0)),
        ]);
        self.scratch_scene.fill(
            peniko::Fill::NonZero,
            vello::kurbo::Affine::IDENTITY,
            &noop_gradient,
            None,
            &vello::kurbo::Rect::new(-2.0, -2.0, -1.0, -1.0),
        );
        assert!(!self.scratch_scene.encoding().resources.patches.is_empty());
        self.inner
            .render_to_texture(device, queue, &self.scratch_scene, target_view, params)?;
        Ok(())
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

    #[test]
    fn cached_image_survives_solid_only_scene_render() -> Result<(), Box<dyn std::error::Error>> {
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

        let size = 16u32;
        let target = ctx.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("mani_2d_atlas_persist_target"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let params = vello::RenderParams {
            base_color: peniko::Color::TRANSPARENT,
            width: size,
            height: size,
            antialiasing_method: vello::AaConfig::Area,
        };

        let red_pixels = [255u8, 0, 0, 255].repeat((size * size) as usize);
        let image = peniko::ImageData {
            data: peniko::Blob::new(std::sync::Arc::new(red_pixels)),
            format: peniko::ImageFormat::Rgba8,
            alpha_type: peniko::ImageAlphaType::Alpha,
            width: size,
            height: size,
        };

        let mut img_scene = vello::Scene::new();
        img_scene.draw_image(&peniko::ImageBrush::new(image.clone()), Affine::IDENTITY);
        renderer.render_to_storage_texture(&ctx, &img_scene, &view, &params)?;

        let solid_scene = vello::Scene::new();
        renderer.render_to_storage_texture(&ctx, &solid_scene, &view, &params)?;

        let mut img_scene_again = vello::Scene::new();
        img_scene_again.draw_image(&peniko::ImageBrush::new(image), Affine::IDENTITY);
        renderer.render_to_storage_texture(&ctx, &img_scene_again, &view, &params)?;

        let padded_row = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let staging = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani_2d_atlas_persist_readback"),
            size: u64::from(padded_row) * u64::from(size),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
        ctx.queue().submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = ctx.device().poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;
        let mapped = slice.get_mapped_range();
        let center_offset = (8 * padded_row + 8 * 4) as usize;
        let pixel = &mapped[center_offset..center_offset + 4];
        assert!(
            pixel[0] >= 240 && pixel[1] <= 15 && pixel[2] <= 15 && pixel[3] >= 240,
            "expected cached image to stay red after empty/solid-only render, got {pixel:?}"
        );
        Ok(())
    }
}
