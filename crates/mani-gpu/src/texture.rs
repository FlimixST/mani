use std::sync::atomic::{AtomicU64, Ordering};

use mani_core::image::downsample_rgba;
use mani_core::{ColorSpace, ImageData};

use crate::device::GpuContext;
use crate::error::GpuError;

static NEXT_TEXTURE_ID: AtomicU64 = AtomicU64::new(1);

/// Monotonic texture identifier used as a safe cache key (never a raw pointer address).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureId(u64);

impl TextureId {
    pub fn next() -> Self {
        Self(NEXT_TEXTURE_ID.fetch_add(1, Ordering::Relaxed))
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SamplerKey {
    pub address_u: wgpu::AddressMode,
    pub address_v: wgpu::AddressMode,
    pub address_w: wgpu::AddressMode,
    pub mag_filter: wgpu::FilterMode,
    pub min_filter: wgpu::FilterMode,
    pub mipmap_filter: wgpu::MipmapFilterMode,
    pub compare: Option<wgpu::CompareFunction>,
}

impl SamplerKey {
    pub const LINEAR_CLAMP: Self = Self {
        address_u: wgpu::AddressMode::ClampToEdge,
        address_v: wgpu::AddressMode::ClampToEdge,
        address_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        compare: None,
    };

    pub const LINEAR_REPEAT: Self = Self {
        address_u: wgpu::AddressMode::Repeat,
        address_v: wgpu::AddressMode::Repeat,
        address_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        compare: None,
    };

    pub const NEAREST_CLAMP: Self = Self {
        address_u: wgpu::AddressMode::ClampToEdge,
        address_v: wgpu::AddressMode::ClampToEdge,
        address_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        compare: None,
    };

    pub const SHADOW_COMPARE: Self = Self {
        address_u: wgpu::AddressMode::ClampToEdge,
        address_v: wgpu::AddressMode::ClampToEdge,
        address_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        compare: Some(wgpu::CompareFunction::LessEqual),
    };
}

/// GPU 2D texture owned by `mani` or wrapping an externally managed view (such as DMA-BUF).
#[derive(Debug)]
pub struct GpuTexture {
    id: TextureId,
    _texture: Option<wgpu::Texture>,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
}

impl GpuTexture {
    pub fn from_image(
        ctx: &GpuContext,
        image: &ImageData,
        color_space: ColorSpace,
        generate_mips: bool,
        label: Option<&str>,
    ) -> Result<Self, GpuError> {
        let format = match color_space {
            ColorSpace::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            ColorSpace::Linear => wgpu::TextureFormat::Rgba8Unorm,
        };
        let mip_count = if generate_mips {
            image.width.max(image.height).ilog2() + 1
        } else {
            1
        };

        let texture = ctx.device().create_texture(&wgpu::TextureDescriptor {
            label,
            size: wgpu::Extent3d {
                width: image.width,
                height: image.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        write_mip_level(ctx.queue(), &texture, 0, image);
        if generate_mips && mip_count > 1 {
            let mut current = downsample_rgba(image, color_space)?;
            write_mip_level(ctx.queue(), &texture, 1, &current);
            for mip in 2..mip_count {
                current = downsample_rgba(&current, color_space)?;
                write_mip_level(ctx.queue(), &texture, mip, &current);
            }
        }

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Self {
            id: TextureId::next(),
            _texture: Some(texture),
            view,
            width: image.width,
            height: image.height,
            format,
        })
    }

    pub fn solid_1x1(
        ctx: &GpuContext,
        rgba: [u8; 4],
        color_space: ColorSpace,
        label: Option<&str>,
    ) -> Result<Self, GpuError> {
        let img = ImageData::from_rgba(1, 1, rgba.to_vec())?;
        Self::from_image(ctx, &img, color_space, false, label)
    }

    /// Wraps an owned `wgpu::Texture` and creates its default view.
    pub fn from_texture(texture: wgpu::Texture) -> Self {
        let size = texture.size();
        let format = texture.format();
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            id: TextureId::next(),
            _texture: Some(texture),
            view,
            width: size.width,
            height: size.height,
            format,
        }
    }

    /// Wraps an externally owned texture view (for example, a Linux DMA-BUF / PipeWire import).
    pub fn from_external_view(
        view: wgpu::TextureView,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        Self {
            id: TextureId::next(),
            _texture: None,
            view,
            width,
            height,
            format,
        }
    }

    #[inline]
    pub const fn id(&self) -> TextureId {
        self.id
    }

    #[inline]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Returns the underlying owned texture, or `None` for externally wrapped views.
    #[inline]
    pub fn raw_texture(&self) -> Option<&wgpu::Texture> {
        self._texture.as_ref()
    }

    #[inline]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[inline]
    pub const fn format(&self) -> wgpu::TextureFormat {
        self.format
    }
}

fn write_mip_level(queue: &wgpu::Queue, texture: &wgpu::Texture, mip_level: u32, img: &ImageData) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &img.rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(img.width * 4),
            rows_per_image: Some(img.height),
        },
        wgpu::Extent3d {
            width: img.width,
            height: img.height,
            depth_or_array_layers: 1,
        },
    );
}
