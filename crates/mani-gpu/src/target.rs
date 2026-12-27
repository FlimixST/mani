use std::num::NonZeroU32;

use mani_core::Version;

use crate::device::GpuContext;
use crate::error::GpuError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum MsaaSamples {
    #[default]
    Off = 1,
    X4 = 4,
}

impl MsaaSamples {
    #[inline]
    pub const fn count(self) -> u32 {
        self as u32
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RenderTargetDesc {
    pub width: NonZeroU32,
    pub height: NonZeroU32,
    pub format: wgpu::TextureFormat,
    pub msaa: MsaaSamples,
    pub with_depth: bool,
}

/// Offscreen color (+ optional MSAA and depth) render target with versioned resize tracking.
#[derive(Debug)]
pub struct RenderTarget {
    desc: RenderTargetDesc,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    msaa_tex: Option<wgpu::Texture>,
    msaa_view: Option<wgpu::TextureView>,
    depth_tex: Option<wgpu::Texture>,
    depth_view: Option<wgpu::TextureView>,
    version: Version,
}

impl RenderTarget {
    pub fn new(ctx: &GpuContext, desc: RenderTargetDesc) -> Self {
        let (color_tex, color_view, msaa_tex, msaa_view, depth_tex, depth_view) =
            allocate_attachments(ctx.device(), desc);
        Self {
            desc,
            color_tex,
            color_view,
            msaa_tex,
            msaa_view,
            depth_tex,
            depth_view,
            version: Version::INITIAL.next(),
        }
    }

    pub fn resize(&mut self, ctx: &GpuContext, width: u32, height: u32) -> Result<bool, GpuError> {
        let width = NonZeroU32::new(width).ok_or(GpuError::InvalidDimensions { width, height })?;
        let height = NonZeroU32::new(height).ok_or(GpuError::InvalidDimensions {
            width: width.get(),
            height,
        })?;
        if self.desc.width == width && self.desc.height == height {
            return Ok(false);
        }
        self.desc.width = width;
        self.desc.height = height;
        self.rebuild(ctx);
        Ok(true)
    }

    pub fn set_msaa(&mut self, ctx: &GpuContext, msaa: MsaaSamples) -> bool {
        if self.desc.msaa == msaa {
            return false;
        }
        self.desc.msaa = msaa;
        let (msaa_tex, msaa_view, depth_tex, depth_view) =
            allocate_msaa_and_depth(ctx.device(), self.desc);
        self.msaa_tex = msaa_tex;
        self.msaa_view = msaa_view;
        self.depth_tex = depth_tex;
        self.depth_view = depth_view;
        self.version = self.version.next();
        true
    }

    fn rebuild(&mut self, ctx: &GpuContext) {
        let (color_tex, color_view, msaa_tex, msaa_view, depth_tex, depth_view) =
            allocate_attachments(ctx.device(), self.desc);
        self.color_tex = color_tex;
        self.color_view = color_view;
        self.msaa_tex = msaa_tex;
        self.msaa_view = msaa_view;
        self.depth_tex = depth_tex;
        self.depth_view = depth_view;
        self.version = self.version.next();
    }

    #[inline]
    pub const fn desc(&self) -> RenderTargetDesc {
        self.desc
    }

    #[inline]
    pub const fn version(&self) -> Version {
        self.version
    }

    /// Resolved single-sample color view suitable for sampling in subsequent passes.
    #[inline]
    pub fn color_view(&self) -> &wgpu::TextureView {
        &self.color_view
    }

    #[inline]
    pub fn color_texture(&self) -> &wgpu::Texture {
        &self.color_tex
    }

    /// Attachment view to render into (MSAA texture when enabled, else resolved color view).
    #[inline]
    pub fn render_view(&self) -> &wgpu::TextureView {
        self.msaa_view.as_ref().unwrap_or(&self.color_view)
    }

    /// Resolve target when MSAA is active.
    #[inline]
    pub fn resolve_target(&self) -> Option<&wgpu::TextureView> {
        self.msaa_view.as_ref().map(|_| &self.color_view)
    }

    #[inline]
    pub fn depth_view(&self) -> Option<&wgpu::TextureView> {
        self.depth_view.as_ref()
    }
}

fn allocate_attachments(
    device: &wgpu::Device,
    desc: RenderTargetDesc,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    Option<wgpu::Texture>,
    Option<wgpu::TextureView>,
    Option<wgpu::Texture>,
    Option<wgpu::TextureView>,
) {
    let size = wgpu::Extent3d {
        width: desc.width.get(),
        height: desc.height.get(),
        depth_or_array_layers: 1,
    };

    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mani_rt_color"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: desc.format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let (msaa_tex, msaa_view, depth_tex, depth_view) = allocate_msaa_and_depth(device, desc);

    (
        color_tex, color_view, msaa_tex, msaa_view, depth_tex, depth_view,
    )
}

fn allocate_msaa_and_depth(
    device: &wgpu::Device,
    desc: RenderTargetDesc,
) -> (
    Option<wgpu::Texture>,
    Option<wgpu::TextureView>,
    Option<wgpu::Texture>,
    Option<wgpu::TextureView>,
) {
    let size = wgpu::Extent3d {
        width: desc.width.get(),
        height: desc.height.get(),
        depth_or_array_layers: 1,
    };

    let (msaa_tex, msaa_view) = if desc.msaa.count() > 1 {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani_rt_msaa"),
            size,
            mip_level_count: 1,
            sample_count: desc.msaa.count(),
            dimension: wgpu::TextureDimension::D2,
            format: desc.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (Some(tex), Some(view))
    } else {
        (None, None)
    };

    let (depth_tex, depth_view) = if desc.with_depth {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani_rt_depth"),
            size,
            mip_level_count: 1,
            sample_count: desc.msaa.count(),
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (Some(tex), Some(view))
    } else {
        (None, None)
    };

    (msaa_tex, msaa_view, depth_tex, depth_view)
}
