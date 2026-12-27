use std::num::NonZeroU32;

use crate::device::GpuContext;
use crate::error::{GpuError, SurfaceAcquireError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceConfig {
    pub width: NonZeroU32,
    pub height: NonZeroU32,
    pub present_mode: wgpu::PresentMode,
    pub alpha_mode: wgpu::CompositeAlphaMode,
    pub srgb: bool,
}

impl SurfaceConfig {
    pub fn new(width: u32, height: u32) -> Result<Self, GpuError> {
        let width = NonZeroU32::new(width).ok_or(GpuError::InvalidDimensions { width, height })?;
        let height = NonZeroU32::new(height).ok_or(GpuError::InvalidDimensions {
            width: width.get(),
            height,
        })?;
        Ok(Self {
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            srgb: true,
        })
    }
}

/// Acquired swapchain frame with suboptimal status metadata.
#[derive(Debug)]
pub struct SurfaceFrame {
    texture: wgpu::SurfaceTexture,
    suboptimal: bool,
}

impl SurfaceFrame {
    #[inline]
    pub const fn is_suboptimal(&self) -> bool {
        self.suboptimal
    }

    #[inline]
    pub const fn texture(&self) -> &wgpu::SurfaceTexture {
        &self.texture
    }

    #[inline]
    pub fn into_inner(self) -> wgpu::SurfaceTexture {
        self.texture
    }

    #[inline]
    pub fn present(self) {
        self.texture.present();
    }
}

/// Safe wrapper over a `wgpu::Surface<'window>` that negotiates formats, present modes,
/// and alpha modes without panicking or stalling the GPU on resize.
#[derive(Debug)]
pub struct SurfaceTarget<'window> {
    surface: wgpu::Surface<'window>,
    config: wgpu::SurfaceConfiguration,
    supported_present_modes: Vec<wgpu::PresentMode>,
    supported_alpha_modes: Vec<wgpu::CompositeAlphaMode>,
}

impl<'window> SurfaceTarget<'window> {
    pub fn new(
        ctx: &GpuContext,
        target: impl Into<wgpu::SurfaceTarget<'window>>,
        desired: SurfaceConfig,
    ) -> Result<Self, GpuError> {
        let surface = ctx.instance().create_surface(target)?;
        Self::from_surface(ctx, surface, desired)
    }

    pub fn from_surface(
        ctx: &GpuContext,
        surface: wgpu::Surface<'window>,
        desired: SurfaceConfig,
    ) -> Result<Self, GpuError> {
        let caps = surface.get_capabilities(ctx.adapter());
        let format =
            pick_format(&caps.formats, desired.srgb).ok_or(GpuError::SurfaceUnsupported)?;
        let present_mode = pick_present_mode(&caps.present_modes, desired.present_mode);
        let alpha_mode = pick_alpha_mode(&caps.alpha_modes, desired.alpha_mode);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: desired.width.get(),
            height: desired.height.get(),
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(ctx.device(), &config);

        Ok(Self {
            surface,
            config,
            supported_present_modes: caps.present_modes,
            supported_alpha_modes: caps.alpha_modes,
        })
    }

    #[inline]
    pub fn format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    #[inline]
    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    #[inline]
    pub fn alpha_mode(&self) -> wgpu::CompositeAlphaMode {
        self.config.alpha_mode
    }

    #[inline]
    pub fn present_mode(&self) -> wgpu::PresentMode {
        self.config.present_mode
    }

    pub fn resize(&mut self, ctx: &GpuContext, width: u32, height: u32) -> Result<(), GpuError> {
        let width = NonZeroU32::new(width).ok_or(GpuError::InvalidDimensions { width, height })?;
        let height = NonZeroU32::new(height).ok_or(GpuError::InvalidDimensions {
            width: width.get(),
            height,
        })?;
        if self.config.width == width.get() && self.config.height == height.get() {
            return Ok(());
        }
        self.config.width = width.get();
        self.config.height = height.get();
        self.surface.configure(ctx.device(), &self.config);
        Ok(())
    }

    pub fn set_present_mode(&mut self, ctx: &GpuContext, desired: wgpu::PresentMode) {
        let mode = pick_present_mode(&self.supported_present_modes, desired);
        if self.config.present_mode != mode {
            self.config.present_mode = mode;
            self.surface.configure(ctx.device(), &self.config);
        }
    }

    pub fn set_alpha_mode(&mut self, ctx: &GpuContext, desired: wgpu::CompositeAlphaMode) {
        let mode = pick_alpha_mode(&self.supported_alpha_modes, desired);
        if self.config.alpha_mode != mode {
            self.config.alpha_mode = mode;
            self.surface.configure(ctx.device(), &self.config);
        }
    }

    /// Reconfigures the surface with its current configuration (for example, after a suboptimal frame).
    pub fn reconfigure(&self, ctx: &GpuContext) {
        self.surface.configure(ctx.device(), &self.config);
    }

    /// Acquires the next frame, automatically reconfiguring once on `Outdated`/`Lost`.
    pub fn acquire(&self, ctx: &GpuContext) -> Result<wgpu::SurfaceTexture, GpuError> {
        self.acquire_frame(ctx).map(SurfaceFrame::into_inner)
    }

    /// Acquires the next frame wrapped in [`SurfaceFrame`] with suboptimal status inspection.
    pub fn acquire_frame(&self, ctx: &GpuContext) -> Result<SurfaceFrame, GpuError> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture) => Ok(SurfaceFrame {
                texture,
                suboptimal: false,
            }),
            wgpu::CurrentSurfaceTexture::Suboptimal(texture) => Ok(SurfaceFrame {
                texture,
                suboptimal: true,
            }),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(ctx.device(), &self.config);
                match self.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(texture) => Ok(SurfaceFrame {
                        texture,
                        suboptimal: false,
                    }),
                    wgpu::CurrentSurfaceTexture::Suboptimal(texture) => Ok(SurfaceFrame {
                        texture,
                        suboptimal: true,
                    }),
                    wgpu::CurrentSurfaceTexture::Timeout => {
                        Err(GpuError::SurfaceAcquire(SurfaceAcquireError::Timeout))
                    }
                    wgpu::CurrentSurfaceTexture::Occluded => {
                        Err(GpuError::SurfaceAcquire(SurfaceAcquireError::Occluded))
                    }
                    wgpu::CurrentSurfaceTexture::Outdated => {
                        Err(GpuError::SurfaceAcquire(SurfaceAcquireError::Outdated))
                    }
                    wgpu::CurrentSurfaceTexture::Lost => {
                        Err(GpuError::SurfaceAcquire(SurfaceAcquireError::Lost))
                    }
                    wgpu::CurrentSurfaceTexture::Validation => {
                        Err(GpuError::SurfaceAcquire(SurfaceAcquireError::Validation))
                    }
                }
            }
            wgpu::CurrentSurfaceTexture::Timeout => {
                Err(GpuError::SurfaceAcquire(SurfaceAcquireError::Timeout))
            }
            wgpu::CurrentSurfaceTexture::Occluded => {
                Err(GpuError::SurfaceAcquire(SurfaceAcquireError::Occluded))
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                Err(GpuError::SurfaceAcquire(SurfaceAcquireError::Validation))
            }
        }
    }
}

fn pick_format(formats: &[wgpu::TextureFormat], prefer_srgb: bool) -> Option<wgpu::TextureFormat> {
    if prefer_srgb {
        if let Some(&fmt) = formats.iter().find(|f| f.is_srgb()) {
            return Some(fmt);
        }
    } else if let Some(&fmt) = formats.iter().find(|f| !f.is_srgb()) {
        return Some(fmt);
    }
    formats.first().copied()
}

fn pick_present_mode(
    supported: &[wgpu::PresentMode],
    desired: wgpu::PresentMode,
) -> wgpu::PresentMode {
    let fallbacks: &[wgpu::PresentMode] = match desired {
        wgpu::PresentMode::Mailbox => &[
            wgpu::PresentMode::Mailbox,
            wgpu::PresentMode::FifoRelaxed,
            wgpu::PresentMode::Fifo,
        ],
        wgpu::PresentMode::Immediate => &[
            wgpu::PresentMode::Immediate,
            wgpu::PresentMode::Mailbox,
            wgpu::PresentMode::FifoRelaxed,
            wgpu::PresentMode::Fifo,
        ],
        wgpu::PresentMode::FifoRelaxed => {
            &[wgpu::PresentMode::FifoRelaxed, wgpu::PresentMode::Fifo]
        }
        other => {
            if supported.contains(&other) {
                return other;
            }
            &[wgpu::PresentMode::Fifo]
        }
    };
    for &candidate in fallbacks {
        if supported.contains(&candidate) {
            return candidate;
        }
    }
    supported
        .first()
        .copied()
        .unwrap_or(wgpu::PresentMode::Fifo)
}

fn pick_alpha_mode(
    supported: &[wgpu::CompositeAlphaMode],
    desired: wgpu::CompositeAlphaMode,
) -> wgpu::CompositeAlphaMode {
    if desired != wgpu::CompositeAlphaMode::Auto && supported.contains(&desired) {
        return desired;
    }
    supported
        .first()
        .copied()
        .unwrap_or(wgpu::CompositeAlphaMode::Opaque)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_present_mode_follows_fallback_chains() {
        assert_eq!(
            pick_present_mode(
                &[wgpu::PresentMode::Fifo, wgpu::PresentMode::FifoRelaxed],
                wgpu::PresentMode::Mailbox
            ),
            wgpu::PresentMode::FifoRelaxed
        );
        assert_eq!(
            pick_present_mode(
                &[wgpu::PresentMode::Fifo, wgpu::PresentMode::Mailbox],
                wgpu::PresentMode::Immediate
            ),
            wgpu::PresentMode::Mailbox
        );
        assert_eq!(
            pick_present_mode(&[wgpu::PresentMode::Fifo], wgpu::PresentMode::Immediate),
            wgpu::PresentMode::Fifo
        );
    }
}
