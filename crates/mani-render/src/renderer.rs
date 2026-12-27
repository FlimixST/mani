use std::fmt;

use mani_gpu::GpuContext;
use myth_render::{Renderer, RendererInitConfig, RendererSettings};
use myth_resources::ShaderTemplateMode;

use crate::error::RenderError;

/// Headless 3D renderer backed by `myth_render::Renderer` sharing `mani-gpu`'s device and queue.
pub struct Renderer3D {
    inner: Renderer,
}

impl fmt::Debug for Renderer3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Renderer3D")
            .field("size", &self.inner.size())
            .field("render_path", self.inner.render_path())
            .finish()
    }
}

impl Renderer3D {
    /// Creates a headless 3D renderer sharing `ctx`'s `wgpu::Device` and `wgpu::Queue`.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::InvalidDimensions`] if `width` or `height` is zero, or
    /// [`RenderError::Myth`] if `myth_render` rejects the target size or device features.
    pub fn from_gpu_context(
        ctx: &GpuContext,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        settings: RendererSettings,
    ) -> Result<Self, RenderError> {
        Self::from_gpu_context_with_init_config(
            ctx,
            width,
            height,
            format,
            RendererInitConfig::default(),
            settings,
        )
    }

    /// Creates a headless 3D renderer with an explicit [`RendererInitConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::InvalidDimensions`] if `width` or `height` is zero, or
    /// [`RenderError::Myth`] if `myth_render` rejects the target size or device features.
    pub fn from_gpu_context_with_init_config(
        ctx: &GpuContext,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        init_config: RendererInitConfig,
        settings: RendererSettings,
    ) -> Result<Self, RenderError> {
        validate_dimensions(width, height)?;
        let inner = Renderer::new_external(
            ctx.device().clone(),
            ctx.queue().clone(),
            Some(ctx.adapter().get_info()),
            (width, height),
            format,
            init_config,
            settings,
        )?;
        Ok(Self { inner })
    }

    /// Returns the headless color target texture created for this renderer.
    #[must_use]
    pub fn headless_texture(&self) -> Option<&wgpu::Texture> {
        self.inner.headless_texture()
    }

    /// Returns the current render target dimensions in pixels.
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        self.inner.size()
    }

    /// Resizes the headless render target and invalidates stale bind groups.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::InvalidDimensions`] if `width` or `height` is zero.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), RenderError> {
        validate_dimensions(width, height)?;
        self.inner.resize(width, height);
        Ok(())
    }

    /// Registers a custom WGSL shader template with an explicit interpretation mode.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::EmptyShaderTemplateName`] if `name` is empty.
    pub fn register_shader_template_with_mode(
        &mut self,
        name: &str,
        source: &str,
        mode: ShaderTemplateMode,
    ) -> Result<(), RenderError> {
        if name.is_empty() {
            return Err(RenderError::EmptyShaderTemplateName);
        }
        self.inner
            .register_shader_template_with_mode(name, source, mode);
        Ok(())
    }

    /// Removes a previously registered custom WGSL shader template override.
    pub fn unregister_shader_template(&mut self, name: &str) -> bool {
        self.inner.unregister_shader_template(name)
    }

    /// Replaces the dynamic runtime rendering settings.
    pub fn update_settings(&mut self, settings: RendererSettings) {
        self.inner.update_settings(settings);
    }

    /// Returns the active runtime rendering settings.
    #[must_use]
    pub fn settings(&self) -> &RendererSettings {
        self.inner.settings()
    }

    /// Returns a shared reference to the underlying `myth_render::Renderer`.
    #[must_use]
    pub fn inner(&self) -> &Renderer {
        &self.inner
    }

    /// Returns a mutable reference to the underlying `myth_render::Renderer`.
    #[must_use]
    pub fn inner_mut(&mut self) -> &mut Renderer {
        &mut self.inner
    }
}

fn validate_dimensions(width: u32, height: u32) -> Result<(), RenderError> {
    if width == 0 || height == 0 {
        return Err(RenderError::InvalidDimensions { width, height });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mani_gpu::GpuConfig;
    use myth_render::RenderPath;

    #[test]
    fn validate_dimensions_rejects_zero_axes() {
        for (width, height) in [(0, 64), (64, 0), (0, 0)] {
            let err = validate_dimensions(width, height);
            assert!(matches!(
                err,
                Err(RenderError::InvalidDimensions { width: w, height: h })
                if w == width && h == height
            ));
        }
        assert!(validate_dimensions(1, 1).is_ok());
    }

    #[test]
    fn headless_renderer_lifecycle_when_adapter_available() {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };

        let zero_err = Renderer3D::from_gpu_context(
            &ctx,
            0,
            64,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            RendererSettings::default(),
        );
        assert!(matches!(
            zero_err,
            Err(RenderError::InvalidDimensions {
                width: 0,
                height: 64
            })
        ));

        let settings = RendererSettings {
            path: RenderPath::BasicForward,
            ..RendererSettings::default()
        };
        let Ok(mut renderer) = Renderer3D::from_gpu_context(
            &ctx,
            64,
            32,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            settings,
        ) else {
            return;
        };

        assert_eq!(renderer.size(), (64, 32));
        let Some(tex) = renderer.headless_texture() else {
            panic!("headless renderer must own a headless target texture");
        };
        assert_eq!(tex.width(), 64);
        assert_eq!(tex.height(), 32);

        assert!(matches!(
            renderer.resize(0, 32),
            Err(RenderError::InvalidDimensions {
                width: 0,
                height: 32
            })
        ));
        assert_eq!(renderer.size(), (64, 32));

        assert!(renderer.resize(128, 96).is_ok());
        assert_eq!(renderer.size(), (128, 96));
        let Some(resized_tex) = renderer.headless_texture() else {
            panic!("headless target texture must exist after resize");
        };
        assert_eq!(resized_tex.width(), 128);
        assert_eq!(resized_tex.height(), 96);

        assert!(matches!(
            renderer.register_shader_template_with_mode(
                "",
                "// empty",
                ShaderTemplateMode::Template,
            ),
            Err(RenderError::EmptyShaderTemplateName)
        ));
        assert!(
            renderer
                .register_shader_template_with_mode(
                    "mani_test_shader",
                    "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
                    ShaderTemplateMode::Template,
                )
                .is_ok()
        );
        assert!(renderer.unregister_shader_template("mani_test_shader"));
        assert!(!renderer.unregister_shader_template("mani_test_shader"));
    }
}
