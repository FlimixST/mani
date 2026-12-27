use mani_gpu::GpuError;
use thiserror::Error;

/// Errors returned by 3D renderer initialization and configuration.
#[derive(Debug, Error)]
pub enum RenderError {
    #[error("render target dimensions must be non-zero, got {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },

    #[error("shader template name must not be empty")]
    EmptyShaderTemplateName,

    #[error(transparent)]
    Gpu(#[from] GpuError),

    #[error(transparent)]
    Myth(#[from] myth_core::Error),
}
