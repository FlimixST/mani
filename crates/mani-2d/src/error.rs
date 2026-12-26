use thiserror::Error;

/// Error type for 2D rendering, atlases, text shaping, SVG rasterization, and filters.
#[derive(Debug, Error)]
pub enum Error2D {
    #[error("gpu error: {0}")]
    Gpu(#[from] mani_gpu::GpuError),

    #[error("shader error: {0}")]
    Shader(#[from] mani_shader::ShaderError),

    #[error("invalid dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },

    #[error("atlas full for allocation {width}x{height}")]
    AtlasFull { width: u32, height: u32 },

    #[error("atlas pixel buffer length mismatch: expected {expected}, got {actual}")]
    AtlasPixelLengthMismatch { expected: usize, actual: usize },

    #[error("svg parse failed: {0}")]
    SvgParse(String),

    #[error("svg rasterization failed")]
    SvgRenderFailed,

    #[error("clip stack underflow")]
    InvalidClipPop,

    #[error("invalid uniform byte size: expected at least {expected_min}, got {actual}")]
    InvalidUniformBytes { expected_min: usize, actual: usize },

    #[error("shader not found in registry: {shader_id}")]
    MissingShader { shader_id: u64 },

    #[error("invalid blur pass count: {0}")]
    InvalidBlurPasses(u32),
}
