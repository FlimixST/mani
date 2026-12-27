use thiserror::Error;

/// Error type for 2D vector, text, SVG, blur, and filter operations.
#[derive(Debug, Error)]
pub enum Error2D {
    #[error("gpu error: {0}")]
    Gpu(#[from] mani_gpu::GpuError),

    #[error("shader error: {0}")]
    Shader(#[from] mani_shader::ShaderError),

    #[error("vello error: {0}")]
    Vello(#[from] vello::Error),

    #[error("svg error: {0}")]
    Svg(#[from] vello_svg::Error),

    #[error("invalid dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },

    #[error("shader not found in registry: {shader_id}")]
    MissingShader { shader_id: u64 },

    #[error("invalid blur pass count: {0}")]
    InvalidBlurPasses(u32),
}
