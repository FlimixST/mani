use mani_core::CoreError;
use mani_gpu::{GpuError, TextureId};
use mani_shader::ShaderError;
use thiserror::Error;

/// Errors returned by 3D rendering operations.
#[derive(Debug, Error)]
pub enum RenderError {
    #[error(transparent)]
    Core(#[from] CoreError),

    #[error(transparent)]
    Gpu(#[from] GpuError),

    #[error(transparent)]
    Shader(#[from] ShaderError),

    #[error("invalid or stale mesh handle")]
    InvalidMeshHandle,

    #[error("invalid or stale material handle")]
    InvalidMaterialHandle,

    #[error("invalid mesh data: {0}")]
    InvalidMeshData(&'static str),

    #[error("invalid camera parameters: {0}")]
    InvalidCamera(&'static str),

    #[error("render target is missing a depth attachment")]
    MissingDepthAttachment,

    #[error("missing texture {0:?} referenced by material")]
    MissingTexture(TextureId),

    #[error("missing shader binding at group {group}, binding {binding}")]
    MissingShaderBinding { group: u32, binding: u32 },

    #[error("material uniform size mismatch: expected at least {expected} bytes, got {actual}")]
    UniformSizeMismatch { expected: u64, actual: usize },

    #[error("shader pipeline error: {0}")]
    ShaderPipeline(String),

    #[error("IBL bake failed: {0}")]
    IblBake(&'static str),

    #[error("IBL load failed: {0}")]
    IblLoad(String),
}
