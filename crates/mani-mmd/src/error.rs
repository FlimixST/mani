use thiserror::Error;

/// Errors returned by `mani-mmd` loading, conversion, shader, and physics operations.
#[derive(Debug, Error)]
pub enum MmdError {
    #[error("failed to load PMX file: {0}")]
    PmxLoad(#[from] rmmd::pmx::LoadError),

    #[error("failed to parse PMX data: {0}")]
    PmxParse(#[from] rmmd::pmx::ParseError),

    #[error("failed to load VMD file: {0}")]
    VmdLoad(#[from] rmmd::vmd::LoadError),

    #[error("failed to parse VMD data: {0}")]
    VmdParse(#[from] rmmd::vmd::ParseError),

    #[error("failed to load VPD file: {0}")]
    VpdLoad(#[from] rmmd::vpd::LoadError),

    #[error("failed to parse VPD data: {0}")]
    VpdParse(#[from] rmmd::vpd::ParseError),

    #[error("animation conversion error: {0}")]
    Anim(#[from] mani_anim::AnimError),

    #[error("physics bridge error: {0}")]
    Physics(#[from] mani_physics::PhysicsError),

    #[error("shader error: {0}")]
    Shader(#[from] mani_shader::ShaderError),

    #[error("index overflow while converting {context}")]
    IndexOverflow { context: &'static str },

    #[error("invalid MMD model data: {detail}")]
    InvalidModel { detail: String },
}
