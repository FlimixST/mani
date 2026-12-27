use thiserror::Error;

/// Errors returned by `mani-mmd` loading, animation, physics, and shader operations.
#[derive(Debug, Error)]
pub enum MmdError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    #[error("failed to import MMD asset: {0}")]
    Import(#[from] mmd_anim_format::error::ImportError),

    #[error("failed to bind VMD clip to model: {0}")]
    VmdClipBuild(#[from] mmd_anim_format::VmdClipBuildError),

    #[error("bullet physics error: {0}")]
    Bullet(#[from] mmd_anim_physics_bullet::BulletError),

    #[error("failed to build bullet physics world: {0}")]
    PhysicsBuild(String),

    #[error("shader error: {0}")]
    Shader(#[from] mani_shader::ShaderError),
}
