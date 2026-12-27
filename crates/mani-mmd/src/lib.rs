//! Optional MMD (PMX, VMD, VPD) plugin for `mani` backed by `mmd-anim`.

pub mod error;
pub mod model;
pub mod player;
pub mod shader;

pub use mmd_anim_format;
pub use mmd_anim_physics_bullet;
pub use mmd_anim_runtime;

pub use error::MmdError;
pub use model::{MMD_TO_METERS, MmdMaterial, MmdMaterialOverride, MmdModel, MmdSphereMode};
pub use player::{MMD_FPS, MmdClip, MmdPlayer, load_vpd_bytes, load_vpd_file};
pub use shader::{
    MmdShaders, MmdToonMaterial, MmdToonUniforms, SHADER_MMD_EDGE, SHADER_MMD_SKINNING,
    SHADER_MMD_TOON, WGSL_MMD_EDGE, WGSL_MMD_SKINNING, WGSL_MMD_TOON, generate_shared_toon_rgba,
    register_mmd_shaders,
};
