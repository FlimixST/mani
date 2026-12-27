//! Optional MMD (PMX, VMD, VPD) plugin for `mani` backed by `mmd-anim` and `myth`.

pub mod error;
pub mod model;
pub mod myth;
pub mod player;
pub mod shader;

pub use mmd_anim_format;
pub use mmd_anim_physics_bullet;
pub use mmd_anim_runtime;
pub use myth_resources;
pub use myth_scene;

pub use error::MmdError;
pub use model::{MMD_TO_METERS, MmdMaterial, MmdMaterialOverride, MmdModel, MmdSphereMode};
pub use myth::{
    MmdMythGeometry, MmdMythRig, MmdMythSubmesh, pmx_normal_to_myth, pmx_position_to_myth,
    pmx_skinning_matrix_to_myth,
};
pub use player::{MMD_FPS, MmdClip, MmdPlayer, load_vpd_bytes, load_vpd_file};
pub use shader::{
    MmdEdgeMaterial, MmdEdgeUniforms, MmdToonMaterial, MmdToonUniforms, SHADER_MMD_EDGE,
    SHADER_MMD_TOON, WGSL_MMD_EDGE_BODY, WGSL_MMD_TOON_BODY, WGSL_MMD_TOON_DEPTH,
    generate_shared_toon_rgba,
};
