//! Optional MMD (PMX, VMD, VPD) plugin for `mani`.

pub mod coords;
pub mod error;
pub mod ik;
pub mod morphs;
pub mod physics_bridge;
pub mod pmx;
pub mod shader;
pub mod vmd;

pub use rmmd;

pub use coords::{
    METERS_TO_MMD, MMD_TO_METERS, mmd_angular_limits_to_rh, mmd_dir_to_rh, mmd_euler_to_rh,
    mmd_linear_limits_to_rh, mmd_pos_to_rh, mmd_quat_to_rh, mmd_size_to_rh, rh_dir_to_mmd,
    rh_euler_to_mmd, rh_pos_to_mmd, rh_quat_to_mmd, rh_size_to_mmd,
};
pub use error::MmdError;
pub use ik::{MAX_IK_LOOPS, MmdAppendBone, MmdIkChain, MmdIkLink, MmdRigSolver};
pub use morphs::{
    MAX_GROUP_DEPTH, MmdBoneMorphOffset, MmdGroupMorphOffset, MmdMaterialMorphOffset,
    MmdMaterialMorphOp, MmdMaterialOverride, MmdMorphData, MmdMorphEntry, MmdMorphEvaluator,
    MmdMorphTable, MmdUvMorphOffset,
};
pub use physics_bridge::{MmdCollisionConfig, MmdPhysicsRig};
pub use pmx::{
    LoadedPmx, MmdEdgeScales, MmdMaterial, MmdSphereMode, SdefVertex, from_pmx, load_pmx_bytes,
    load_pmx_file, pack_sdef_vertices,
};
pub use shader::{
    MmdShaders, MmdToonMaterial, MmdToonUniforms, SHADER_MMD_EDGE, SHADER_MMD_TOON, WGSL_MMD_EDGE,
    WGSL_MMD_TOON, register_mmd_shaders,
};
pub use vmd::{
    apply_vpd_morphs, apply_vpd_to_pose, load_vmd_bytes, load_vmd_file, load_vpd_bytes,
    load_vpd_file, vmd_to_clip, vpd_to_pose,
};
