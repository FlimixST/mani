//! Optional MMD (PMX, VMD, VPD) plugin for `mani`.

pub mod bullet_physics;
pub mod coords;
pub mod error;
pub mod ik;
pub mod morphs;
pub mod pmx;
pub mod shader;
pub mod skinning;
pub mod vmd;

pub use rmmd;

pub use bullet_physics::{
    BULLET_MMD_FIXED_SUBSTEP, BULLET_MMD_MAX_SUBSTEPS, ExternalColliderHandle, MmdExternalShape,
    MmdPhysicsRig,
};
pub use coords::{
    METERS_TO_MMD, MMD_TO_METERS, mmd_angular_limits_to_rh, mmd_dir_to_rh, mmd_euler_to_rh,
    mmd_joint_euler_to_rh, mmd_linear_limits_to_rh, mmd_pos_to_rh, mmd_quat_to_rh, mmd_size_to_rh,
    rh_dir_to_mmd, rh_euler_to_mmd, rh_joint_euler_to_mmd, rh_pos_to_mmd, rh_quat_to_mmd,
    rh_size_to_mmd,
};
pub use error::MmdError;
pub use ik::{MAX_IK_LOOPS, MmdAppendBone, MmdIkChain, MmdIkLink, MmdRigSolver};
pub use morphs::{
    MAX_GROUP_DEPTH, MmdBoneMorphOffset, MmdGroupMorphOffset, MmdMaterialMorphOffset,
    MmdMaterialMorphOp, MmdMaterialOverride, MmdMorphData, MmdMorphEntry, MmdMorphEvaluator,
    MmdMorphTable, MmdUvMorphOffset,
};
pub use pmx::{
    LoadedPmx, MmdEdgeScales, MmdMaterial, MmdSphereMode, SdefVertex, from_pmx, load_pmx_bytes,
    load_pmx_file, pack_sdef_vertices,
};
pub use shader::{
    MmdShaders, MmdToonMaterial, MmdToonUniforms, SHADER_MMD_EDGE, SHADER_MMD_SKINNING,
    SHADER_MMD_TOON, WGSL_MMD_EDGE, WGSL_MMD_SKINNING, WGSL_MMD_TOON, generate_shared_toon_rgba,
    register_mmd_shaders,
};
pub use skinning::{MmdSkinKind, MmdSkinner};
pub use vmd::{
    VmdShowIkKey, VmdShowIkTrack, apply_vpd_morphs, apply_vpd_to_pose, extract_vmd_show_ik,
    load_vmd_bytes, load_vmd_bytes_with_mmd_morphs, load_vmd_file, load_vmd_file_with_mmd_morphs,
    load_vpd_bytes, load_vpd_file, vmd_to_clip, vmd_to_clip_with_mmd_morphs, vpd_to_pose,
};
