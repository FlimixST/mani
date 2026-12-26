pub mod error;
pub mod ibl;
pub mod lighting;
pub mod material_store;
pub mod mesh_store;
pub mod particle_pass;
pub mod pass;
pub mod post;
pub mod post_effects;
pub mod renderer;
pub mod shaders;
pub mod shadows;
pub mod uniforms;

pub use error::RenderError;
pub use ibl::{IblBaker, IblEnv, SkyBakeParams};
pub use lighting::{
    CLUSTER_COUNT, CLUSTER_X, CLUSTER_Y, CLUSTER_Z, ClusteredLightSystem, DirectionalLight, Light,
    LightKind, MAX_LIGHTS, MAX_LIGHTS_PER_CLUSTER, cluster_wgsl_constants,
};
pub use material_store::{GpuMaterial, MaterialStore, PbrMaterial};
pub use mesh_store::{
    GpuMesh, GpuSkinData, MeshBufferPlan, MeshStore, instance_vertex_layout, static_vertex_layout,
};
pub use particle_pass::{
    ParticleDrawInstance, ParticlePass, ParticleShape, ParticleVertex, particle_instance_layout,
};
pub use pass::{PassContext, PassStage, PrepareContext, RenderPassNode};
pub use post::{
    AgxTonemapEffect, PingPongSlot, PingPongStep, PostContext, PostEffect, PostProcessStack,
    plan_ping_pong_steps,
};
pub use post_effects::{
    BloomConfig, BloomEffect, ChromaticVignetteConfig, ChromaticVignetteEffect, DofConfig,
    DofEffect, FogConfig, FogEffect, FogMode, SsaoConfig, SsaoEffect,
};
pub use renderer::{Camera3D, DrawItem, Renderer3D, SceneFrame};
pub use shaders::{BuiltinShaders, register_builtin_3d_shaders};
pub use shadows::{
    CASCADE_COUNT, CascadeConfig, CascadeResult, ShadowMapResources, compute_cascades,
};
pub use uniforms::{
    ClusterCullUniforms, FrameUniforms, GpuInstance, GpuLight, PbrUniforms, ShadowCascadeUniforms,
    TonemapUniforms,
};
