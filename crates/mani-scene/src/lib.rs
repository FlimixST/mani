//! Scene graph facade over `myth_scene`, with a 2D camera helper and CPU particle simulation.

pub mod camera2d;
pub mod particles;

pub use myth_core;
pub use myth_resources;
pub use myth_scene;

pub use camera2d::Camera2D;
pub use particles::{GpuParticle, ParticleConfig, ParticlePool, ParticleSystem, Rng};

pub use myth_core::{NodeHandle, SkeletonKey, Transform};
pub use myth_scene::{
    BackgroundMapping, BackgroundMode, BackgroundSettings, BindMode, Camera, CameraProjectionFit,
    CameraSample, CameraViewSettings, CameraViewState, DayNightCycle, DirectionalLight,
    Environment, Frustum, GeometryQuery, GeometrySnapshot, Light, LightKind, Node, NodeBuilder,
    NodeEditor, OriginToken, OutlineSettings, PointLight, ProceduralSkyParams, ProjectionType,
    RectAreaLight, RenderCamera, Scene, SceneFrame, SceneFrameId, SceneHit, SceneRaycastOptions,
    SceneRaycastOutcome, ShadowConfig, ShadowFilter, Skeleton, SkinBinding, SpotLight, WorldOrigin,
};
