pub use mani_core as core;
pub use mani_gpu as gpu;
pub use mani_shader as shader;

#[cfg(feature = "scene")]
pub use mani_scene as scene;

#[cfg(feature = "render2d")]
pub use mani_2d as render2d;

#[cfg(feature = "render3d")]
pub use mani_render as render3d;

#[cfg(feature = "anim")]
pub use mani_anim as anim;

#[cfg(feature = "physics")]
pub use mani_physics as physics;

#[cfg(feature = "audio")]
pub use mani_audio as audio;

#[cfg(feature = "mmd")]
pub use mani_mmd as mmd;

#[cfg(feature = "app")]
pub use mani_app as app;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
