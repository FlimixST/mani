pub mod anim;
pub mod audio;
pub mod core;
pub mod formats;
pub mod gpu;
pub mod physics;
pub mod render2d;
pub mod render3d;
pub mod scene;
pub mod ui;

pub use rmmd;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
