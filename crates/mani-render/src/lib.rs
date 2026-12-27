//! 3D rendering facade over `myth_render`, sharing `mani-gpu`'s `wgpu::Device` and `wgpu::Queue`.

pub mod error;
pub mod renderer;

pub use myth_animation;
pub use myth_assets;
pub use myth_core;
pub use myth_render;
pub use myth_resources;
pub use myth_scene;
pub use wgpu;

pub use error::RenderError;
pub use myth_render::{
    ClusteredShadingMode, ExtractedView, ExtractedViews, GpuDrivenMode, HDR_TEXTURE_FORMAT,
    OpaqueDepthMode, RenderPath, Renderer, RendererInitConfig, RendererSettings, ViewInstance,
    ViewOutput, ViewOutputKind, ViewportRect,
};
pub use myth_resources::ShaderTemplateMode;
pub use renderer::Renderer3D;
