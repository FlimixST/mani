use std::fmt;

use mani_gpu::{
    FrameUniformRing, GpuContext, PipelineCache, RenderPipelineKey, RenderTarget,
    TransientTexturePool,
};
use mani_shader::ShaderRegistry;

use crate::error::RenderError;
use crate::material_store::MaterialStore;
use crate::mesh_store::MeshStore;

/// Injection point in the 3D frame pipeline for a custom [`RenderPassNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PassStage {
    /// Runs after shadow maps and light culling, before the main scene pass.
    BeforeMain,
    /// Runs after the main scene pass into the HDR scene color/depth attachments.
    #[default]
    AfterMain,
}

/// Per-frame CPU preparation context passed to [`RenderPassNode::prepare`].
pub struct PrepareContext<'a> {
    pub ctx: &'a GpuContext,
    pub frame_ring: &'a mut FrameUniformRing,
    pub transient: &'a mut TransientTexturePool,
    pub shaders: &'a ShaderRegistry,
    pub target_size: (u32, u32),
}

impl fmt::Debug for PrepareContext<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrepareContext")
            .field("target_size", &self.target_size)
            .finish_non_exhaustive()
    }
}

/// GPU command encoding context passed to [`RenderPassNode::execute`].
pub struct PassContext<'a> {
    pub ctx: &'a GpuContext,
    pub encoder: &'a mut wgpu::CommandEncoder,
    pub color_view: &'a wgpu::TextureView,
    pub color_format: wgpu::TextureFormat,
    pub depth_view: &'a wgpu::TextureView,
    pub target: &'a RenderTarget,
    pub frame_bind_group: &'a wgpu::BindGroup,
    pub frame_bgl: &'a wgpu::BindGroupLayout,
    pub frame_uniform_offset: u32,
    pub meshes: &'a MeshStore,
    pub materials: &'a MaterialStore,
    pub pipelines: &'a mut PipelineCache<RenderPipelineKey>,
    pub shaders: &'a ShaderRegistry,
    pub transient: &'a mut TransientTexturePool,
}

impl fmt::Debug for PassContext<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PassContext")
            .field("color_format", &self.color_format)
            .field("frame_uniform_offset", &self.frame_uniform_offset)
            .finish_non_exhaustive()
    }
}

/// Pluggable 3D render pass executed by [`crate::Renderer3D`] without modifying core renderer code.
pub trait RenderPassNode: fmt::Debug {
    fn name(&self) -> &str;

    fn stage(&self) -> PassStage {
        PassStage::AfterMain
    }

    fn prepare(&mut self, ctx: &mut PrepareContext<'_>) -> Result<(), RenderError> {
        let _ = ctx;
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext<'_>) -> Result<(), RenderError>;
}
