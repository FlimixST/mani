use std::hash::Hash;
use std::sync::Arc;

use rustc_hash::FxHashMap;

use crate::target::MsaaSamples;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BlendMode {
    #[default]
    Opaque,
    AlphaStraight,
    AlphaPremultiplied,
    Additive,
}

impl BlendMode {
    #[inline]
    pub const fn to_wgpu(self) -> Option<wgpu::BlendState> {
        match self {
            Self::Opaque => None,
            Self::AlphaStraight => Some(wgpu::BlendState::ALPHA_BLENDING),
            Self::AlphaPremultiplied => Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            Self::Additive => Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            }),
        }
    }
}

/// Standard specialization key for cached render pipelines across target formats and blend modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RenderPipelineKey {
    pub shader_id: u64,
    pub target_format: wgpu::TextureFormat,
    pub depth_format: Option<wgpu::TextureFormat>,
    pub msaa: MsaaSamples,
    pub blend: BlendMode,
    pub cull_mode: Option<wgpu::Face>,
}

/// Generic cache for `wgpu::RenderPipeline` and `wgpu::ComputePipeline` keyed by domain keys.
#[derive(Debug)]
pub struct PipelineCache<K: Eq + Hash> {
    render: FxHashMap<K, Arc<wgpu::RenderPipeline>>,
    compute: FxHashMap<u64, Arc<wgpu::ComputePipeline>>,
}

impl<K: Eq + Hash> Default for PipelineCache<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash> PipelineCache<K> {
    pub fn new() -> Self {
        Self {
            render: FxHashMap::default(),
            compute: FxHashMap::default(),
        }
    }

    pub fn get_or_create_render<E>(
        &mut self,
        key: K,
        build: impl FnOnce() -> Result<wgpu::RenderPipeline, E>,
    ) -> Result<Arc<wgpu::RenderPipeline>, E> {
        if let Some(existing) = self.render.get(&key) {
            return Ok(Arc::clone(existing));
        }
        let pipeline = Arc::new(build()?);
        self.render.insert(key, Arc::clone(&pipeline));
        Ok(pipeline)
    }

    pub fn get_or_create_compute<E>(
        &mut self,
        key: u64,
        build: impl FnOnce() -> Result<wgpu::ComputePipeline, E>,
    ) -> Result<Arc<wgpu::ComputePipeline>, E> {
        if let Some(existing) = self.compute.get(&key) {
            return Ok(Arc::clone(existing));
        }
        let pipeline = Arc::new(build()?);
        self.compute.insert(key, Arc::clone(&pipeline));
        Ok(pipeline)
    }

    pub fn invalidate_all(&mut self) {
        self.render.clear();
        self.compute.clear();
    }

    pub fn render_count(&self) -> usize {
        self.render.len()
    }
}
