use bytemuck::Pod;
use mani_core::{DirtyTracker, Version};
use mani_gpu::{BlendMode, SamplerKey, TextureId};

use crate::registry::ShaderId;

/// Texture binding slot declared by a material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureSlot {
    pub binding: u32,
    pub texture: TextureId,
    pub sampler: SamplerKey,
}

/// Typed Rust material contract for custom game shaders.
pub trait Material: Send + Sync + 'static {
    type Uniforms: Pod;

    fn shader_id(&self) -> ShaderId;
    fn uniforms(&self) -> Self::Uniforms;
    fn textures(&self) -> &[TextureSlot];

    fn blend_mode(&self) -> BlendMode {
        BlendMode::Opaque
    }

    fn cull_mode(&self) -> Option<wgpu::Face> {
        Some(wgpu::Face::Back)
    }

    fn defines(&self) -> &[&'static str] {
        &[]
    }
}

/// Runtime-defined material for scripting hosts (such as Luau in `hati`) or data-driven shaders.
///
/// Carries arbitrary uniform bytes and texture slots without being restricted to fixed fields.
#[derive(Debug, Clone)]
pub struct DynamicMaterial {
    shader_id: ShaderId,
    uniform_bytes: Vec<u8>,
    textures: Vec<TextureSlot>,
    blend: BlendMode,
    cull: Option<wgpu::Face>,
    defines: Vec<String>,
    dirty: DirtyTracker,
}

impl DynamicMaterial {
    pub fn new(shader_id: ShaderId) -> Self {
        Self {
            shader_id,
            uniform_bytes: Vec::new(),
            textures: Vec::new(),
            blend: BlendMode::Opaque,
            cull: Some(wgpu::Face::Back),
            defines: Vec::new(),
            dirty: DirtyTracker::new_dirty(),
        }
    }

    pub fn set_uniforms<T: Pod>(&mut self, value: &T) {
        let bytes = bytemuck::bytes_of(value);
        if self.uniform_bytes.as_slice() != bytes {
            self.uniform_bytes.clear();
            self.uniform_bytes.extend_from_slice(bytes);
            self.dirty.mark_dirty();
        }
    }

    pub fn set_uniform_bytes(&mut self, bytes: &[u8]) {
        if self.uniform_bytes.as_slice() != bytes {
            self.uniform_bytes.clear();
            self.uniform_bytes.extend_from_slice(bytes);
            self.dirty.mark_dirty();
        }
    }

    pub fn set_texture(&mut self, slot: TextureSlot) {
        if let Some(existing) = self.textures.iter_mut().find(|t| t.binding == slot.binding) {
            if *existing != slot {
                *existing = slot;
                self.dirty.mark_dirty();
            }
        } else {
            self.textures.push(slot);
            self.textures.sort_by_key(|t| t.binding);
            self.dirty.mark_dirty();
        }
    }

    pub fn set_blend_mode(&mut self, blend: BlendMode) {
        if self.blend != blend {
            self.blend = blend;
            self.dirty.mark_dirty();
        }
    }

    pub fn set_cull_mode(&mut self, cull: Option<wgpu::Face>) {
        if self.cull != cull {
            self.cull = cull;
            self.dirty.mark_dirty();
        }
    }

    #[inline]
    pub const fn shader_id(&self) -> ShaderId {
        self.shader_id
    }

    #[inline]
    pub fn uniform_bytes(&self) -> &[u8] {
        &self.uniform_bytes
    }

    #[inline]
    pub fn textures(&self) -> &[TextureSlot] {
        &self.textures
    }

    #[inline]
    pub const fn blend_mode(&self) -> BlendMode {
        self.blend
    }

    #[inline]
    pub const fn cull_mode(&self) -> Option<wgpu::Face> {
        self.cull
    }

    #[inline]
    pub fn defines(&self) -> &[String] {
        &self.defines
    }

    #[inline]
    pub const fn version(&self) -> Version {
        self.dirty.version()
    }

    #[inline]
    pub fn mark_clean(&mut self) {
        self.dirty.mark_clean();
    }
}
