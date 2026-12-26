use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;

use crate::device::GpuContext;
use crate::texture::TextureId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TransientTextureDesc {
    pub width: NonZeroU32,
    pub height: NonZeroU32,
    pub format: wgpu::TextureFormat,
    pub usage: wgpu::TextureUsages,
}

#[derive(Debug)]
pub struct PooledTexture {
    pub id: TextureId,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub desc: TransientTextureDesc,
}

#[derive(Debug)]
struct PoolEntry {
    tex: Arc<PooledTexture>,
    last_used_frame: u64,
    in_use: bool,
}

/// Reusable pool for transient render targets (blur pyramids, post-process ping-pong, shadow temp).
///
/// Eliminates per-frame `create_texture` churn while automatically evicting textures
/// that go unused for `max_idle_frames`.
#[derive(Debug)]
pub struct TransientTexturePool {
    buckets: HashMap<TransientTextureDesc, Vec<PoolEntry>>,
    frame_index: u64,
    max_idle_frames: u64,
}

impl Default for TransientTexturePool {
    fn default() -> Self {
        Self::new(4)
    }
}

impl TransientTexturePool {
    pub fn new(max_idle_frames: u64) -> Self {
        Self {
            buckets: HashMap::new(),
            frame_index: 0,
            max_idle_frames: max_idle_frames.max(1),
        }
    }

    /// Marks all pooled textures available for the new frame and evicts stale ones.
    pub fn begin_frame(&mut self) {
        self.frame_index = self.frame_index.wrapping_add(1);
        let cutoff = self.frame_index.saturating_sub(self.max_idle_frames);

        self.buckets.retain(|_, entries| {
            for entry in entries.iter_mut() {
                entry.in_use = false;
            }
            entries.retain(|entry| entry.last_used_frame >= cutoff);
            !entries.is_empty()
        });
    }

    /// Acquires an unused texture matching `desc`, allocating a new GPU texture only on miss.
    pub fn acquire(&mut self, ctx: &GpuContext, desc: TransientTextureDesc) -> Arc<PooledTexture> {
        let entries = self.buckets.entry(desc).or_default();
        if let Some(entry) = entries.iter_mut().find(|e| !e.in_use) {
            entry.in_use = true;
            entry.last_used_frame = self.frame_index;
            return Arc::clone(&entry.tex);
        }

        let texture = ctx.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("mani_transient_tex"),
            size: wgpu::Extent3d {
                width: desc.width.get(),
                height: desc.height.get(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: desc.format,
            usage: desc.usage,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let tex = Arc::new(PooledTexture {
            id: TextureId::next(),
            texture,
            view,
            desc,
        });
        entries.push(PoolEntry {
            tex: Arc::clone(&tex),
            last_used_frame: self.frame_index,
            in_use: true,
        });
        tex
    }

    pub fn cached_count(&self) -> usize {
        self.buckets.values().map(Vec::len).sum()
    }

    pub fn clear(&mut self) {
        self.buckets.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::GpuConfig;

    #[test]
    fn transient_pool_reuses_and_evicts_idle_textures() {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };
        let desc = TransientTextureDesc {
            width: NonZeroU32::new(64).unwrap(),
            height: NonZeroU32::new(64).unwrap(),
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        };

        let mut pool = TransientTexturePool::new(2);
        pool.begin_frame();
        let a = pool.acquire(&ctx, desc);
        let b = pool.acquire(&ctx, desc);
        assert_ne!(a.id, b.id);
        assert_eq!(pool.cached_count(), 2);

        pool.begin_frame();
        let a2 = pool.acquire(&ctx, desc);
        assert_eq!(a2.id, a.id);
        assert_eq!(pool.cached_count(), 2);

        // Advance past max_idle_frames without acquiring `b`.
        pool.begin_frame();
        pool.begin_frame();
        pool.begin_frame();
        assert_eq!(pool.cached_count(), 0);
    }
}
