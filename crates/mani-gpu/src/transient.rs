use std::num::NonZeroU32;
use std::sync::Arc;

use rustc_hash::FxHashMap;

use crate::device::GpuContext;
use crate::texture::TextureId;

const DEFAULT_MAX_POOLED_BYTES: usize = 256 * 1024 * 1024;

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
    byte_size: usize,
    in_use: bool,
}

/// Reusable pool for transient render targets (blur pyramids, post-process ping-pong, shadow temp).
///
/// Eliminates per-frame `create_texture` churn while automatically evicting textures
/// that go unused for `max_idle_frames` or exceed the VRAM byte budget.
#[derive(Debug)]
pub struct TransientTexturePool {
    buckets: FxHashMap<TransientTextureDesc, Vec<PoolEntry>>,
    frame_index: u64,
    max_idle_frames: u64,
    pooled_bytes: usize,
    max_pooled_bytes: usize,
}

impl Default for TransientTexturePool {
    fn default() -> Self {
        Self::new(4)
    }
}

impl TransientTexturePool {
    pub fn new(max_idle_frames: u64) -> Self {
        Self {
            buckets: FxHashMap::default(),
            frame_index: 0,
            max_idle_frames: max_idle_frames.max(1),
            pooled_bytes: 0,
            max_pooled_bytes: DEFAULT_MAX_POOLED_BYTES,
        }
    }

    /// Sets the soft VRAM byte budget used to evict idle textures when pooled memory grows large.
    #[must_use]
    pub const fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_pooled_bytes = max_bytes;
        self
    }

    pub fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_pooled_bytes = max_bytes;
        self.evict_over_budget();
    }

    /// Marks all pooled textures available for the new frame and evicts stale ones.
    pub fn begin_frame(&mut self) {
        self.frame_index = self.frame_index.wrapping_add(1);
        let cutoff = self.frame_index.saturating_sub(self.max_idle_frames);

        let mut removed_bytes = 0usize;
        self.buckets.retain(|_, entries| {
            for entry in entries.iter_mut() {
                entry.in_use = false;
            }
            entries.retain(|entry| {
                let keep = entry.last_used_frame >= cutoff;
                if !keep {
                    removed_bytes = removed_bytes.saturating_add(entry.byte_size);
                }
                keep
            });
            !entries.is_empty()
        });
        self.pooled_bytes = self.pooled_bytes.saturating_sub(removed_bytes);
        self.evict_over_budget();
    }

    /// Acquires an unused texture matching `desc`, allocating a new GPU texture only on miss.
    pub fn acquire(&mut self, ctx: &GpuContext, desc: TransientTextureDesc) -> Arc<PooledTexture> {
        if let Some(entries) = self.buckets.get_mut(&desc) {
            if let Some(entry) = entries.iter_mut().find(|e| !e.in_use) {
                entry.in_use = true;
                entry.last_used_frame = self.frame_index;
                return Arc::clone(&entry.tex);
            }
        }

        let byte_size = estimate_transient_bytes(desc);
        if self.pooled_bytes.saturating_add(byte_size) > self.max_pooled_bytes {
            self.evict_idle_for(byte_size);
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
        self.buckets.entry(desc).or_default().push(PoolEntry {
            tex: Arc::clone(&tex),
            last_used_frame: self.frame_index,
            byte_size,
            in_use: true,
        });
        self.pooled_bytes = self.pooled_bytes.saturating_add(byte_size);
        tex
    }

    /// Releases all idle textures immediately without affecting textures currently in use.
    pub fn trim(&mut self) {
        let mut removed_bytes = 0usize;
        self.buckets.retain(|_, entries| {
            entries.retain(|entry| {
                if !entry.in_use {
                    removed_bytes = removed_bytes.saturating_add(entry.byte_size);
                    false
                } else {
                    true
                }
            });
            !entries.is_empty()
        });
        self.pooled_bytes = self.pooled_bytes.saturating_sub(removed_bytes);
    }

    pub fn cached_count(&self) -> usize {
        self.buckets.values().map(Vec::len).sum()
    }

    #[inline]
    pub const fn pooled_bytes(&self) -> usize {
        self.pooled_bytes
    }

    pub fn clear(&mut self) {
        self.buckets.clear();
        self.pooled_bytes = 0;
    }

    fn evict_over_budget(&mut self) {
        if self.pooled_bytes <= self.max_pooled_bytes {
            return;
        }
        self.evict_idle_for(0);
    }

    fn evict_idle_for(&mut self, incoming_bytes: usize) {
        while self.pooled_bytes.saturating_add(incoming_bytes) > self.max_pooled_bytes {
            let mut oldest: Option<(TransientTextureDesc, usize, u64)> = None;
            for (&desc, entries) in &self.buckets {
                for (idx, entry) in entries.iter().enumerate() {
                    if entry.in_use {
                        continue;
                    }
                    let replace = match oldest {
                        None => true,
                        Some((_, _, frame)) => entry.last_used_frame < frame,
                    };
                    if replace {
                        oldest = Some((desc, idx, entry.last_used_frame));
                    }
                }
            }
            let Some((desc, idx, _)) = oldest else {
                break;
            };
            if let Some(entries) = self.buckets.get_mut(&desc) {
                let removed = entries.swap_remove(idx);
                self.pooled_bytes = self.pooled_bytes.saturating_sub(removed.byte_size);
                if entries.is_empty() {
                    self.buckets.remove(&desc);
                }
            }
        }
    }
}

fn estimate_transient_bytes(desc: TransientTextureDesc) -> usize {
    let bpp = desc.format.block_copy_size(None).unwrap_or(4) as usize;
    (desc.width.get() as usize)
        .saturating_mul(desc.height.get() as usize)
        .saturating_mul(bpp)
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
