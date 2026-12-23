use std::collections::HashMap;

use crate::gpu::device::Device;

#[derive(Copy, Clone, Debug)]
pub struct TextureCacheOptions {
    pub budget_bytes_max: usize,
    pub entries_max: usize,
}

impl Default for TextureCacheOptions {
    fn default() -> Self {
        Self {
            budget_bytes_max: 64 * 1024 * 1024,
            entries_max: 256,
        }
    }
}

pub struct CachedTexture<'a> {
    pub view: &'a wgpu::TextureView,
    pub width: u32,
    pub height: u32,
}

struct Entry {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
    bytes: usize,
    last_used_tick: u64,
}

/// LRU cache of standalone RGBA8 GPU textures bounded by byte budget and entry count.
pub struct TextureCache {
    budget_bytes_max: usize,
    entries_max: usize,
    used_bytes: usize,
    tick: u64,
    entries: HashMap<u64, Entry>,
}

impl Default for TextureCache {
    fn default() -> Self {
        Self::new(TextureCacheOptions::default())
    }
}

impl TextureCache {
    pub fn new(options: TextureCacheOptions) -> Self {
        assert!(options.budget_bytes_max > 0);
        assert!(options.entries_max > 0);
        Self {
            budget_bytes_max: options.budget_bytes_max,
            entries_max: options.entries_max,
            used_bytes: 0,
            tick: 0,
            entries: HashMap::new(),
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn contains(&self, key_hash: u64) -> bool {
        self.entries.contains_key(&key_hash)
    }

    pub fn get(&mut self, key_hash: u64) -> Option<CachedTexture<'_>> {
        self.tick += 1;
        let tick = self.tick;
        let entry = self.entries.get_mut(&key_hash)?;
        entry.last_used_tick = tick;
        Some(CachedTexture {
            view: &entry.view,
            width: entry.width,
            height: entry.height,
        })
    }

    pub fn put_rgba(
        &mut self,
        device: &Device,
        key_hash: u64,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> CachedTexture<'_> {
        assert!(width > 0 && height > 0);
        let entry_bytes = (width as usize) * (height as usize) * 4;
        assert!(rgba.len() >= entry_bytes);

        if let Some(old) = self.entries.remove(&key_hash) {
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
        }

        self.evict_for(entry_bytes);

        let texture = device.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani-cached-texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        device.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba[..entry_bytes],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        self.tick += 1;
        self.used_bytes += entry_bytes;
        self.entries.insert(
            key_hash,
            Entry {
                _texture: texture,
                view,
                width,
                height,
                bytes: entry_bytes,
                last_used_tick: self.tick,
            },
        );

        let entry = &self.entries[&key_hash];
        CachedTexture {
            view: &entry.view,
            width: entry.width,
            height: entry.height,
        }
    }

    fn evict_for(&mut self, incoming_bytes: usize) {
        for _ in 0..=self.entries_max {
            if self.entries.is_empty() {
                break;
            }
            let over_count = self.entries.len() >= self.entries_max;
            let over_budget = self.used_bytes + incoming_bytes > self.budget_bytes_max;
            if !over_count && !over_budget {
                break;
            }
            if !self.evict_oldest() {
                break;
            }
        }
    }

    fn evict_oldest(&mut self) -> bool {
        let oldest = self
            .entries
            .iter()
            .min_by_key(|(_, e)| e.last_used_tick)
            .map(|(k, _)| *k);
        if let Some(key) = oldest
            && let Some(removed) = self.entries.remove(&key)
        {
            self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_cache_initializes_and_clears_empty() {
        let mut cache = TextureCache::new(TextureCacheOptions {
            budget_bytes_max: 1024 * 1024,
            entries_max: 16,
        });
        assert!(cache.get(123).is_none());
        assert_eq!(cache.used_bytes(), 0);
        cache.clear();
        assert_eq!(cache.used_bytes(), 0);
    }
}
