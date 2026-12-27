use std::borrow::Borrow;
use std::hash::{Hash, Hasher};

use mani_core::{ColorSpace, ImageData};
use rustc_hash::FxHashMap;

use crate::device::GpuContext;
use crate::error::GpuError;
use crate::texture::{GpuTexture, TextureId};

/// Default key type for [`TextureCache`], supporting both hashed IDs and string names.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TextureCacheKey {
    Hash(u64),
    Named(String),
}

#[derive(PartialEq, Eq, Hash)]
enum TextureCacheKeyRef<'a> {
    Hash(u64),
    Named(&'a str),
}

trait KeyLookup {
    fn as_key_ref(&self) -> TextureCacheKeyRef<'_>;
}

impl KeyLookup for TextureCacheKey {
    fn as_key_ref(&self) -> TextureCacheKeyRef<'_> {
        match self {
            Self::Hash(h) => TextureCacheKeyRef::Hash(*h),
            Self::Named(s) => TextureCacheKeyRef::Named(s.as_str()),
        }
    }
}

impl KeyLookup for TextureCacheKeyRef<'_> {
    fn as_key_ref(&self) -> TextureCacheKeyRef<'_> {
        match *self {
            Self::Hash(h) => TextureCacheKeyRef::Hash(h),
            Self::Named(s) => TextureCacheKeyRef::Named(s),
        }
    }
}

impl<'a> Borrow<dyn KeyLookup + 'a> for TextureCacheKey {
    fn borrow(&self) -> &(dyn KeyLookup + 'a) {
        self
    }
}

impl PartialEq for dyn KeyLookup + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.as_key_ref() == other.as_key_ref()
    }
}

impl Eq for dyn KeyLookup + '_ {}

impl Hash for dyn KeyLookup + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_key_ref().hash(state);
    }
}

impl From<u64> for TextureCacheKey {
    fn from(value: u64) -> Self {
        Self::Hash(value)
    }
}

impl From<String> for TextureCacheKey {
    fn from(value: String) -> Self {
        Self::Named(value)
    }
}

impl From<&str> for TextureCacheKey {
    fn from(value: &str) -> Self {
        Self::Named(value.to_owned())
    }
}

#[derive(Debug)]
struct CacheEntry {
    texture: GpuTexture,
    color_space: ColorSpace,
    has_mips: bool,
    byte_size: usize,
}

#[derive(Debug)]
struct LruNode<K> {
    key: K,
    entry: CacheEntry,
    prev: Option<usize>,
    next: Option<usize>,
}

/// LRU GPU texture cache bounded by both entry count and estimated VRAM byte budget.
#[derive(Debug)]
pub struct TextureCache<K = TextureCacheKey>
where
    K: Eq + Hash + Clone,
{
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    index_by_key: FxHashMap<K, usize>,
    nodes: Vec<Option<LruNode<K>>>,
    free_slots: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl<K> TextureCache<K>
where
    K: Eq + Hash + Clone,
{
    /// Creates a cache bounded by `max_entries` (clamped to at least 1) and `max_bytes`.
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        let clamped_entries = max_entries.max(1);
        Self {
            max_entries: clamped_entries,
            max_bytes,
            total_bytes: 0,
            index_by_key: FxHashMap::with_capacity_and_hasher(
                clamped_entries.min(256),
                Default::default(),
            ),
            nodes: Vec::with_capacity(clamped_entries.min(256)),
            free_slots: Vec::new(),
            head: None,
            tail: None,
        }
    }

    /// Returns the cached texture and marks it most recently used.
    pub fn get<Q>(&mut self, key: &Q) -> Option<&GpuTexture>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = *self.index_by_key.get(key)?;
        self.move_to_front(idx);
        self.nodes
            .get(idx)?
            .as_ref()
            .map(|node| &node.entry.texture)
    }

    /// Returns the cached [`TextureId`] and marks the entry most recently used.
    pub fn get_id<Q>(&mut self, key: &Q) -> Option<TextureId>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.get(key).map(GpuTexture::id)
    }

    /// Returns the recorded [`ColorSpace`] for a cached texture without altering LRU order.
    pub fn color_space<Q>(&self, key: &Q) -> Option<ColorSpace>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = *self.index_by_key.get(key)?;
        self.nodes
            .get(idx)?
            .as_ref()
            .map(|node| node.entry.color_space)
    }

    /// Returns whether the cached texture was uploaded with mipmaps without altering LRU order.
    pub fn has_mips<Q>(&self, key: &Q) -> Option<bool>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = *self.index_by_key.get(key)?;
        self.nodes
            .get(idx)?
            .as_ref()
            .map(|node| node.entry.has_mips)
    }

    /// Uploads `image` to the GPU, evicts least-recently-used entries to stay within budget,
    /// and stores the resulting texture under `key`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidDimensions`] when `image` has a zero dimension, or propagates
    /// texture upload/mipmap errors from [`GpuTexture::from_image`].
    pub fn insert_image(
        &mut self,
        ctx: &GpuContext,
        key: K,
        image: &ImageData,
        color_space: ColorSpace,
        generate_mips: bool,
    ) -> Result<TextureId, GpuError> {
        if image.width == 0 || image.height == 0 {
            return Err(GpuError::InvalidDimensions {
                width: image.width,
                height: image.height,
            });
        }

        // Pre-evict before GPU upload so peak VRAM stays within max_bytes.
        let estimated_bytes = estimate_texture_bytes(image.width, image.height, 4, generate_mips);
        let existing_bytes = self
            .index_by_key
            .get(&key)
            .and_then(|&idx| self.nodes.get(idx))
            .and_then(Option::as_ref)
            .map_or(0, |node| node.entry.byte_size);
        let has_existing = self.index_by_key.contains_key(&key);
        while !self.index_by_key.is_empty()
            && (self
                .index_by_key
                .len()
                .saturating_sub(usize::from(has_existing))
                >= self.max_entries
                || self
                    .total_bytes
                    .saturating_sub(existing_bytes)
                    .saturating_add(estimated_bytes)
                    > self.max_bytes)
        {
            if !self.evict_lru() {
                break;
            }
        }

        let texture = GpuTexture::from_image(ctx, image, color_space, generate_mips, None)?;
        Ok(self.insert_texture(key, texture, color_space, generate_mips))
    }

    /// Stores a pre-built [`GpuTexture`] under `key`, evicting least-recently-used entries to
    /// stay within the entry count and byte budgets.
    pub fn insert_texture(
        &mut self,
        key: K,
        texture: GpuTexture,
        color_space: ColorSpace,
        has_mips: bool,
    ) -> TextureId {
        let texture_id = texture.id();
        let (width, height) = texture.size();
        let bytes_per_pixel = texture.format().block_copy_size(None).unwrap_or(4) as usize;
        let entry_bytes = estimate_texture_bytes(width, height, bytes_per_pixel, has_mips);

        if self.index_by_key.contains_key(&key) {
            let _ = self.remove(&key);
        }

        // Evict oldest entries while over entry limit or byte budget, leaving room for this insert.
        while !self.index_by_key.is_empty()
            && (self.index_by_key.len() >= self.max_entries
                || self.total_bytes.saturating_add(entry_bytes) > self.max_bytes)
        {
            if !self.evict_lru() {
                break;
            }
        }

        let entry = CacheEntry {
            texture,
            color_space,
            has_mips,
            byte_size: entry_bytes,
        };
        let slot = self.alloc_node(LruNode {
            key: key.clone(),
            entry,
            prev: None,
            next: None,
        });
        self.index_by_key.insert(key, slot);
        self.push_front(slot);
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);

        texture_id
    }

    /// Removes and returns the cached texture for `key`, if present.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<GpuTexture>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = self.index_by_key.remove(key)?;
        self.unlink(idx);
        let node = self.nodes.get_mut(idx)?.take()?;
        self.free_slots.push(idx);
        self.total_bytes = self.total_bytes.saturating_sub(node.entry.byte_size);
        Some(node.entry.texture)
    }

    /// Drops all cached textures and resets byte usage to zero.
    pub fn clear(&mut self) {
        self.index_by_key.clear();
        self.nodes.clear();
        self.free_slots.clear();
        self.head = None;
        self.tail = None;
        self.total_bytes = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.index_by_key.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.index_by_key.is_empty()
    }

    #[inline]
    pub const fn byte_size(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub const fn max_entries(&self) -> usize {
        self.max_entries
    }

    #[inline]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.index_by_key.contains_key(key)
    }

    /// Iterates over all cached GPU textures without modifying LRU order.
    pub fn textures(&self) -> impl Iterator<Item = &GpuTexture> {
        self.nodes.iter().flatten().map(|node| &node.entry.texture)
    }

    fn alloc_node(&mut self, node: LruNode<K>) -> usize {
        if let Some(slot) = self.free_slots.pop() {
            if let Some(cell) = self.nodes.get_mut(slot) {
                *cell = Some(node);
                return slot;
            }
        }
        let slot = self.nodes.len();
        self.nodes.push(Some(node));
        slot
    }

    fn evict_lru(&mut self) -> bool {
        let Some(tail_idx) = self.tail else {
            return false;
        };
        self.unlink(tail_idx);
        let Some(node) = self.nodes.get_mut(tail_idx).and_then(Option::take) else {
            return false;
        };
        self.index_by_key.remove(&node.key);
        self.free_slots.push(tail_idx);
        self.total_bytes = self.total_bytes.saturating_sub(node.entry.byte_size);
        true
    }

    fn move_to_front(&mut self, idx: usize) {
        if self.head == Some(idx) {
            return;
        }
        self.unlink(idx);
        self.push_front(idx);
    }

    fn unlink(&mut self, idx: usize) {
        let Some((prev, next)) = self
            .nodes
            .get(idx)
            .and_then(Option::as_ref)
            .map(|n| (n.prev, n.next))
        else {
            return;
        };

        match prev {
            Some(prev_idx) => {
                if let Some(Some(prev_node)) = self.nodes.get_mut(prev_idx) {
                    prev_node.next = next;
                }
            }
            None => self.head = next,
        }

        match next {
            Some(next_idx) => {
                if let Some(Some(next_node)) = self.nodes.get_mut(next_idx) {
                    next_node.prev = prev;
                }
            }
            None => self.tail = prev,
        }

        if let Some(Some(node)) = self.nodes.get_mut(idx) {
            node.prev = None;
            node.next = None;
        }
    }

    fn push_front(&mut self, idx: usize) {
        let old_head = self.head;
        if let Some(Some(node)) = self.nodes.get_mut(idx) {
            node.prev = None;
            node.next = old_head;
        }
        if let Some(head_idx) = old_head {
            if let Some(Some(head_node)) = self.nodes.get_mut(head_idx) {
                head_node.prev = Some(idx);
            }
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
    }
}

impl TextureCache<TextureCacheKey> {
    /// Looks up a named texture without allocating a `String` key and marks it most recently used.
    pub fn get_named(&mut self, name: &str) -> Option<&GpuTexture> {
        let lookup = TextureCacheKeyRef::Named(name);
        let idx = *self.index_by_key.get(&lookup as &dyn KeyLookup)?;
        self.move_to_front(idx);
        self.nodes
            .get(idx)?
            .as_ref()
            .map(|node| &node.entry.texture)
    }

    /// Looks up a named texture ID without allocating a `String` key and marks it most recently used.
    pub fn get_named_id(&mut self, name: &str) -> Option<TextureId> {
        self.get_named(name).map(GpuTexture::id)
    }

    /// Checks whether a named key is cached without allocating a `String` key.
    pub fn contains_named(&self, name: &str) -> bool {
        let lookup = TextureCacheKeyRef::Named(name);
        self.index_by_key.contains_key(&lookup as &dyn KeyLookup)
    }
}

fn estimate_texture_bytes(
    width: u32,
    height: u32,
    bytes_per_pixel: usize,
    has_mips: bool,
) -> usize {
    let mut w = width.max(1);
    let mut h = height.max(1);
    let mut total: usize = 0;
    let mip_levels = if has_mips { w.max(h).ilog2() + 1 } else { 1 };

    for _ in 0..mip_levels {
        let level_bytes = (w as usize)
            .saturating_mul(h as usize)
            .saturating_mul(bytes_per_pixel);
        total = total.saturating_add(level_bytes);
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::GpuConfig;

    fn solid_image(width: u32, height: u32, rgba: [u8; 4]) -> ImageData {
        let count = (width as usize) * (height as usize);
        let mut bytes = Vec::with_capacity(count * 4);
        for _ in 0..count {
            bytes.extend_from_slice(&rgba);
        }
        match ImageData::from_rgba(width, height, bytes) {
            Ok(img) => img,
            Err(err) => panic!("failed to construct solid image: {err}"),
        }
    }

    fn headless_context() -> Option<GpuContext> {
        GpuContext::new_headless(GpuConfig {
            backends: wgpu::Backends::all(),
            ..Default::default()
        })
        .ok()
    }

    #[test]
    fn estimate_rgba8_bytes_accounts_for_mip_chain() {
        assert_eq!(estimate_texture_bytes(4, 4, 4, false), 64);
        assert_eq!(estimate_texture_bytes(4, 4, 4, true), 64 + 16 + 4);
        assert_eq!(estimate_texture_bytes(1, 1, 4, true), 4);
    }

    #[test]
    fn enforces_lru_eviction_by_entry_count() {
        let Some(ctx) = headless_context() else {
            return;
        };

        let mut cache: TextureCache = TextureCache::new(2, 1024 * 1024);
        let img = solid_image(4, 4, [255, 0, 0, 255]);

        let id_a = match cache.insert_image(
            &ctx,
            TextureCacheKey::from("a"),
            &img,
            ColorSpace::Srgb,
            false,
        ) {
            Ok(id) => id,
            Err(err) => panic!("insert a failed: {err}"),
        };
        let id_b = match cache.insert_image(
            &ctx,
            TextureCacheKey::from(2u64),
            &img,
            ColorSpace::Linear,
            true,
        ) {
            Ok(id) => id,
            Err(err) => panic!("insert b failed: {err}"),
        };

        assert_eq!(cache.len(), 2);
        assert_eq!(
            cache.color_space(&TextureCacheKey::from("a")),
            Some(ColorSpace::Srgb)
        );
        assert_eq!(
            cache.color_space(&TextureCacheKey::from(2u64)),
            Some(ColorSpace::Linear)
        );
        assert_eq!(cache.has_mips(&TextureCacheKey::from(2u64)), Some(true));

        // Touch "a" via zero-allocation named lookup so key 2 becomes the least recently used entry.
        assert!(cache.contains_named("a"));
        assert_eq!(cache.get_named_id("a"), Some(id_a));
        assert_ne!(id_a, id_b);

        let id_c = match cache.insert_image(
            &ctx,
            TextureCacheKey::from("c"),
            &img,
            ColorSpace::Srgb,
            false,
        ) {
            Ok(id) => id,
            Err(err) => panic!("insert c failed: {err}"),
        };

        assert_eq!(cache.len(), 2);
        assert!(cache.contains_key(&TextureCacheKey::from("a")));
        assert!(!cache.contains_key(&TextureCacheKey::from(2u64)));
        assert_eq!(cache.get_id(&TextureCacheKey::from("c")), Some(id_c));

        let removed = cache.remove(&TextureCacheKey::from("a"));
        assert!(removed.is_some());
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.byte_size(), 64);

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.byte_size(), 0);
    }

    #[test]
    fn enforces_lru_eviction_by_byte_budget() {
        let Some(ctx) = headless_context() else {
            return;
        };

        // 4x4 RGBA8 = 64 bytes; budget of 128 bytes fits two textures.
        let mut cache: TextureCache<String> = TextureCache::new(16, 128);
        let small = solid_image(4, 4, [10, 20, 30, 255]);
        let large = solid_image(4, 8, [40, 50, 60, 255]); // 128 bytes

        assert!(
            cache
                .insert_image(&ctx, "first".to_owned(), &small, ColorSpace::Srgb, false)
                .is_ok()
        );
        assert!(
            cache
                .insert_image(&ctx, "second".to_owned(), &small, ColorSpace::Srgb, false)
                .is_ok()
        );
        assert_eq!(cache.byte_size(), 128);
        assert_eq!(cache.len(), 2);

        // Touch "first" so "second" is evicted first when "third" needs 64 bytes.
        assert!(cache.get("first").is_some());
        assert!(
            cache
                .insert_image(&ctx, "third".to_owned(), &small, ColorSpace::Srgb, false)
                .is_ok()
        );
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.byte_size(), 128);
        assert!(cache.contains_key("first"));
        assert!(!cache.contains_key("second"));
        assert!(cache.contains_key("third"));

        // Inserting a 128-byte texture evicts both 64-byte textures to stay within budget.
        assert!(
            cache
                .insert_image(&ctx, "large".to_owned(), &large, ColorSpace::Linear, false)
                .is_ok()
        );
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.byte_size(), 128);
        assert!(cache.contains_key("large"));
    }

    #[test]
    fn insert_texture_stores_prebuilt_texture_and_evicts_lru() {
        let Some(ctx) = headless_context() else {
            return;
        };

        let mut cache: TextureCache<String> = TextureCache::new(1, 1024);
        let Ok(tex_a) = GpuTexture::solid_1x1(&ctx, [1, 2, 3, 255], ColorSpace::Srgb, None) else {
            panic!("solid_1x1 failed");
        };
        let Ok(tex_b) = GpuTexture::solid_1x1(&ctx, [4, 5, 6, 255], ColorSpace::Linear, None)
        else {
            panic!("solid_1x1 failed");
        };
        let id_a = tex_a.id();
        let id_b = tex_b.id();

        assert_eq!(
            cache.insert_texture("a".to_owned(), tex_a, ColorSpace::Srgb, false),
            id_a
        );
        assert_eq!(cache.color_space("a"), Some(ColorSpace::Srgb));
        assert_eq!(cache.has_mips("a"), Some(false));
        assert_eq!(cache.byte_size(), 4);

        assert_eq!(
            cache.insert_texture("b".to_owned(), tex_b, ColorSpace::Linear, false),
            id_b
        );
        assert!(!cache.contains_key("a"));
        assert_eq!(cache.get_id("b"), Some(id_b));
        assert_eq!(cache.color_space("b"), Some(ColorSpace::Linear));
    }
}
