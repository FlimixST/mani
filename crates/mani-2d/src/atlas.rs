use std::sync::atomic::{AtomicU64, Ordering};

use glam::Vec2;
use mani_core::{DirtyTracker, Version};
use mani_gpu::{GpuContext, GpuTexture, TextureId};

use crate::error::Error2D;

static NEXT_ATLAS_ID: AtomicU64 = AtomicU64::new(1);

const BYTES_PER_PIXEL: usize = 4;

/// Monotonic identifier for a CPU-backed texture atlas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AtlasId(u64);

impl AtlasId {
    pub fn next() -> Self {
        Self(NEXT_ATLAS_ID.fetch_add(1, Ordering::Relaxed))
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Allocated rectangle in pixel coordinates inside an [`Atlas`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AtlasRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl AtlasRect {
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Top-left normalized UV coordinate for an atlas of `(atlas_width, atlas_height)`.
    #[inline]
    pub fn uv_min(self, atlas_width: u32, atlas_height: u32) -> Vec2 {
        let inv_w = if atlas_width > 0 {
            1.0 / atlas_width as f32
        } else {
            0.0
        };
        let inv_h = if atlas_height > 0 {
            1.0 / atlas_height as f32
        } else {
            0.0
        };
        Vec2::new(self.x as f32 * inv_w, self.y as f32 * inv_h)
    }

    /// Bottom-right normalized UV coordinate for an atlas of `(atlas_width, atlas_height)`.
    #[inline]
    pub fn uv_max(self, atlas_width: u32, atlas_height: u32) -> Vec2 {
        let inv_w = if atlas_width > 0 {
            1.0 / atlas_width as f32
        } else {
            0.0
        };
        let inv_h = if atlas_height > 0 {
            1.0 / atlas_height as f32
        } else {
            0.0
        };
        Vec2::new(
            self.x.saturating_add(self.width) as f32 * inv_w,
            self.y.saturating_add(self.height) as f32 * inv_h,
        )
    }
}

/// Half-open vertical row range `[y_min, y_max)` needing GPU upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirtyBand {
    pub y_min: u32,
    pub y_max: u32,
}

impl DirtyBand {
    #[inline]
    pub const fn row_count(self) -> u32 {
        self.y_max.saturating_sub(self.y_min)
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self {
            y_min: if self.y_min < other.y_min {
                self.y_min
            } else {
                other.y_min
            },
            y_max: if self.y_max > other.y_max {
                self.y_max
            } else {
                other.y_max
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Shelf {
    y: u32,
    height: u32,
    cursor_x: u32,
}

/// Shelf-packed RGBA8 CPU texture atlas with monotonic ID and dirty-band tracking.
#[derive(Debug)]
pub struct Atlas {
    id: AtlasId,
    width: u32,
    height: u32,
    padding: u32,
    pixels: Vec<u8>,
    shelves: Vec<Shelf>,
    next_shelf_y: u32,
    tracker: DirtyTracker,
    dirty_band: Option<DirtyBand>,
}

impl Atlas {
    /// Creates an RGBA8 atlas with 1px padding between entries to prevent filtering bleed.
    pub fn new(width: u32, height: u32) -> Result<Self, Error2D> {
        Self::with_padding(width, height, 1)
    }

    /// Creates an RGBA8 atlas with explicit pixel padding between packed rectangles.
    pub fn with_padding(width: u32, height: u32, padding: u32) -> Result<Self, Error2D> {
        if width == 0 || height == 0 {
            return Err(Error2D::InvalidDimensions { width, height });
        }
        let byte_len = checked_rgba_len(width, height)?;
        Ok(Self {
            id: AtlasId::next(),
            width,
            height,
            padding,
            pixels: vec![0u8; byte_len],
            shelves: Vec::new(),
            next_shelf_y: 0,
            tracker: DirtyTracker::new_dirty(),
            dirty_band: Some(DirtyBand {
                y_min: 0,
                y_max: height,
            }),
        })
    }

    #[inline]
    pub const fn id(&self) -> AtlasId {
        self.id
    }

    #[inline]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[inline]
    pub const fn version(&self) -> Version {
        self.tracker.version()
    }

    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.tracker.is_dirty()
    }

    #[inline]
    pub const fn needs_sync(&self, seen: Version) -> bool {
        self.tracker.needs_sync(seen)
    }

    #[inline]
    pub const fn dirty_band(&self) -> Option<DirtyBand> {
        self.dirty_band
    }

    #[inline]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Marks the atlas clean and clears the pending dirty band.
    pub fn mark_clean(&mut self) {
        self.dirty_band = None;
        self.tracker.mark_clean();
    }

    /// Returns the packed RGBA8 bytes covering `band`.
    pub fn band_bytes(&self, band: DirtyBand) -> &[u8] {
        let row_bytes = self.width as usize * BYTES_PER_PIXEL;
        let y_min = band.y_min.min(self.height);
        let y_max = band.y_max.min(self.height).max(y_min);
        let start = y_min as usize * row_bytes;
        let end = y_max as usize * row_bytes;
        &self.pixels[start..end]
    }

    /// Reserves a rectangle using best-height shelf packing.
    pub fn allocate(&mut self, width: u32, height: u32) -> Option<AtlasRect> {
        if width == 0 || height == 0 {
            return Some(AtlasRect::default());
        }
        let padded_w = width.checked_add(self.padding)?;
        let padded_h = height.checked_add(self.padding)?;
        if width > self.width || height > self.height {
            return None;
        }

        let mut best_shelf: Option<(usize, u32)> = None;
        for (idx, shelf) in self.shelves.iter().enumerate() {
            if shelf.height >= height && shelf.cursor_x.saturating_add(width) <= self.width {
                let waste = shelf.height - height;
                if best_shelf.is_none_or(|(_, best_waste)| waste < best_waste) {
                    best_shelf = Some((idx, waste));
                }
            }
        }

        if let Some((idx, _)) = best_shelf {
            let shelf = &mut self.shelves[idx];
            let rect = AtlasRect {
                x: shelf.cursor_x,
                y: shelf.y,
                width,
                height,
            };
            shelf.cursor_x = shelf.cursor_x.saturating_add(padded_w);
            return Some(rect);
        }

        if self.next_shelf_y.saturating_add(height) > self.height {
            return None;
        }

        let y = self.next_shelf_y;
        self.next_shelf_y = self.next_shelf_y.saturating_add(padded_h);
        self.shelves.push(Shelf {
            y,
            height,
            cursor_x: padded_w,
        });
        Some(AtlasRect {
            x: 0,
            y,
            width,
            height,
        })
    }

    /// Packs and copies an RGBA8 pixel block into the atlas.
    pub fn insert_rgba(
        &mut self,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<AtlasRect, Error2D> {
        let expected = checked_rgba_len(width, height)?;
        if rgba.len() != expected {
            return Err(Error2D::AtlasPixelLengthMismatch {
                expected,
                actual: rgba.len(),
            });
        }
        if width == 0 || height == 0 {
            return Ok(AtlasRect::default());
        }

        let rect = self
            .allocate(width, height)
            .ok_or(Error2D::AtlasFull { width, height })?;

        let src_row_bytes = width as usize * BYTES_PER_PIXEL;
        let dst_row_bytes = self.width as usize * BYTES_PER_PIXEL;
        for row in 0..height as usize {
            let src_start = row * src_row_bytes;
            let dst_y = rect.y as usize + row;
            let dst_start = dst_y * dst_row_bytes + rect.x as usize * BYTES_PER_PIXEL;
            self.pixels[dst_start..dst_start + src_row_bytes]
                .copy_from_slice(&rgba[src_start..src_start + src_row_bytes]);
        }

        self.mark_rows_dirty(rect.y, rect.y.saturating_add(rect.height));
        Ok(rect)
    }

    /// Packs and expands an 8-bit alpha mask into white RGBA8 `[255, 255, 255, a]`.
    pub fn insert_alpha(
        &mut self,
        width: u32,
        height: u32,
        alpha: &[u8],
    ) -> Result<AtlasRect, Error2D> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .ok_or(Error2D::InvalidDimensions { width, height })?;
        if alpha.len() != expected {
            return Err(Error2D::AtlasPixelLengthMismatch {
                expected,
                actual: alpha.len(),
            });
        }
        if width == 0 || height == 0 {
            return Ok(AtlasRect::default());
        }

        let rect = self
            .allocate(width, height)
            .ok_or(Error2D::AtlasFull { width, height })?;

        let dst_row_bytes = self.width as usize * BYTES_PER_PIXEL;
        for row in 0..height as usize {
            let src_row = &alpha[row * width as usize..(row + 1) * width as usize];
            let dst_y = rect.y as usize + row;
            let dst_start = dst_y * dst_row_bytes + rect.x as usize * BYTES_PER_PIXEL;
            let dst_row = &mut self.pixels[dst_start..dst_start + width as usize * BYTES_PER_PIXEL];
            for (px, &a) in dst_row
                .chunks_exact_mut(BYTES_PER_PIXEL)
                .zip(src_row.iter())
            {
                px[0] = 255;
                px[1] = 255;
                px[2] = 255;
                px[3] = a;
            }
        }

        self.mark_rows_dirty(rect.y, rect.y.saturating_add(rect.height));
        Ok(rect)
    }

    /// Clears all packed entries and zeroes the backing buffer.
    pub fn clear(&mut self) {
        self.pixels.fill(0);
        self.shelves.clear();
        self.next_shelf_y = 0;
        self.mark_rows_dirty(0, self.height);
    }

    /// Alias for [`Self::clear`] when recovering from atlas overflow.
    #[inline]
    pub fn reset(&mut self) {
        self.clear();
    }

    fn mark_rows_dirty(&mut self, y_min: u32, y_max: u32) {
        let clamped_min = y_min.min(self.height);
        let clamped_max = y_max.min(self.height);
        if clamped_max <= clamped_min {
            return;
        }
        let band = DirtyBand {
            y_min: clamped_min,
            y_max: clamped_max,
        };
        self.dirty_band = Some(match self.dirty_band {
            Some(existing) => existing.union(band),
            None => band,
        });
        self.tracker.mark_dirty();
    }
}

fn checked_rgba_len(width: u32, height: u32) -> Result<usize, Error2D> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(BYTES_PER_PIXEL))
        .ok_or(Error2D::InvalidDimensions { width, height })
}

/// GPU-backed RGBA8 texture synchronized incrementally from a CPU [`Atlas`].
#[derive(Debug)]
pub struct GpuAtlas {
    atlas_id: Option<AtlasId>,
    version: Version,
    texture: GpuTexture,
    label: String,
}

impl GpuAtlas {
    /// Creates a GPU atlas initialized with a 1x1 white fallback texture.
    pub fn new(ctx: &GpuContext, label: impl Into<String>) -> Self {
        let label = label.into();
        let raw = create_atlas_texture(ctx.device(), 1, 1, &label);
        ctx.queue().write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &raw,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255, 255, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        Self {
            atlas_id: None,
            version: Version::INITIAL,
            texture: GpuTexture::from_texture(raw),
            label,
        }
    }

    /// Uploads the dirty row band of `atlas`, or recreates the GPU texture when ID or size changes.
    ///
    /// Returns `true` when texture data was uploaded and `false` when already in sync.
    pub fn sync(&mut self, ctx: &GpuContext, atlas: &mut Atlas) -> bool {
        let size = atlas.size();
        let needs_recreate = self.atlas_id != Some(atlas.id()) || self.texture.size() != size;

        if needs_recreate {
            let raw = create_atlas_texture(ctx.device(), size.0, size.1, &self.label);
            upload_atlas_rows(ctx.queue(), &raw, size.0, 0, size.1, atlas.pixels());
            self.texture = GpuTexture::from_texture(raw);
            self.atlas_id = Some(atlas.id());
            self.version = atlas.version();
            atlas.mark_clean();
            return true;
        }

        if !atlas.needs_sync(self.version) {
            return false;
        }

        if let Some(band) = atlas.dirty_band() {
            let row_count = band.row_count();
            if row_count > 0
                && let Some(raw) = self.texture.raw_texture()
            {
                let bytes = atlas.band_bytes(band);
                upload_atlas_rows(ctx.queue(), raw, size.0, band.y_min, row_count, bytes);
            }
        }
        self.version = atlas.version();
        atlas.mark_clean();
        true
    }

    #[inline]
    pub fn texture(&self) -> &GpuTexture {
        &self.texture
    }

    #[inline]
    pub const fn texture_id(&self) -> TextureId {
        self.texture.id()
    }

    #[inline]
    pub fn view(&self) -> &wgpu::TextureView {
        self.texture.view()
    }

    #[inline]
    pub const fn size(&self) -> (u32, u32) {
        self.texture.size()
    }

    #[inline]
    pub const fn version(&self) -> Version {
        self.version
    }
}

fn create_atlas_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    label: &str,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn upload_atlas_rows(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    y_min: u32,
    row_count: u32,
    bytes: &[u8],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: 0,
                y: y_min,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width.saturating_mul(4)),
            rows_per_image: Some(row_count),
        },
        wgpu::Extent3d {
            width,
            height: row_count,
            depth_or_array_layers: 1,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shelf_packing_dirty_bands_and_overflow_reset() {
        let mut atlas = Atlas::with_padding(32, 32, 1).unwrap();
        let initial_id = atlas.id();
        assert_eq!(
            atlas.dirty_band(),
            Some(DirtyBand {
                y_min: 0,
                y_max: 32
            })
        );
        atlas.mark_clean();
        assert!(!atlas.is_dirty());
        assert_eq!(atlas.dirty_band(), None);

        let block_a = vec![255u8; 10 * 8 * 4];
        let rect_a = atlas.insert_rgba(10, 8, &block_a).unwrap();
        assert_eq!(rect_a.x, 0);
        assert_eq!(rect_a.y, 0);
        assert_eq!(atlas.dirty_band(), Some(DirtyBand { y_min: 0, y_max: 8 }));

        let version_a = atlas.version();
        atlas.mark_clean();

        // Second item fits on the same shelf with 1px padding.
        let alpha_b = vec![128u8; 12 * 6];
        let rect_b = atlas.insert_alpha(12, 6, &alpha_b).unwrap();
        assert_eq!(rect_b.x, 11);
        assert_eq!(rect_b.y, 0);
        assert_ne!(atlas.version(), version_a);
        assert_eq!(atlas.dirty_band(), Some(DirtyBand { y_min: 0, y_max: 6 }));

        // Overflow returns AtlasFull, and reset recovers capacity while keeping AtlasId.
        let oversized = vec![0u8; 32 * 25 * 4];
        assert!(matches!(
            atlas.insert_rgba(32, 25, &oversized),
            Err(Error2D::AtlasFull {
                width: 32,
                height: 25
            })
        ));

        atlas.reset();
        assert_eq!(atlas.id(), initial_id);
        let after_reset = atlas.insert_rgba(32, 25, &oversized).unwrap();
        assert_eq!(after_reset.x, 0);
        assert_eq!(after_reset.y, 0);
    }

    #[test]
    fn atlas_ids_are_monotonic_and_distinct() {
        let a = Atlas::new(16, 16).unwrap();
        let b = Atlas::new(16, 16).unwrap();
        assert!(b.id().raw() > a.id().raw());
    }

    #[test]
    fn gpu_atlas_sync_recreates_on_new_atlas_and_tracks_dirty_updates() {
        let Ok(ctx) = GpuContext::new_headless(mani_gpu::GpuConfig::default()) else {
            return;
        };

        let mut gpu_atlas = GpuAtlas::new(&ctx, "test_gpu_atlas");
        let fallback_id = gpu_atlas.texture_id();
        assert_eq!(gpu_atlas.size(), (1, 1));

        let mut atlas_a = Atlas::new(16, 16).unwrap();
        assert!(gpu_atlas.sync(&ctx, &mut atlas_a));
        let id_a = gpu_atlas.texture_id();
        assert_ne!(id_a, fallback_id);
        assert_eq!(gpu_atlas.size(), (16, 16));
        assert!(!gpu_atlas.sync(&ctx, &mut atlas_a));

        // Partial dirty-band upload keeps the same TextureId.
        let block = vec![255u8; 4 * 4 * 4];
        atlas_a.insert_rgba(4, 4, &block).unwrap();
        assert!(gpu_atlas.sync(&ctx, &mut atlas_a));
        assert_eq!(gpu_atlas.texture_id(), id_a);

        // Switching to a different AtlasId recreates the GPU texture with a fresh TextureId.
        let mut atlas_b = Atlas::new(16, 16).unwrap();
        assert!(gpu_atlas.sync(&ctx, &mut atlas_b));
        assert_ne!(gpu_atlas.texture_id(), id_a);
    }
}
