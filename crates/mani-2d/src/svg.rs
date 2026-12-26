use std::collections::HashMap;
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};

use resvg::tiny_skia;
use resvg::usvg;

use crate::atlas::{Atlas, AtlasRect};
use crate::error::Error2D;

/// Cache key combining SVG payload hash, byte length, and target pixel size.
///
/// Avoids cloning the full SVG byte buffer on every lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SvgKey {
    content_hash: u64,
    content_len: usize,
    width: u32,
    height: u32,
}

impl SvgKey {
    fn new(svg_bytes: &[u8], width: u32, height: u32) -> Self {
        let mut hasher = DefaultHasher::new();
        svg_bytes.hash(&mut hasher);
        Self {
            content_hash: hasher.finish(),
            content_len: svg_bytes.len(),
            width,
            height,
        }
    }
}

/// Rasterizes SVG documents via `resvg` and caches them inside an [`Atlas`].
pub struct SvgCache {
    atlas: Atlas,
    entries: HashMap<SvgKey, AtlasRect>,
    options: usvg::Options<'static>,
}

impl fmt::Debug for SvgCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SvgCache")
            .field("atlas_id", &self.atlas.id())
            .field("atlas_size", &self.atlas.size())
            .field("entry_count", &self.entries.len())
            .finish()
    }
}

impl SvgCache {
    pub fn new(atlas_width: u32, atlas_height: u32) -> Result<Self, Error2D> {
        let atlas = Atlas::new(atlas_width, atlas_height)?;
        Ok(Self {
            atlas,
            entries: HashMap::new(),
            options: usvg::Options::default(),
        })
    }

    #[inline]
    pub fn atlas(&self) -> &Atlas {
        &self.atlas
    }

    #[inline]
    pub fn atlas_mut(&mut self) -> &mut Atlas {
        &mut self.atlas
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.atlas.clear();
    }

    /// Returns the cached [`AtlasRect`] for `svg_bytes` at `width x height`, rasterizing on miss.
    pub fn get_or_rasterize(
        &mut self,
        svg_bytes: &[u8],
        width: u32,
        height: u32,
    ) -> Result<AtlasRect, Error2D> {
        if width == 0 || height == 0 {
            return Err(Error2D::InvalidDimensions { width, height });
        }

        let key = SvgKey::new(svg_bytes, width, height);
        if let Some(&rect) = self.entries.get(&key) {
            return Ok(rect);
        }

        let rgba = rasterize_svg_with_options(svg_bytes, width, height, &self.options)?;
        let rect = match self.atlas.insert_rgba(width, height, &rgba) {
            Ok(rect) => rect,
            Err(Error2D::AtlasFull { .. }) => {
                self.clear();
                self.atlas.insert_rgba(width, height, &rgba)?
            }
            Err(err) => return Err(err),
        };

        self.entries.insert(key, rect);
        Ok(rect)
    }

    /// Rasterizes `svg_bytes` directly to straight-alpha RGBA8 without touching the cache.
    pub fn rasterize_to_rgba(
        svg_bytes: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, Error2D> {
        rasterize_svg_with_options(svg_bytes, width, height, &usvg::Options::default())
    }
}

fn rasterize_svg_with_options(
    svg_bytes: &[u8],
    width: u32,
    height: u32,
    options: &usvg::Options<'_>,
) -> Result<Vec<u8>, Error2D> {
    if width == 0 || height == 0 {
        return Err(Error2D::InvalidDimensions { width, height });
    }

    let tree =
        usvg::Tree::from_data(svg_bytes, options).map_err(|e| Error2D::SvgParse(e.to_string()))?;

    let mut pixmap = tiny_skia::Pixmap::new(width, height).ok_or(Error2D::SvgRenderFailed)?;
    let tree_size = tree.size();
    let scale_x = if tree_size.width() > 0.0 {
        width as f32 / tree_size.width()
    } else {
        1.0
    };
    let scale_y = if tree_size.height() > 0.0 {
        height as f32 / tree_size.height()
    } else {
        1.0
    };
    let transform = tiny_skia::Transform::from_scale(scale_x, scale_y);
    resvg::render(&tree, transform, &mut pixmap.as_mut());

    // Convert tiny-skia premultiplied RGBA8 into straight RGBA8 so atlas entries match ImageData.
    let premul = pixmap.data();
    let mut straight = vec![0u8; premul.len()];
    for (src, dst) in premul.chunks_exact(4).zip(straight.chunks_exact_mut(4)) {
        let a = src[3];
        if a == 0 {
            dst.fill(0);
        } else if a == 255 {
            dst.copy_from_slice(src);
        } else {
            let a_u16 = u16::from(a);
            dst[0] = u8::try_from((u16::from(src[0]) * 255 / a_u16).min(255)).unwrap_or(255);
            dst[1] = u8::try_from((u16::from(src[1]) * 255 / a_u16).min(255)).unwrap_or(255);
            dst[2] = u8::try_from((u16::from(src[2]) * 255 / a_u16).min(255)).unwrap_or(255);
            dst[3] = a;
        }
    }

    Ok(straight)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">
        <rect x="0" y="0" width="16" height="16" fill="#ff0000"/>
    </svg>"##;

    #[test]
    fn svg_cache_rasterizes_and_reuses_entries() {
        let mut cache = SvgCache::new(64, 64).unwrap();
        let rect_a = cache.get_or_rasterize(TEST_SVG, 16, 16).unwrap();
        assert_eq!(rect_a.width, 16);
        assert_eq!(rect_a.height, 16);
        assert_eq!(cache.len(), 1);

        let version_after_first = cache.atlas().version();
        let rect_b = cache.get_or_rasterize(TEST_SVG, 16, 16).unwrap();
        assert_eq!(rect_a, rect_b);
        assert_eq!(cache.atlas().version(), version_after_first);

        // First pixel of the filled red rect should be opaque red.
        let pixels = cache.atlas().pixels();
        assert_eq!(pixels[0], 255);
        assert_eq!(pixels[1], 0);
        assert_eq!(pixels[2], 0);
        assert_eq!(pixels[3], 255);
    }

    #[test]
    fn svg_cache_rejects_invalid_svg_and_zero_size() {
        let mut cache = SvgCache::new(64, 64).unwrap();
        assert!(matches!(
            cache.get_or_rasterize(TEST_SVG, 0, 16),
            Err(Error2D::InvalidDimensions { .. })
        ));
        assert!(matches!(
            cache.get_or_rasterize(b"not-an-svg", 16, 16),
            Err(Error2D::SvgParse(_))
        ));
    }
}
