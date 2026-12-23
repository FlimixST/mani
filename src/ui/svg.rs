use std::collections::HashMap;
use std::fs;
use std::path::Path;

use resvg::tiny_skia::{Pixmap, Transform};
use resvg::usvg;
use thiserror::Error;

use super::atlas::{Atlas, AtlasRegion};

#[derive(Debug, Error)]
pub enum SvgError {
    #[error("invalid svg input or dimensions")]
    InvalidSvg,
    #[error("svg parse failed: {0}")]
    Parse(#[from] usvg::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("icon atlas is full")]
    AtlasFull,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum SvgKey {
    Memory {
        width: u16,
        height: u16,
        bytes: Vec<u8>,
    },
    File {
        width: u16,
        height: u16,
        path: String,
    },
    Raw {
        width: u16,
        height: u16,
        raw_id: u64,
    },
}

/// Rasterizes SVGs and raw RGBA icons into a shared straight-RGBA8 atlas.
pub struct SvgCache {
    pub atlas: Atlas,
    entries: HashMap<SvgKey, AtlasRegion>,
}

impl SvgCache {
    pub fn new(atlas_size: u32) -> Self {
        let size = atlas_size.max(128);
        Self {
            atlas: Atlas::new(size, size, 4),
            entries: HashMap::new(),
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.atlas.reset();
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn get_or_rasterize_memory(
        &mut self,
        svg_bytes: &[u8],
        width: u16,
        height: u16,
    ) -> Result<AtlasRegion, SvgError> {
        if svg_bytes.is_empty() || width == 0 || height == 0 {
            return Err(SvgError::InvalidSvg);
        }
        let key = SvgKey::Memory {
            width,
            height,
            bytes: svg_bytes.to_vec(),
        };
        if let Some(&cached) = self.entries.get(&key) {
            return Ok(cached);
        }

        let rgba = rasterize_svg(svg_bytes, width, height)?;
        self.insert_pixels(key, width, height, &rgba)
    }

    pub fn get_or_rasterize_file(
        &mut self,
        path: impl AsRef<Path>,
        width: u16,
        height: u16,
    ) -> Result<AtlasRegion, SvgError> {
        let path_str = path.as_ref().to_string_lossy().into_owned();
        if path_str.is_empty() || width == 0 || height == 0 {
            return Err(SvgError::InvalidSvg);
        }
        let key = SvgKey::File {
            width,
            height,
            path: path_str,
        };
        if let Some(&cached) = self.entries.get(&key) {
            return Ok(cached);
        }

        let bytes = fs::read(path.as_ref())?;
        let rgba = rasterize_svg(&bytes, width, height)?;
        self.insert_pixels(key, width, height, &rgba)
    }

    /// Uploads raw straight-RGBA8 pixels into the icon atlas under a caller key.
    pub fn insert_rgba(
        &mut self,
        key_id: u64,
        width: u16,
        height: u16,
        rgba: &[u8],
    ) -> Result<AtlasRegion, SvgError> {
        if width == 0 || height == 0 {
            return Err(SvgError::InvalidSvg);
        }
        if rgba.len() < (width as usize) * (height as usize) * 4 {
            return Err(SvgError::InvalidSvg);
        }
        let key = SvgKey::Raw {
            width,
            height,
            raw_id: key_id,
        };
        if let Some(&cached) = self.entries.get(&key) {
            return Ok(cached);
        }
        self.insert_pixels(key, width, height, rgba)
    }

    fn insert_pixels(
        &mut self,
        key: SvgKey,
        width: u16,
        height: u16,
        rgba: &[u8],
    ) -> Result<AtlasRegion, SvgError> {
        let region = self
            .atlas
            .allocate(u32::from(width), u32::from(height))
            .ok_or(SvgError::AtlasFull)?;
        self.atlas.blit(region, rgba, (width as usize) * 4);
        self.entries.insert(key, region);
        Ok(region)
    }
}

fn rasterize_svg(svg_bytes: &[u8], width: u16, height: u16) -> Result<Vec<u8>, SvgError> {
    let options = usvg::Options::default();
    let tree = usvg::Tree::from_data(svg_bytes, &options)?;
    let size = tree.size();
    let w = u32::from(width);
    let h = u32::from(height);
    let mut pixmap = Pixmap::new(w, h).ok_or(SvgError::InvalidSvg)?;

    let sx = if size.width() > 0.0 {
        (w as f32) / size.width()
    } else {
        1.0
    };
    let sy = if size.height() > 0.0 {
        (h as f32) / size.height()
    } else {
        1.0
    };
    let scale = sx.min(sy);
    let tx = ((w as f32) - size.width() * scale) * 0.5;
    let ty = ((h as f32) - size.height() * scale) * 0.5;
    let xform = Transform::from_scale(scale, scale).post_translate(tx, ty);
    resvg::render(&tree, xform, &mut pixmap.as_mut());

    // ui_quad.wgsl expects straight RGBA in the icon atlas.
    let mut out = pixmap.take();
    for px in out.as_chunks_mut::<4>().0 {
        let a = px[3];
        if a > 0 && a < 255 {
            let a_u32 = u32::from(a);
            px[0] = ((u32::from(px[0]) * 255 + a_u32 / 2) / a_u32).min(255) as u8;
            px[1] = ((u32::from(px[1]) * 255 + a_u32 / 2) / a_u32).min(255) as u8;
            px[2] = ((u32::from(px[2]) * 255 + a_u32 / 2) / a_u32).min(255) as u8;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svg_cache_rasterizes_inline_circle_and_distinguishes_sizes() {
        let mut cache = SvgCache::new(256);
        let svg_red = br##"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10" fill="#ff3366"/></svg>"##;
        let svg_blue = br##"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10" fill="#3366ff"/></svg>"##;

        let r1 = cache.get_or_rasterize_memory(svg_red, 24, 24).unwrap();
        let r2 = cache.get_or_rasterize_memory(svg_red, 24, 24).unwrap();
        let r3 = cache.get_or_rasterize_memory(svg_blue, 24, 24).unwrap();
        let r4 = cache.get_or_rasterize_memory(svg_red, 32, 32).unwrap();

        assert_eq!(r1.x, r2.x);
        assert_eq!(r1.y, r2.y);
        assert!(r1.x != r3.x || r1.y != r3.y);
        assert_eq!(r4.w, 32);

        let off = (((r1.y + 12) as usize) * (cache.atlas.width as usize) + (r1.x + 12) as usize) * 4;
        assert!(cache.atlas.pixels[off + 3] > 200);

        cache.clear();
        assert_eq!(cache.entry_count(), 0);
    }

    #[test]
    fn svg_cache_supports_css_style_and_clip_path() {
        let mut cache = SvgCache::new(256);
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">
            <defs>
                <style>.fill-accent { fill: #22cc88; }</style>
                <clipPath id="half"><rect x="0" y="0" width="16" height="32"/></clipPath>
            </defs>
            <rect class="fill-accent" x="0" y="0" width="32" height="32" clip-path="url(#half)"/>
        </svg>"##;

        let r = cache.get_or_rasterize_memory(svg, 32, 32).unwrap();
        let w = cache.atlas.width as usize;
        let left_off = (((r.y + 16) as usize) * w + (r.x + 8) as usize) * 4;
        let right_off = (((r.y + 16) as usize) * w + (r.x + 24) as usize) * 4;

        assert!(cache.atlas.pixels[left_off + 1] > 180);
        assert!(cache.atlas.pixels[left_off + 3] > 200);
        assert_eq!(cache.atlas.pixels[right_off + 3], 0);
    }

    #[test]
    fn svg_cache_preserves_aspect_ratio_and_centers() {
        let mut cache = SvgCache::new(256);
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24"><rect x="0" y="0" width="24" height="24" fill="#ffffff"/></svg>"##;

        let r = cache.get_or_rasterize_memory(svg, 48, 24).unwrap();
        let w = cache.atlas.width as usize;
        let margin_off = (((r.y + 12) as usize) * w + (r.x + 2) as usize) * 4;
        let center_off = (((r.y + 12) as usize) * w + (r.x + 24) as usize) * 4;
        assert_eq!(cache.atlas.pixels[margin_off + 3], 0);
        assert!(cache.atlas.pixels[center_off + 3] > 200);
    }
}
