use std::collections::HashMap;
use std::fs;
use std::path::Path;

use cosmic_text::{
    Attrs, Buffer, CacheKey, Family, FontSystem, Metrics, Shaping, SwashCache, SwashContent,
    Weight, Wrap,
};
use thiserror::Error;

use super::atlas::{Atlas, AtlasRegion};
use super::svg::SvgCache;

pub type FontId = u16;

#[derive(Debug, Error)]
pub enum FontError {
    #[error("failed to load font")]
    LoadFailed,
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FontMetrics {
    pub ascender: f32,
    pub descender: f32,
    pub line_height: f32,
}

#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PositionedGlyph {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub uv: [f32; 4],
    pub is_color: bool,
}

#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct TextBounds {
    pub width: f32,
    pub height: f32,
}

#[derive(Copy, Clone)]
struct CachedGlyph {
    region: AtlasRegion,
    bearing_x: f32,
    bearing_y: f32,
    has_bitmap: bool,
    is_color: bool,
    color_atlas_generation: u64,
}

const SHAPED_CACHE_MAX: usize = 1024;

#[derive(Clone)]
struct CachedRun {
    advance: f32,
    atlas_generation: u64,
    color_atlas_generation: u64,
    has_color: bool,
    glyphs: Vec<PositionedGlyph>,
}

fn hash_text(utf8: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in utf8.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[derive(Clone)]
struct FaceEntry {
    family: String,
    weight: Weight,
}

/// Pure-Rust text shaper and glyph atlas backed by cosmic-text and swash.
pub struct FontAtlas {
    font_system: FontSystem,
    swash_cache: SwashCache,
    families: Vec<FaceEntry>,
    loaded_files: HashMap<String, (String, Weight)>,
    pub atlas: Atlas,
    glyphs: HashMap<CacheKey, CachedGlyph>,
    shaped_cache: HashMap<(FontId, u16, u64), CachedRun>,
    next_color_key: u64,
}

impl FontAtlas {
    pub fn new(atlas_size: u32) -> Self {
        let size = atlas_size.max(256);
        let font_system = FontSystem::new_with_fonts(std::iter::empty());
        Self {
            font_system,
            swash_cache: SwashCache::new(),
            families: Vec::new(),
            loaded_files: HashMap::new(),
            atlas: Atlas::new(size, size, 1),
            glyphs: HashMap::new(),
            shaped_cache: HashMap::new(),
            next_color_key: 0x454D_4F4A_0000_0001,
        }
    }

    pub fn new_with_system_fonts(atlas_size: u32) -> Self {
        let size = atlas_size.max(256);
        Self {
            font_system: FontSystem::new(),
            swash_cache: SwashCache::new(),
            families: Vec::new(),
            loaded_files: HashMap::new(),
            atlas: Atlas::new(size, size, 1),
            glyphs: HashMap::new(),
            shaped_cache: HashMap::new(),
            next_color_key: 0x454D_4F4A_0000_0001,
        }
    }

    pub fn clear_cache(&mut self) {
        self.glyphs.clear();
        self.shaped_cache.clear();
        self.atlas.reset();
    }

    pub fn load_font_file(&mut self, path: impl AsRef<Path>) -> Result<FontId, FontError> {
        self.load_font_file_with_weight(path, None)
    }

    pub fn load_font_file_with_weight(
        &mut self,
        path: impl AsRef<Path>,
        weight_override: Option<u16>,
    ) -> Result<FontId, FontError> {
        let key = path.as_ref().to_string_lossy().into_owned();
        if let Some((family, default_weight)) = self.loaded_files.get(&key).cloned() {
            let id = self.families.len() as FontId;
            let weight = weight_override.map(Weight).unwrap_or(default_weight);
            self.families.push(FaceEntry { family, weight });
            return Ok(id);
        }
        let bytes = fs::read(path.as_ref())?;
        let id = self.load_font_memory_with_weight(bytes, weight_override)?;
        if let Some(entry) = self.families.get(id as usize) {
            self.loaded_files
                .insert(key, (entry.family.clone(), entry.weight));
        }
        Ok(id)
    }

    pub fn load_font_memory(&mut self, bytes: Vec<u8>) -> Result<FontId, FontError> {
        self.load_font_memory_with_weight(bytes, None)
    }

    pub fn load_font_memory_with_weight(
        &mut self,
        bytes: Vec<u8>,
        weight_override: Option<u16>,
    ) -> Result<FontId, FontError> {
        if bytes.is_empty() {
            return Err(FontError::LoadFailed);
        }
        let ids = self.font_system.db_mut().load_font_source(
            cosmic_text::fontdb::Source::Binary(std::sync::Arc::new(bytes)),
        );
        let face_id = *ids.first().ok_or(FontError::LoadFailed)?;
        let (family_name, face_weight) = self
            .font_system
            .db()
            .face(face_id)
            .map(|face| {
                let name = face
                    .families
                    .first()
                    .map(|(n, _)| n.clone())
                    .unwrap_or_default();
                (name, Weight(face.weight.0))
            })
            .unwrap_or_else(|| (String::new(), Weight::NORMAL));

        let id = self.families.len() as FontId;
        self.families.push(FaceEntry {
            family: family_name,
            weight: weight_override.map(Weight).unwrap_or(face_weight),
        });
        Ok(id)
    }

    pub fn metrics(&self, _font_id: FontId, px_size: u16) -> FontMetrics {
        let px = f32::from(px_size.max(1));
        FontMetrics {
            ascender: px * 0.8,
            descender: -px * 0.2,
            line_height: px * 1.2,
        }
    }

    pub fn measure_text(&mut self, font_id: FontId, px_size: u16, utf8: &str) -> TextBounds {
        let px = f32::from(px_size.max(1));
        let line_height = px * 1.2;
        if utf8.is_empty() {
            return TextBounds {
                width: 0.0,
                height: line_height,
            };
        }

        let mut buffer = self.shape_line(font_id, px, line_height, utf8);
        let mut width = 0.0f32;
        for run in buffer.layout_runs() {
            width = width.max(run.line_w);
        }
        buffer.set_size(&mut self.font_system, None, None);
        TextBounds {
            width,
            height: line_height,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layout_text_with_color(
        &mut self,
        font_id: FontId,
        px_size: u16,
        origin_x: f32,
        origin_y: f32,
        utf8: &str,
        mut svgs: Option<&mut SvgCache>,
        out: &mut Vec<PositionedGlyph>,
    ) -> f32 {
        if utf8.is_empty() {
            return 0.0;
        }
        let px_key = px_size.max(1);
        let cache_key = (font_id, px_key, hash_text(utf8));
        let atlas_gen = self.atlas.generation;
        let color_gen = svgs.as_ref().map_or(0, |s| s.atlas.generation);

        if let Some(cached) = self.shaped_cache.get(&cache_key)
            && cached.atlas_generation == atlas_gen
            && (!cached.has_color || cached.color_atlas_generation == color_gen)
        {
            out.reserve(cached.glyphs.len());
            for g in &cached.glyphs {
                out.push(PositionedGlyph {
                    x: origin_x + g.x,
                    y: origin_y + g.y,
                    ..*g
                });
            }
            return cached.advance;
        }

        let px = f32::from(px_key);
        let line_height = px * 1.2;
        let buffer = self.shape_line(font_id, px, line_height, utf8);

        let mut max_advance = 0.0f32;
        let mut relative_glyphs = Vec::new();
        let mut has_color = false;
        for run in buffer.layout_runs() {
            max_advance = max_advance.max(run.line_w);
            let baseline_y = run.line_y;
            for glyph in run.glyphs.iter() {
                let physical = glyph.physical((0.0, baseline_y), 1.0);
                let cached = match self.get_or_rasterize(physical.cache_key, svgs.as_deref_mut()) {
                    Some(g) => g,
                    None => continue,
                };
                if !cached.has_bitmap {
                    continue;
                }
                if cached.is_color {
                    has_color = true;
                }
                let rel = PositionedGlyph {
                    x: (physical.x as f32) + cached.bearing_x,
                    y: (physical.y as f32) - cached.bearing_y,
                    w: cached.region.w as f32,
                    h: cached.region.h as f32,
                    uv: cached.region.uv,
                    is_color: cached.is_color,
                };
                out.push(PositionedGlyph {
                    x: origin_x + rel.x,
                    y: origin_y + rel.y,
                    ..rel
                });
                relative_glyphs.push(rel);
            }
        }

        let final_color_gen = svgs.as_ref().map_or(0, |s| s.atlas.generation);
        if self.shaped_cache.len() >= SHAPED_CACHE_MAX {
            self.shaped_cache.clear();
        }
        self.shaped_cache.insert(
            cache_key,
            CachedRun {
                advance: max_advance,
                atlas_generation: self.atlas.generation,
                color_atlas_generation: final_color_gen,
                has_color,
                glyphs: relative_glyphs,
            },
        );
        max_advance
    }

    fn shape_line(&mut self, font_id: FontId, px: f32, line_height: f32, utf8: &str) -> Buffer {
        let mut buffer = Buffer::new(&mut self.font_system, Metrics::new(px, line_height));
        buffer.set_wrap(&mut self.font_system, Wrap::None);
        let attrs = match self.families.get(font_id as usize) {
            Some(entry) if !entry.family.is_empty() => Attrs::new()
                .family(Family::Name(entry.family.as_str()))
                .weight(entry.weight),
            Some(entry) => Attrs::new().weight(entry.weight),
            None => Attrs::new(),
        };
        buffer.set_text(&mut self.font_system, utf8, &attrs, Shaping::Advanced);
        buffer.shape_until_scroll(&mut self.font_system, false);
        buffer
    }

    fn get_or_rasterize(
        &mut self,
        key: CacheKey,
        svgs: Option<&mut SvgCache>,
    ) -> Option<CachedGlyph> {
        let color_gen = svgs.as_ref().map_or(0, |s| s.atlas.generation);
        if let Some(&cached) = self.glyphs.get(&key)
            && (!cached.is_color || cached.color_atlas_generation == color_gen)
        {
            return Some(cached);
        }

        let image = self
            .swash_cache
            .get_image_uncached(&mut self.font_system, key)?;

        let w = image.placement.width;
        let h = image.placement.height;
        if w == 0 || h == 0 {
            let empty = CachedGlyph {
                region: AtlasRegion::default(),
                bearing_x: 0.0,
                bearing_y: 0.0,
                has_bitmap: false,
                is_color: false,
                color_atlas_generation: 0,
            };
            self.glyphs.insert(key, empty);
            return Some(empty);
        }

        let cached = match image.content {
            SwashContent::Mask => {
                let region = self.atlas.allocate(w, h)?;
                self.atlas.blit(region, &image.data, w as usize);
                CachedGlyph {
                    region,
                    bearing_x: image.placement.left as f32,
                    bearing_y: image.placement.top as f32,
                    has_bitmap: true,
                    is_color: false,
                    color_atlas_generation: 0,
                }
            }
            SwashContent::Color => {
                let svgs = svgs?;
                let raw_key = self.next_color_key;
                self.next_color_key += 1;
                let region = svgs.insert_rgba(raw_key, w as u16, h as u16, &image.data).ok()?;
                CachedGlyph {
                    region,
                    bearing_x: image.placement.left as f32,
                    bearing_y: image.placement.top as f32,
                    has_bitmap: true,
                    is_color: true,
                    color_atlas_generation: svgs.atlas.generation,
                }
            }
            SwashContent::SubpixelMask => {
                let mut alpha = Vec::with_capacity((w as usize) * (h as usize));
                for &[r, g, b, _] in image.data.as_chunks::<4>().0 {
                    let avg = (u16::from(r) + u16::from(g) + u16::from(b)) / 3;
                    alpha.push(avg as u8);
                }
                let region = self.atlas.allocate(w, h)?;
                self.atlas.blit(region, &alpha, w as usize);
                CachedGlyph {
                    region,
                    bearing_x: image.placement.left as f32,
                    bearing_y: image.placement.top as f32,
                    has_bitmap: true,
                    is_color: false,
                    color_atlas_generation: 0,
                }
            }
        };

        self.glyphs.insert(key, cached);
        Some(cached)
    }
}
