use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use cosmic_text::{
    Attrs, Buffer, CacheKey, Family, FontSystem, Metrics, Shaping, SwashCache, SwashContent,
    Weight, Wrap,
};
use rustybuzz::ttf_parser::Tag as RbTag;
use swash::scale::{Render, ScaleContext, Source, StrikeWith};
use swash::zeno::{Format, Vector};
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

/// OpenType variation axis setting (e.g. `wght`, `wdth`, `opsz`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FontVariation {
    pub tag: [u8; 4],
    pub value: f32,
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
    font_bytes: Option<Arc<Vec<u8>>>,
    variations: Vec<FontVariation>,
}

/// Pure-Rust text shaper and glyph atlas backed by cosmic-text, rustybuzz, and swash.
pub struct FontAtlas {
    font_system: FontSystem,
    swash_cache: SwashCache,
    var_scale_ctx: ScaleContext,
    families: Vec<FaceEntry>,
    loaded_files: HashMap<String, (String, Weight, Arc<Vec<u8>>)>,
    pub atlas: Atlas,
    glyphs: HashMap<CacheKey, CachedGlyph>,
    var_glyphs: HashMap<(FontId, u16, u16, u8), CachedGlyph>,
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
            var_scale_ctx: ScaleContext::new(),
            families: Vec::new(),
            loaded_files: HashMap::new(),
            atlas: Atlas::new(size, size, 1),
            glyphs: HashMap::new(),
            var_glyphs: HashMap::new(),
            shaped_cache: HashMap::new(),
            next_color_key: 0x454D_4F4A_0000_0001,
        }
    }

    pub fn new_with_system_fonts(atlas_size: u32) -> Self {
        let size = atlas_size.max(256);
        Self {
            font_system: FontSystem::new(),
            swash_cache: SwashCache::new(),
            var_scale_ctx: ScaleContext::new(),
            families: Vec::new(),
            loaded_files: HashMap::new(),
            atlas: Atlas::new(size, size, 1),
            glyphs: HashMap::new(),
            var_glyphs: HashMap::new(),
            shaped_cache: HashMap::new(),
            next_color_key: 0x454D_4F4A_0000_0001,
        }
    }

    pub fn clear_cache(&mut self) {
        self.glyphs.clear();
        self.var_glyphs.clear();
        self.shaped_cache.clear();
        self.atlas.reset();
    }

    pub fn load_font_file(&mut self, path: impl AsRef<Path>) -> Result<FontId, FontError> {
        self.load_font_file_with_variations(path, &[])
    }

    pub fn load_font_file_with_weight(
        &mut self,
        path: impl AsRef<Path>,
        weight_override: Option<u16>,
    ) -> Result<FontId, FontError> {
        if let Some(w) = weight_override {
            let vars = [FontVariation {
                tag: *b"wght",
                value: f32::from(w),
            }];
            self.load_font_file_with_variations(path, &vars)
        } else {
            self.load_font_file_with_variations(path, &[])
        }
    }

    pub fn load_font_file_with_variations(
        &mut self,
        path: impl AsRef<Path>,
        variations: &[FontVariation],
    ) -> Result<FontId, FontError> {
        let key = path.as_ref().to_string_lossy().into_owned();
        if let Some((family, default_weight, bytes)) = self.loaded_files.get(&key).cloned() {
            let id = self.families.len() as FontId;
            let weight = weight_from_variations(variations).unwrap_or(default_weight);
            self.families.push(FaceEntry {
                family,
                weight,
                font_bytes: Some(bytes),
                variations: variations.to_vec(),
            });
            return Ok(id);
        }
        let bytes = fs::read(path.as_ref())?;
        let id = self.load_font_memory_with_variations(bytes, variations)?;
        if let Some(entry) = self.families.get(id as usize)
            && let Some(shared) = entry.font_bytes.as_ref()
        {
            self.loaded_files
                .insert(key, (entry.family.clone(), entry.weight, Arc::clone(shared)));
        }
        Ok(id)
    }

    pub fn load_font_memory(&mut self, bytes: Vec<u8>) -> Result<FontId, FontError> {
        self.load_font_memory_with_variations(bytes, &[])
    }

    pub fn load_font_memory_with_weight(
        &mut self,
        bytes: Vec<u8>,
        weight_override: Option<u16>,
    ) -> Result<FontId, FontError> {
        if let Some(w) = weight_override {
            let vars = [FontVariation {
                tag: *b"wght",
                value: f32::from(w),
            }];
            self.load_font_memory_with_variations(bytes, &vars)
        } else {
            self.load_font_memory_with_variations(bytes, &[])
        }
    }

    pub fn load_font_memory_with_variations(
        &mut self,
        bytes: Vec<u8>,
        variations: &[FontVariation],
    ) -> Result<FontId, FontError> {
        if bytes.is_empty() {
            return Err(FontError::LoadFailed);
        }
        let shared = Arc::new(bytes);
        let db_source: Arc<dyn AsRef<[u8]> + Send + Sync> = shared.clone();
        let ids = self
            .font_system
            .db_mut()
            .load_font_source(cosmic_text::fontdb::Source::Binary(db_source));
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
            weight: weight_from_variations(variations).unwrap_or(face_weight),
            font_bytes: Some(shared),
            variations: variations.to_vec(),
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
        let px_key = px_size.max(1);
        let px = f32::from(px_key);
        let line_height = px * 1.2;
        if utf8.is_empty() {
            return TextBounds {
                width: 0.0,
                height: line_height,
            };
        }

        let cache_key = (font_id, px_key, hash_text(utf8));
        if let Some(cached) = self.shaped_cache.get(&cache_key)
            && cached.atlas_generation == self.atlas.generation
        {
            return TextBounds {
                width: cached.advance,
                height: line_height,
            };
        }

        if let Some(width) = self.measure_variable_text(font_id, px, utf8) {
            return TextBounds {
                width,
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

        let ox = origin_x.round();
        let oy = origin_y.round();

        if let Some(cached) = self.shaped_cache.get(&cache_key)
            && cached.atlas_generation == atlas_gen
            && (!cached.has_color || cached.color_atlas_generation == color_gen)
        {
            out.reserve(cached.glyphs.len());
            for g in &cached.glyphs {
                out.push(PositionedGlyph {
                    x: ox + g.x,
                    y: oy + g.y,
                    ..*g
                });
            }
            return cached.advance;
        }

        if let Some((advance, relative_glyphs, has_color)) =
            self.layout_variable_text(font_id, px_key, utf8, svgs.as_deref_mut())
        {
            out.reserve(relative_glyphs.len());
            for rel in &relative_glyphs {
                out.push(PositionedGlyph {
                    x: ox + rel.x,
                    y: oy + rel.y,
                    ..*rel
                });
            }
            let final_color_gen = svgs.as_ref().map_or(0, |s| s.atlas.generation);
            if self.shaped_cache.len() >= SHAPED_CACHE_MAX {
                self.shaped_cache.clear();
            }
            self.shaped_cache.insert(
                cache_key,
                CachedRun {
                    advance,
                    atlas_generation: self.atlas.generation,
                    color_atlas_generation: final_color_gen,
                    has_color,
                    glyphs: relative_glyphs,
                },
            );
            return advance;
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
                    x: ox + rel.x,
                    y: oy + rel.y,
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

    fn measure_variable_text(&self, font_id: FontId, px: f32, utf8: &str) -> Option<f32> {
        let entry = self.families.get(font_id as usize)?;
        if entry.variations.is_empty() {
            return None;
        }
        let bytes = entry.font_bytes.as_ref()?;
        let mut face = rustybuzz::Face::from_slice(bytes, 0)?;
        let rb_vars: Vec<rustybuzz::Variation> = entry
            .variations
            .iter()
            .map(|v| rustybuzz::Variation {
                tag: RbTag::from_bytes(&v.tag),
                value: v.value,
            })
            .collect();
        face.set_variations(&rb_vars);

        let mut buf = rustybuzz::UnicodeBuffer::new();
        buf.push_str(utf8);
        let glyph_buf = rustybuzz::shape(&face, &[], buf);
        if glyph_buf.glyph_infos().iter().any(|info| info.glyph_id == 0) {
            return None;
        }

        let upem = face.units_per_em().max(1) as f32;
        let scale = px / upem;
        let width: f32 = glyph_buf
            .glyph_positions()
            .iter()
            .map(|pos| (pos.x_advance as f32) * scale)
            .sum();
        Some(width)
    }

    fn layout_variable_text(
        &mut self,
        font_id: FontId,
        px_size: u16,
        utf8: &str,
        mut svgs: Option<&mut SvgCache>,
    ) -> Option<(f32, Vec<PositionedGlyph>, bool)> {
        let (bytes, variations) = {
            let entry = self.families.get(font_id as usize)?;
            if entry.variations.is_empty() {
                return None;
            }
            let bytes = Arc::clone(entry.font_bytes.as_ref()?);
            (bytes, entry.variations.clone())
        };

        let mut face = rustybuzz::Face::from_slice(&bytes, 0)?;
        let rb_vars: Vec<rustybuzz::Variation> = variations
            .iter()
            .map(|v| rustybuzz::Variation {
                tag: RbTag::from_bytes(&v.tag),
                value: v.value,
            })
            .collect();
        face.set_variations(&rb_vars);

        let mut buf = rustybuzz::UnicodeBuffer::new();
        buf.push_str(utf8);
        let glyph_buf = rustybuzz::shape(&face, &[], buf);
        let infos = glyph_buf.glyph_infos();
        // Fall back to cosmic-text when any glyph is missing in this face (e.g. emoji or CJK).
        if infos.iter().any(|info| info.glyph_id == 0) {
            return None;
        }

        let px = f32::from(px_size);
        let line_height = px * 1.2;
        let upem = face.units_per_em().max(1) as f32;
        let scale = px / upem;
        let asc = f32::from(face.ascender()) * scale;
        let desc = f32::from(face.descender()) * scale;
        let baseline_y = ((line_height - (asc - desc)) * 0.5 + asc).round();

        let positions = glyph_buf.glyph_positions();
        let mut pen_x = 0.0f32;
        let mut out = Vec::with_capacity(infos.len());
        let mut has_color = false;

        for (info, pos) in infos.iter().zip(positions.iter()) {
            let glyph_id = u16::try_from(info.glyph_id).ok()?;
            let exact_x = pen_x + (pos.x_offset as f32) * scale;
            let ix = exact_x.floor();
            let subpx_bin = ((exact_x - ix) * 4.0).floor().clamp(0.0, 3.0) as u8;
            let cached = self.get_or_rasterize_variable(
                font_id,
                px_size,
                glyph_id,
                subpx_bin,
                &bytes,
                &variations,
                svgs.as_deref_mut(),
            );
            if let Some(g) = cached
                && g.has_bitmap
            {
                if g.is_color {
                    has_color = true;
                }
                let gx = ix + g.bearing_x;
                let gy = (baseline_y - (pos.y_offset as f32) * scale).round() - g.bearing_y;
                out.push(PositionedGlyph {
                    x: gx,
                    y: gy,
                    w: g.region.w as f32,
                    h: g.region.h as f32,
                    uv: g.region.uv,
                    is_color: g.is_color,
                });
            }
            pen_x += (pos.x_advance as f32) * scale;
        }

        Some((pen_x, out, has_color))
    }

    #[allow(clippy::too_many_arguments)]
    fn get_or_rasterize_variable(
        &mut self,
        font_id: FontId,
        px_size: u16,
        glyph_id: u16,
        subpx_bin: u8,
        bytes: &[u8],
        variations: &[FontVariation],
        svgs: Option<&mut SvgCache>,
    ) -> Option<CachedGlyph> {
        let color_gen = svgs.as_ref().map_or(0, |s| s.atlas.generation);
        let key = (font_id, px_size, glyph_id, subpx_bin);
        if let Some(&cached) = self.var_glyphs.get(&key)
            && (!cached.is_color || cached.color_atlas_generation == color_gen)
        {
            return Some(cached);
        }

        let font_ref = swash::FontRef::from_index(bytes, 0)?;
        let swash_vars: Vec<(swash::Tag, f32)> = variations
            .iter()
            .map(|v| (swash::tag_from_bytes(&v.tag), v.value))
            .collect();
        // swash uses smooth vertical-only hinting with linear metrics,
        // keeping x-height crisp while matching rustybuzz horizontal advances.
        let mut scaler = self
            .var_scale_ctx
            .builder(font_ref)
            .size(f32::from(px_size))
            .hint(true)
            .variations(swash_vars.iter().copied())
            .build();

        let subpx_x = f32::from(subpx_bin) * 0.25;
        let image = Render::new(&[
            Source::ColorOutline(0),
            Source::ColorBitmap(StrikeWith::BestFit),
            Source::Outline,
        ])
        .format(Format::Alpha)
        .offset(Vector::new(subpx_x, 0.0))
        .render(&mut scaler, glyph_id)?;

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
            self.var_glyphs.insert(key, empty);
            return Some(empty);
        }

        let cached = match image.content {
            swash::scale::image::Content::Mask => {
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
            swash::scale::image::Content::Color => {
                let svgs = svgs?;
                let raw_key = self.next_color_key;
                self.next_color_key += 1;
                let region = svgs
                    .insert_rgba(raw_key, w as u16, h as u16, &image.data)
                    .ok()?;
                CachedGlyph {
                    region,
                    bearing_x: image.placement.left as f32,
                    bearing_y: image.placement.top as f32,
                    has_bitmap: true,
                    is_color: true,
                    color_atlas_generation: svgs.atlas.generation,
                }
            }
            swash::scale::image::Content::SubpixelMask => {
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

        self.var_glyphs.insert(key, cached);
        Some(cached)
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
                let region = svgs
                    .insert_rgba(raw_key, w as u16, h as u16, &image.data)
                    .ok()?;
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

fn weight_from_variations(variations: &[FontVariation]) -> Option<Weight> {
    variations.iter().find(|v| &v.tag == b"wght").map(|v| {
        let w = v.value.round().clamp(100.0, 1000.0) as u16;
        Weight(w)
    })
}
