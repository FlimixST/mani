use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use cosmic_text::{
    Attrs, Buffer, CacheKey, Family, FontSystem, Metrics, Shaping, Stretch, Style, SwashCache,
    SwashContent, Weight, Wrap,
};
use glam::Vec2;
use rustybuzz::ttf_parser::Tag as RbTag;
use swash::scale::{Render, ScaleContext, Source, StrikeWith, image::Content as SwashImageContent};
use swash::zeno::{Format as ZenoFormat, Vector as ZenoVector};

use crate::atlas::{Atlas, AtlasRect};
use crate::error::Error2D;

const DEFAULT_TEXT_CACHE_MAX: usize = 1024;
const FONT_WEIGHT_MIN: u16 = 100;
const FONT_WEIGHT_MAX: u16 = 900;
const FONT_WEIGHT_DEFAULT: u16 = 400;
const VARIATION_AXES_MAX: usize = 16;

/// OpenType variation axis setting (for example `wght`, `wdth`, `opsz`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FontVariation {
    pub tag: [u8; 4],
    pub value: f32,
}

impl FontVariation {
    #[inline]
    pub const fn new(tag: [u8; 4], value: f32) -> Self {
        Self { tag, value }
    }

    #[inline]
    pub const fn weight(weight: f32) -> Self {
        Self {
            tag: *b"wght",
            value: weight,
        }
    }
}

/// Styling parameters for text shaping and layout.
#[derive(Debug, Clone, PartialEq)]
pub struct TextStyle {
    pub font_size: f32,
    pub line_height: f32,
    pub max_width: Option<f32>,
    pub weight: u16,
    pub italic: bool,
    pub family: Option<String>,
    pub variations: Vec<FontVariation>,
}

impl TextStyle {
    /// Returns the numeric weight clamped to the valid CSS/OpenType range 100..=900.
    #[inline]
    pub const fn clamped_weight(&self) -> u16 {
        if self.weight < FONT_WEIGHT_MIN {
            FONT_WEIGHT_MIN
        } else if self.weight > FONT_WEIGHT_MAX {
            FONT_WEIGHT_MAX
        } else {
            self.weight
        }
    }
}

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            font_size: 16.0,
            line_height: 20.0,
            max_width: None,
            weight: FONT_WEIGHT_DEFAULT,
            italic: false,
            family: None,
            variations: Vec::new(),
        }
    }
}

/// Measured layout bounds for a shaped text run.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TextMetrics {
    pub width: f32,
    pub height: f32,
    pub line_count: usize,
}

/// Positioned glyph entry referencing an [`AtlasRect`] in [`FontAtlas`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlyphPlacement {
    pub rect: AtlasRect,
    pub offset: Vec2,
    pub size: Vec2,
    pub is_color: bool,
}

/// Shaped and rasterized text run ready to emit into a [`crate::UiDrawList`].
#[derive(Debug, Clone, PartialEq)]
pub struct ShapedText {
    pub glyphs: Vec<GlyphPlacement>,
    pub metrics: TextMetrics,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TextCacheKey {
    text: String,
    font_size_tenths: u32,
    line_height_tenths: u32,
    max_width_tenths: Option<u32>,
    weight: u16,
    italic: bool,
    family: Option<String>,
    variations: Vec<([u8; 4], i32)>,
}

impl TextCacheKey {
    fn from_parts(text: &str, style: &TextStyle) -> Self {
        let variations = style
            .variations
            .iter()
            .take(VARIATION_AXES_MAX)
            .map(|v| (v.tag, quantize_signed_tenths(v.value)))
            .collect();
        Self {
            text: text.to_owned(),
            font_size_tenths: quantize_tenths(style.font_size),
            line_height_tenths: quantize_tenths(style.line_height),
            max_width_tenths: style.max_width.map(quantize_tenths),
            weight: style.clamped_weight(),
            italic: style.italic,
            family: style.family.clone(),
            variations,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct VarGlyphKey {
    face_id: cosmic_text::fontdb::ID,
    font_size_tenths: u32,
    glyph_id: u16,
    subpx_bin: u8,
    variations: Vec<([u8; 4], i32)>,
}

#[derive(Debug, Clone, Copy)]
struct CachedGlyph {
    rect: AtlasRect,
    left: i32,
    top: i32,
    width: u32,
    height: u32,
    is_color: bool,
}

/// Text shaper, rasterizer, and glyph atlas with variable font axis support.
pub struct FontAtlas {
    font_system: FontSystem,
    swash_cache: SwashCache,
    var_scale_ctx: ScaleContext,
    atlas: Atlas,
    color_atlas: Atlas,
    glyph_cache: HashMap<CacheKey, CachedGlyph>,
    var_glyph_cache: HashMap<VarGlyphKey, CachedGlyph>,
    text_cache: HashMap<TextCacheKey, ShapedText>,
    max_text_cache_entries: usize,
}

impl fmt::Debug for FontAtlas {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FontAtlas")
            .field("atlas_id", &self.atlas.id())
            .field("atlas_size", &self.atlas.size())
            .field("color_atlas_id", &self.color_atlas.id())
            .field("color_atlas_size", &self.color_atlas.size())
            .field("glyph_count", &self.glyph_cache.len())
            .field("var_glyph_count", &self.var_glyph_cache.len())
            .field("text_cache_count", &self.text_cache.len())
            .finish()
    }
}

impl FontAtlas {
    /// Creates a font atlas backed by system fonts discovered by `cosmic-text`.
    pub fn new(atlas_width: u32, atlas_height: u32) -> Result<Self, Error2D> {
        let atlas = Atlas::new(atlas_width, atlas_height)?;
        let color_atlas = Atlas::new(atlas_width, atlas_height)?;
        Ok(Self {
            font_system: FontSystem::new(),
            swash_cache: SwashCache::new(),
            var_scale_ctx: ScaleContext::new(),
            atlas,
            color_atlas,
            glyph_cache: HashMap::new(),
            var_glyph_cache: HashMap::new(),
            text_cache: HashMap::new(),
            max_text_cache_entries: DEFAULT_TEXT_CACHE_MAX,
        })
    }

    /// Creates a font atlas with an empty font database for explicit font loading.
    pub fn new_empty(atlas_width: u32, atlas_height: u32) -> Result<Self, Error2D> {
        let atlas = Atlas::new(atlas_width, atlas_height)?;
        let color_atlas = Atlas::new(atlas_width, atlas_height)?;
        let font_system = FontSystem::new_with_locale_and_db(
            "en-US".to_owned(),
            cosmic_text::fontdb::Database::new(),
        );
        Ok(Self {
            font_system,
            swash_cache: SwashCache::new(),
            var_scale_ctx: ScaleContext::new(),
            atlas,
            color_atlas,
            glyph_cache: HashMap::new(),
            var_glyph_cache: HashMap::new(),
            text_cache: HashMap::new(),
            max_text_cache_entries: DEFAULT_TEXT_CACHE_MAX,
        })
    }

    /// Loads a TrueType or OpenType font into the database and returns its primary family name.
    pub fn load_font_bytes(&mut self, bytes: Vec<u8>) -> Option<String> {
        let ids = self
            .font_system
            .db_mut()
            .load_font_source(cosmic_text::fontdb::Source::Binary(Arc::new(bytes)));
        self.text_cache.clear();
        let first_id = ids.first().copied()?;
        let face = self.font_system.db().face(first_id)?;
        face.families.first().map(|(name, _)| name.clone())
    }

    #[inline]
    pub fn atlas(&self) -> &Atlas {
        &self.atlas
    }

    #[inline]
    pub fn atlas_mut(&mut self) -> &mut Atlas {
        &mut self.atlas
    }

    /// Returns the dedicated RGBA atlas holding color emoji and bitmap glyphs.
    #[inline]
    pub fn color_atlas(&self) -> &Atlas {
        &self.color_atlas
    }

    /// Returns a mutable reference to the dedicated RGBA color glyph atlas.
    #[inline]
    pub fn color_atlas_mut(&mut self) -> &mut Atlas {
        &mut self.color_atlas
    }

    /// Clears all cached glyphs and shaped runs and resets both backing atlases.
    pub fn reset_atlas(&mut self) {
        self.atlas.reset();
        self.color_atlas.reset();
        self.glyph_cache.clear();
        self.var_glyph_cache.clear();
        self.text_cache.clear();
    }

    /// Computes layout metrics without rasterizing glyphs into the atlas.
    pub fn measure(&mut self, text: &str, style: &TextStyle) -> TextMetrics {
        if let Some(metrics) = self.measure_variable(text, style) {
            return metrics;
        }
        let buffer = self.layout_buffer(text, style);
        measure_buffer(&buffer, style.line_height)
    }

    /// Shapes `text`, rasterizing missing glyphs into the atlas and caching the result.
    pub fn shape_and_cache(
        &mut self,
        text: &str,
        style: &TextStyle,
    ) -> Result<&ShapedText, Error2D> {
        let key = TextCacheKey::from_parts(text, style);
        if self.text_cache.contains_key(&key) {
            return self.text_cache.get(&key).ok_or(Error2D::AtlasFull {
                width: 0,
                height: 0,
            });
        }

        if self.text_cache.len() >= self.max_text_cache_entries {
            self.text_cache.clear();
        }

        let shaped = match self.shape_uncached(text, style) {
            Ok(shaped) => shaped,
            Err(Error2D::AtlasFull { .. }) => {
                // Evict stale glyphs on overflow and retry once on a clean atlas.
                self.reset_atlas();
                self.shape_uncached(text, style)?
            }
            Err(err) => return Err(err),
        };

        self.text_cache.insert(key.clone(), shaped);
        self.text_cache.get(&key).ok_or(Error2D::AtlasFull {
            width: 0,
            height: 0,
        })
    }

    fn layout_buffer(&mut self, text: &str, style: &TextStyle) -> Buffer {
        let font_size = style.font_size.max(1.0);
        let line_height = style.line_height.max(font_size);
        let mut buffer = Buffer::new(&mut self.font_system, Metrics::new(font_size, line_height));
        let wrap = if style.max_width.is_some() {
            Wrap::WordOrGlyph
        } else {
            Wrap::None
        };
        buffer.set_wrap(&mut self.font_system, wrap);
        buffer.set_size(&mut self.font_system, style.max_width, None);

        let mut attrs = Attrs::new().weight(Weight(style.clamped_weight()));
        if style.italic {
            attrs = attrs.style(Style::Italic);
        }
        if let Some(ref family) = style.family {
            attrs = attrs.family(Family::Name(family.as_str()));
        }

        buffer.set_text(&mut self.font_system, text, &attrs, Shaping::Advanced);
        buffer.shape_until_scroll(&mut self.font_system, false);
        buffer
    }

    fn shape_uncached(&mut self, text: &str, style: &TextStyle) -> Result<ShapedText, Error2D> {
        if let Some(shaped) = self.shape_variable(text, style)? {
            return Ok(shaped);
        }

        let buffer = self.layout_buffer(text, style);
        let metrics = measure_buffer(&buffer, style.line_height);
        let mut glyphs = Vec::new();

        for run in buffer.layout_runs() {
            for glyph in run.glyphs {
                let physical = glyph.physical((0.0, run.line_y), 1.0);
                let Some(cached) = self.rasterize_glyph(physical.cache_key)? else {
                    continue;
                };
                if cached.rect.is_empty() {
                    continue;
                }
                glyphs.push(GlyphPlacement {
                    rect: cached.rect,
                    offset: Vec2::new(
                        (physical.x + cached.left) as f32,
                        (physical.y - cached.top) as f32,
                    ),
                    size: Vec2::new(cached.width as f32, cached.height as f32),
                    is_color: cached.is_color,
                });
            }
        }

        Ok(ShapedText { glyphs, metrics })
    }

    fn resolve_variable_face(&self, style: &TextStyle) -> Option<cosmic_text::fontdb::ID> {
        let families = match style.family.as_deref() {
            Some(name) => [Family::Name(name)],
            None => [Family::SansSerif],
        };
        let query = cosmic_text::fontdb::Query {
            families: &families,
            weight: Weight(style.clamped_weight()),
            style: if style.italic {
                Style::Italic
            } else {
                Style::Normal
            },
            stretch: Stretch::Normal,
        };
        self.font_system.db().query(&query)
    }

    fn measure_variable(&self, text: &str, style: &TextStyle) -> Option<TextMetrics> {
        if style.max_width.is_some() || text.contains('\n') {
            return None;
        }
        let variations = effective_variations(style);
        if variations.is_empty() {
            return None;
        }
        let face_id = self.resolve_variable_face(style)?;
        let font_size = style.font_size.max(1.0);
        let line_height = style.line_height.max(font_size);
        if text.is_empty() {
            return Some(TextMetrics {
                width: 0.0,
                height: line_height,
                line_count: 0,
            });
        }

        self.font_system
            .db()
            .with_face_data(face_id, |data, face_index| {
                let mut face = rustybuzz::Face::from_slice(data, face_index)?;
                if !face.is_variable() {
                    return None;
                }
                let rb_vars: Vec<rustybuzz::Variation> = variations
                    .iter()
                    .map(|v| rustybuzz::Variation {
                        tag: RbTag::from_bytes(&v.tag),
                        value: v.value,
                    })
                    .collect();
                face.set_variations(&rb_vars);

                let mut buf = rustybuzz::UnicodeBuffer::new();
                buf.push_str(text);
                let glyph_buf = rustybuzz::shape(&face, &[], buf);
                if glyph_buf
                    .glyph_infos()
                    .iter()
                    .any(|info| info.glyph_id == 0)
                {
                    return None;
                }

                let upem = face.units_per_em().max(1) as f32;
                let scale = font_size / upem;
                let width: f32 = glyph_buf
                    .glyph_positions()
                    .iter()
                    .map(|pos| (pos.x_advance as f32) * scale)
                    .sum();
                Some(TextMetrics {
                    width,
                    height: line_height,
                    line_count: 1,
                })
            })
            .flatten()
    }

    fn shape_variable(
        &mut self,
        text: &str,
        style: &TextStyle,
    ) -> Result<Option<ShapedText>, Error2D> {
        if style.max_width.is_some() || text.contains('\n') {
            return Ok(None);
        }
        let variations = effective_variations(style);
        if variations.is_empty() {
            return Ok(None);
        }
        let Some(face_id) = self.resolve_variable_face(style) else {
            return Ok(None);
        };
        let font_size = style.font_size.max(1.0);
        let line_height = style.line_height.max(font_size);
        if text.is_empty() {
            return Ok(Some(ShapedText {
                glyphs: Vec::new(),
                metrics: TextMetrics {
                    width: 0.0,
                    height: line_height,
                    line_count: 0,
                },
            }));
        }

        let font_size_tenths = quantize_tenths(font_size);
        let key_vars: Vec<([u8; 4], i32)> = variations
            .iter()
            .map(|v| (v.tag, quantize_signed_tenths(v.value)))
            .collect();
        let swash_vars: Vec<(swash::Tag, f32)> = variations
            .iter()
            .map(|v| (swash::tag_from_bytes(&v.tag), v.value))
            .collect();

        let var_scale_ctx = &mut self.var_scale_ctx;
        let atlas = &mut self.atlas;
        let color_atlas = &mut self.color_atlas;
        let var_glyph_cache = &mut self.var_glyph_cache;

        let shaped = self
            .font_system
            .db()
            .with_face_data(face_id, |data, face_index| {
                shape_variable_with_data(
                    data,
                    face_index,
                    face_id,
                    text,
                    font_size,
                    line_height,
                    font_size_tenths,
                    &variations,
                    &key_vars,
                    &swash_vars,
                    var_scale_ctx,
                    atlas,
                    color_atlas,
                    var_glyph_cache,
                )
            });

        match shaped {
            Some(Ok(result)) => Ok(result),
            Some(Err(err)) => Err(err),
            None => Ok(None),
        }
    }

    fn rasterize_glyph(&mut self, cache_key: CacheKey) -> Result<Option<CachedGlyph>, Error2D> {
        if let Some(&cached) = self.glyph_cache.get(&cache_key) {
            return Ok(Some(cached));
        }

        let Some(image) = self
            .swash_cache
            .get_image_uncached(&mut self.font_system, cache_key)
        else {
            return Ok(None);
        };

        let width = image.placement.width;
        let height = image.placement.height;
        if width == 0 || height == 0 {
            let empty = CachedGlyph {
                rect: AtlasRect::default(),
                left: image.placement.left,
                top: image.placement.top,
                width: 0,
                height: 0,
                is_color: false,
            };
            self.glyph_cache.insert(cache_key, empty);
            return Ok(Some(empty));
        }

        let (rect, is_color) = match image.content {
            SwashContent::Mask => (self.atlas.insert_alpha(width, height, &image.data)?, false),
            SwashContent::Color => (
                self.color_atlas.insert_rgba(width, height, &image.data)?,
                true,
            ),
            SwashContent::SubpixelMask => {
                // Convert RGB subpixel coverage to grayscale alpha for resolution-independent compositing.
                let alpha: Vec<u8> = image
                    .data
                    .chunks_exact(3)
                    .map(|rgb| {
                        let sum = u16::from(rgb[0]) + u16::from(rgb[1]) + u16::from(rgb[2]);
                        u8::try_from(sum / 3).unwrap_or(255)
                    })
                    .collect();
                (self.atlas.insert_alpha(width, height, &alpha)?, false)
            }
        };

        let cached = CachedGlyph {
            rect,
            left: image.placement.left,
            top: image.placement.top,
            width,
            height,
            is_color,
        };
        self.glyph_cache.insert(cache_key, cached);
        Ok(Some(cached))
    }
}

fn effective_variations(style: &TextStyle) -> Vec<FontVariation> {
    let mut out: Vec<FontVariation> = style
        .variations
        .iter()
        .copied()
        .filter(|v| v.value.is_finite())
        .take(VARIATION_AXES_MAX)
        .collect();
    let weight = style.clamped_weight();
    if weight != FONT_WEIGHT_DEFAULT && !out.iter().any(|v| v.tag == *b"wght") {
        out.push(FontVariation::weight(f32::from(weight)));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn shape_variable_with_data(
    data: &[u8],
    face_index: u32,
    face_id: cosmic_text::fontdb::ID,
    text: &str,
    font_size: f32,
    line_height: f32,
    font_size_tenths: u32,
    variations: &[FontVariation],
    key_vars: &[([u8; 4], i32)],
    swash_vars: &[(swash::Tag, f32)],
    var_scale_ctx: &mut ScaleContext,
    atlas: &mut Atlas,
    color_atlas: &mut Atlas,
    var_glyph_cache: &mut HashMap<VarGlyphKey, CachedGlyph>,
) -> Result<Option<ShapedText>, Error2D> {
    let Some(mut face) = rustybuzz::Face::from_slice(data, face_index) else {
        return Ok(None);
    };
    if !face.is_variable() {
        return Ok(None);
    }

    let rb_vars: Vec<rustybuzz::Variation> = variations
        .iter()
        .map(|v| rustybuzz::Variation {
            tag: RbTag::from_bytes(&v.tag),
            value: v.value,
        })
        .collect();
    face.set_variations(&rb_vars);

    let mut buf = rustybuzz::UnicodeBuffer::new();
    buf.push_str(text);
    let glyph_buf = rustybuzz::shape(&face, &[], buf);
    let infos = glyph_buf.glyph_infos();
    // Fall back to cosmic-text when any glyph is missing in this face (emoji, CJK).
    if infos.iter().any(|info| info.glyph_id == 0) {
        return Ok(None);
    }

    let upem = face.units_per_em().max(1) as f32;
    let scale = font_size / upem;
    let asc = f32::from(face.ascender()) * scale;
    let desc = f32::from(face.descender()) * scale;
    let baseline_y = ((line_height - (asc - desc)) * 0.5 + asc).round();

    let positions = glyph_buf.glyph_positions();
    let mut pen_x = 0.0f32;
    let mut glyphs = Vec::with_capacity(infos.len());

    for (info, pos) in infos.iter().zip(positions.iter()) {
        let Ok(glyph_id) = u16::try_from(info.glyph_id) else {
            return Ok(None);
        };
        let exact_x = pen_x + (pos.x_offset as f32) * scale;
        let ix = exact_x.floor();
        let subpx_bin = quantize_subpx_bin(exact_x - ix);
        let cached = rasterize_variable_glyph(
            data,
            face_index,
            face_id,
            font_size,
            font_size_tenths,
            glyph_id,
            subpx_bin,
            key_vars,
            swash_vars,
            var_scale_ctx,
            atlas,
            color_atlas,
            var_glyph_cache,
        )?;
        if let Some(g) = cached
            && !g.rect.is_empty()
        {
            let gx = ix + g.left as f32;
            let gy = (baseline_y - (pos.y_offset as f32) * scale).round() - g.top as f32;
            glyphs.push(GlyphPlacement {
                rect: g.rect,
                offset: Vec2::new(gx, gy),
                size: Vec2::new(g.width as f32, g.height as f32),
                is_color: g.is_color,
            });
        }
        pen_x += (pos.x_advance as f32) * scale;
    }

    Ok(Some(ShapedText {
        glyphs,
        metrics: TextMetrics {
            width: pen_x,
            height: line_height,
            line_count: 1,
        },
    }))
}

#[allow(clippy::too_many_arguments)]
fn rasterize_variable_glyph(
    data: &[u8],
    face_index: u32,
    face_id: cosmic_text::fontdb::ID,
    font_size: f32,
    font_size_tenths: u32,
    glyph_id: u16,
    subpx_bin: u8,
    key_vars: &[([u8; 4], i32)],
    swash_vars: &[(swash::Tag, f32)],
    var_scale_ctx: &mut ScaleContext,
    atlas: &mut Atlas,
    color_atlas: &mut Atlas,
    var_glyph_cache: &mut HashMap<VarGlyphKey, CachedGlyph>,
) -> Result<Option<CachedGlyph>, Error2D> {
    let key = VarGlyphKey {
        face_id,
        font_size_tenths,
        glyph_id,
        subpx_bin,
        variations: key_vars.to_vec(),
    };
    if let Some(&cached) = var_glyph_cache.get(&key) {
        return Ok(Some(cached));
    }

    let Some(font_ref) = swash::FontRef::from_index(data, face_index as usize) else {
        return Ok(None);
    };
    let mut scaler = var_scale_ctx
        .builder(font_ref)
        .size(font_size)
        .hint(true)
        .variations(swash_vars.iter().copied())
        .build();
    let Some(image) = Render::new(&[
        Source::ColorOutline(0),
        Source::ColorBitmap(StrikeWith::BestFit),
        Source::Outline,
    ])
    .format(ZenoFormat::Alpha)
    .offset(ZenoVector::new(f32::from(subpx_bin) * 0.25, 0.0))
    .render(&mut scaler, glyph_id) else {
        return Ok(None);
    };

    let width = image.placement.width;
    let height = image.placement.height;
    if width == 0 || height == 0 {
        let empty = CachedGlyph {
            rect: AtlasRect::default(),
            left: image.placement.left,
            top: image.placement.top,
            width: 0,
            height: 0,
            is_color: false,
        };
        var_glyph_cache.insert(key, empty);
        return Ok(Some(empty));
    }

    let (rect, is_color) = match image.content {
        SwashImageContent::Mask => (atlas.insert_alpha(width, height, &image.data)?, false),
        SwashImageContent::Color => (color_atlas.insert_rgba(width, height, &image.data)?, true),
        SwashImageContent::SubpixelMask => {
            let alpha: Vec<u8> = image
                .data
                .chunks_exact(3)
                .map(|rgb| {
                    let sum = u16::from(rgb[0]) + u16::from(rgb[1]) + u16::from(rgb[2]);
                    u8::try_from(sum / 3).unwrap_or(255)
                })
                .collect();
            (atlas.insert_alpha(width, height, &alpha)?, false)
        }
    };

    let cached = CachedGlyph {
        rect,
        left: image.placement.left,
        top: image.placement.top,
        width,
        height,
        is_color,
    };
    var_glyph_cache.insert(key, cached);
    Ok(Some(cached))
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "fraction is clamped to [0, 3]"
)]
fn quantize_subpx_bin(frac: f32) -> u8 {
    if !frac.is_finite() {
        return 0;
    }
    (frac * 4.0).floor().clamp(0.0, 3.0) as u8
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "value is checked finite and clamped to [i32::MIN, i32::MAX]"
)]
fn quantize_signed_tenths(value: f32) -> i32 {
    if !value.is_finite() {
        return 0;
    }
    let scaled = (value * 10.0).round();
    if scaled >= i32::MAX as f32 {
        i32::MAX
    } else if scaled <= i32::MIN as f32 {
        i32::MIN
    } else {
        scaled as i32
    }
}

fn measure_buffer(buffer: &Buffer, fallback_line_height: f32) -> TextMetrics {
    let mut width = 0.0f32;
    let mut height = 0.0f32;
    let mut line_count = 0usize;

    for run in buffer.layout_runs() {
        width = width.max(run.line_w);
        height = height.max(run.line_top + run.line_height);
        line_count += 1;
    }

    if line_count == 0 {
        height = fallback_line_height.max(0.0);
    }

    TextMetrics {
        width,
        height,
        line_count,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is checked finite and clamped to [0, u32::MAX]"
)]
fn quantize_tenths(value: f32) -> u32 {
    if !value.is_finite() || value <= 0.0 {
        return 0;
    }
    let scaled = (value * 10.0).round();
    if scaled >= u32::MAX as f32 {
        u32::MAX
    } else {
        scaled as u32
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn text_style_numeric_weights_produce_distinct_cache_keys() {
        let weights = [100u16, 200, 300, 400, 500, 600, 700, 800, 900];
        let mut keys = HashSet::new();
        for weight in weights {
            let style = TextStyle {
                weight,
                ..TextStyle::default()
            };
            assert!(keys.insert(TextCacheKey::from_parts("Hello", &style)));
        }
        assert_eq!(keys.len(), weights.len());

        // Out-of-range weights clamp to 100..=900 so cache keys stay bounded.
        let low = TextStyle {
            weight: 0,
            ..TextStyle::default()
        };
        let min = TextStyle {
            weight: 100,
            ..TextStyle::default()
        };
        assert_eq!(
            TextCacheKey::from_parts("Hello", &low),
            TextCacheKey::from_parts("Hello", &min)
        );

        let high = TextStyle {
            weight: 1200,
            ..TextStyle::default()
        };
        let max = TextStyle {
            weight: 900,
            ..TextStyle::default()
        };
        assert_eq!(
            TextCacheKey::from_parts("Hello", &high),
            TextCacheKey::from_parts("Hello", &max)
        );

        // Italic and family also partition the text cache.
        let italic = TextStyle {
            italic: true,
            ..TextStyle::default()
        };
        let named = TextStyle {
            family: Some("Inter".to_owned()),
            ..TextStyle::default()
        };
        assert_ne!(
            TextCacheKey::from_parts("Hello", &TextStyle::default()),
            TextCacheKey::from_parts("Hello", &italic)
        );
        assert_ne!(
            TextCacheKey::from_parts("Hello", &TextStyle::default()),
            TextCacheKey::from_parts("Hello", &named)
        );
    }

    #[test]
    fn color_atlas_stores_rgba_independently_and_resets_with_font_atlas() {
        let mut fonts = FontAtlas::new_empty(32, 32).unwrap();
        assert_ne!(fonts.atlas().id(), fonts.color_atlas().id());

        fonts.atlas_mut().mark_clean();
        fonts.color_atlas_mut().mark_clean();

        // 2x2 RGBA bitmap with distinct color channels.
        let emoji_rgba = [
            255, 128, 0, 255, 0, 200, 255, 255, 10, 20, 30, 180, 240, 240, 10, 255,
        ];
        let rect = fonts
            .color_atlas_mut()
            .insert_rgba(2, 2, &emoji_rgba)
            .unwrap();
        assert_eq!(
            rect,
            AtlasRect {
                x: 0,
                y: 0,
                width: 2,
                height: 2
            }
        );
        assert!(!fonts.atlas().is_dirty());
        assert!(fonts.color_atlas().is_dirty());

        // First two pixels on row 0 preserve full RGBA bytes.
        assert_eq!(&fonts.color_atlas().pixels()[0..8], &emoji_rgba[0..8]);

        fonts.reset_atlas();
        assert!(fonts.atlas().is_dirty());
        assert!(fonts.color_atlas().is_dirty());
        assert!(fonts.color_atlas().pixels().iter().all(|&b| b == 0));
    }

    #[test]
    fn variable_axes_synthesize_weight_and_partition_cache_keys() {
        let regular = TextStyle::default();
        assert!(effective_variations(&regular).is_empty());

        let bold = TextStyle {
            weight: 700,
            ..TextStyle::default()
        };
        assert_eq!(
            effective_variations(&bold),
            vec![FontVariation::weight(700.0)]
        );

        let explicit = TextStyle {
            weight: 700,
            variations: vec![
                FontVariation::weight(650.0),
                FontVariation::new(*b"opsz", 18.0),
            ],
            ..TextStyle::default()
        };
        let eff = effective_variations(&explicit);
        assert_eq!(eff.len(), 2);
        assert_eq!(eff[0], FontVariation::weight(650.0));
        assert_eq!(eff[1], FontVariation::new(*b"opsz", 18.0));

        assert_ne!(
            TextCacheKey::from_parts("Hello", &bold),
            TextCacheKey::from_parts("Hello", &explicit)
        );
    }
}
