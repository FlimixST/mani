use std::collections::HashMap;
use std::fmt;

use cosmic_text::{
    Attrs, Buffer, CacheKey, Family, FontSystem, Metrics, Shaping, Style, SwashCache, SwashContent,
    Weight, Wrap,
};
use glam::Vec2;

use crate::atlas::{Atlas, AtlasRect};
use crate::error::Error2D;

const DEFAULT_TEXT_CACHE_MAX: usize = 1024;
const FONT_WEIGHT_MIN: u16 = 100;
const FONT_WEIGHT_MAX: u16 = 900;
const FONT_WEIGHT_DEFAULT: u16 = 400;

/// Styling parameters for text shaping and layout.
#[derive(Debug, Clone, PartialEq)]
pub struct TextStyle {
    pub font_size: f32,
    pub line_height: f32,
    pub max_width: Option<f32>,
    pub weight: u16,
    pub italic: bool,
    pub family: Option<String>,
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
}

impl TextCacheKey {
    fn from_parts(text: &str, style: &TextStyle) -> Self {
        Self {
            text: text.to_owned(),
            font_size_tenths: quantize_tenths(style.font_size),
            line_height_tenths: quantize_tenths(style.line_height),
            max_width_tenths: style.max_width.map(quantize_tenths),
            weight: style.clamped_weight(),
            italic: style.italic,
            family: style.family.clone(),
        }
    }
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

/// Single-pipeline `cosmic-text` shaper, rasterizer, and glyph atlas.
pub struct FontAtlas {
    font_system: FontSystem,
    swash_cache: SwashCache,
    atlas: Atlas,
    color_atlas: Atlas,
    glyph_cache: HashMap<CacheKey, CachedGlyph>,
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
            atlas,
            color_atlas,
            glyph_cache: HashMap::new(),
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
            atlas,
            color_atlas,
            glyph_cache: HashMap::new(),
            text_cache: HashMap::new(),
            max_text_cache_entries: DEFAULT_TEXT_CACHE_MAX,
        })
    }

    /// Loads a TrueType or OpenType font into the underlying database.
    pub fn load_font_bytes(&mut self, bytes: Vec<u8>) {
        self.font_system.db_mut().load_font_data(bytes);
        self.text_cache.clear();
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
        self.text_cache.clear();
    }

    /// Computes layout metrics without rasterizing glyphs into the atlas.
    pub fn measure(&mut self, text: &str, style: &TextStyle) -> TextMetrics {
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
}
