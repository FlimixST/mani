use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;

use glam::Vec2;
use parley::fontique::{Blob, Collection, CollectionOptions, SourceCache};
use parley::setting::Tag as ParleyTag;
use parley::{
    FontContext, FontData, FontFamily, FontFamilyName, FontStyle, FontVariation as ParleyVariation,
    FontVariations, FontWeight, GenericFamily, GlyphRun, Layout, LayoutContext, LineHeight,
    PositionedLayoutItem, StyleProperty,
};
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
struct GlyphCacheKey {
    font_id: u64,
    font_index: u32,
    font_size_tenths: u32,
    glyph_id: u16,
    subpx_bin: u8,
    normalized_coords: Vec<i16>,
}

struct GlyphRasterRequest<'a> {
    font: &'a FontData,
    font_size: f32,
    font_size_tenths: u32,
    glyph_id: u16,
    subpx_bin: u8,
    normalized_coords: &'a [i16],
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

/// Text shaper, rasterizer, and glyph atlas backed by `parley` and `swash`.
pub struct FontAtlas {
    font_cx: FontContext,
    layout_cx: LayoutContext<()>,
    scale_cx: ScaleContext,
    atlas: Atlas,
    color_atlas: Atlas,
    glyph_cache: HashMap<GlyphCacheKey, CachedGlyph>,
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
    /// Creates a font atlas backed by system fonts discovered by `parley`.
    pub fn new(atlas_width: u32, atlas_height: u32) -> Result<Self, Error2D> {
        let atlas = Atlas::new(atlas_width, atlas_height)?;
        let color_atlas = Atlas::new(atlas_width, atlas_height)?;
        Ok(Self {
            font_cx: FontContext::new(),
            layout_cx: LayoutContext::new(),
            scale_cx: ScaleContext::new(),
            atlas,
            color_atlas,
            glyph_cache: HashMap::new(),
            text_cache: HashMap::new(),
            max_text_cache_entries: DEFAULT_TEXT_CACHE_MAX,
        })
    }

    /// Creates a font atlas with an empty font collection for explicit font loading.
    pub fn new_empty(atlas_width: u32, atlas_height: u32) -> Result<Self, Error2D> {
        let atlas = Atlas::new(atlas_width, atlas_height)?;
        let color_atlas = Atlas::new(atlas_width, atlas_height)?;
        let font_cx = FontContext {
            collection: Collection::new(CollectionOptions {
                shared: false,
                system_fonts: false,
            }),
            source_cache: SourceCache::default(),
        };
        Ok(Self {
            font_cx,
            layout_cx: LayoutContext::new(),
            scale_cx: ScaleContext::new(),
            atlas,
            color_atlas,
            glyph_cache: HashMap::new(),
            text_cache: HashMap::new(),
            max_text_cache_entries: DEFAULT_TEXT_CACHE_MAX,
        })
    }

    /// Loads a TrueType or OpenType font into the collection and returns its primary family name.
    pub fn load_font_bytes(&mut self, bytes: Vec<u8>) -> Option<String> {
        let blob = Blob::from(bytes);
        let registered = self.font_cx.collection.register_fonts(blob, None);
        self.text_cache.clear();
        let (family_id, _) = registered.first()?;
        // In empty collections, bind the first loaded family to sans-serif so default styles resolve.
        if self
            .font_cx
            .collection
            .generic_families(GenericFamily::SansSerif)
            .next()
            .is_none()
        {
            self.font_cx
                .collection
                .append_generic_families(GenericFamily::SansSerif, std::iter::once(*family_id));
        }
        self.font_cx
            .collection
            .family_name(*family_id)
            .map(str::to_owned)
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
        let fallback_line_height = style.line_height.max(style.font_size.max(1.0));
        if text.is_empty() {
            return TextMetrics {
                width: 0.0,
                height: fallback_line_height,
                line_count: 0,
            };
        }
        let layout = self.build_layout(text, style);
        measure_layout(&layout, fallback_line_height)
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

    fn build_layout(&mut self, text: &str, style: &TextStyle) -> Layout<()> {
        let font_size = style.font_size.max(1.0);
        let line_height = style.line_height.max(font_size);
        let parley_vars: Vec<ParleyVariation> = effective_variations(style)
            .into_iter()
            .map(|v| ParleyVariation::new(ParleyTag::new(&v.tag), v.value))
            .collect();

        let mut builder = self
            .layout_cx
            .ranged_builder(&mut self.font_cx, text, 1.0, true);
        builder.push_default(StyleProperty::FontSize(font_size));
        builder.push_default(StyleProperty::LineHeight(LineHeight::Absolute(line_height)));
        builder.push_default(StyleProperty::FontWeight(FontWeight::new(f32::from(
            style.clamped_weight(),
        ))));
        builder.push_default(StyleProperty::FontStyle(if style.italic {
            FontStyle::Italic
        } else {
            FontStyle::Normal
        }));

        if let Some(ref family) = style.family {
            let stack = [
                FontFamilyName::named(family.as_str()),
                FontFamilyName::Generic(GenericFamily::SansSerif),
            ];
            builder.push_default(StyleProperty::FontFamily(FontFamily::List(Cow::Borrowed(
                &stack,
            ))));
        } else {
            builder.push_default(StyleProperty::FontFamily(FontFamily::from(
                GenericFamily::SansSerif,
            )));
        }

        if !parley_vars.is_empty() {
            builder.push_default(StyleProperty::FontVariations(FontVariations::from(
                parley_vars.as_slice(),
            )));
        }

        let mut layout = builder.build(text);
        layout.break_all_lines(style.max_width);
        layout
    }

    fn shape_uncached(&mut self, text: &str, style: &TextStyle) -> Result<ShapedText, Error2D> {
        let fallback_line_height = style.line_height.max(style.font_size.max(1.0));
        if text.is_empty() {
            return Ok(ShapedText {
                glyphs: Vec::new(),
                metrics: TextMetrics {
                    width: 0.0,
                    height: fallback_line_height,
                    line_count: 0,
                },
            });
        }

        let layout = self.build_layout(text, style);
        let metrics = measure_layout(&layout, fallback_line_height);
        let mut glyphs = Vec::new();

        for line in layout.lines() {
            for item in line.items() {
                if let PositionedLayoutItem::GlyphRun(glyph_run) = item {
                    self.shape_glyph_run(&glyph_run, &mut glyphs)?;
                }
            }
        }

        Ok(ShapedText { glyphs, metrics })
    }

    fn shape_glyph_run(
        &mut self,
        glyph_run: &GlyphRun<'_, ()>,
        glyphs: &mut Vec<GlyphPlacement>,
    ) -> Result<(), Error2D> {
        let run = glyph_run.run();
        let font = run.font();
        let font_size = run.font_size();
        let font_size_tenths = quantize_tenths(font_size);
        let coords: Vec<i16> = run
            .normalized_coords()
            .iter()
            .map(|c| c.to_bits())
            .collect();

        for glyph in glyph_run.positioned_glyphs() {
            let Ok(glyph_id) = u16::try_from(glyph.id) else {
                continue;
            };
            let ix = glyph.x.floor();
            let subpx_bin = quantize_subpx_bin(glyph.x - ix);
            let req = GlyphRasterRequest {
                font,
                font_size,
                font_size_tenths,
                glyph_id,
                subpx_bin,
                normalized_coords: &coords,
            };
            let Some(cached) = self.rasterize_glyph(&req)? else {
                continue;
            };
            if cached.rect.is_empty() {
                continue;
            }
            glyphs.push(GlyphPlacement {
                rect: cached.rect,
                offset: Vec2::new(ix + cached.left as f32, glyph.y.round() - cached.top as f32),
                size: Vec2::new(cached.width as f32, cached.height as f32),
                is_color: cached.is_color,
            });
        }

        Ok(())
    }

    fn rasterize_glyph(
        &mut self,
        req: &GlyphRasterRequest<'_>,
    ) -> Result<Option<CachedGlyph>, Error2D> {
        let key = GlyphCacheKey {
            font_id: req.font.data.id(),
            font_index: req.font.index,
            font_size_tenths: req.font_size_tenths,
            glyph_id: req.glyph_id,
            subpx_bin: req.subpx_bin,
            normalized_coords: req.normalized_coords.to_vec(),
        };
        if let Some(&cached) = self.glyph_cache.get(&key) {
            return Ok(Some(cached));
        }

        let Ok(face_index) = usize::try_from(req.font.index) else {
            return Ok(None);
        };
        let Some(font_ref) = swash::FontRef::from_index(req.font.data.as_ref(), face_index) else {
            return Ok(None);
        };
        let mut scaler = self
            .scale_cx
            .builder(font_ref)
            .size(req.font_size)
            .hint(true)
            .normalized_coords(req.normalized_coords)
            .build();
        let Some(image) = Render::new(&[
            Source::ColorOutline(0),
            Source::ColorBitmap(StrikeWith::BestFit),
            Source::Outline,
        ])
        .format(ZenoFormat::Alpha)
        .offset(ZenoVector::new(f32::from(req.subpx_bin) * 0.25, 0.0))
        .render(&mut scaler, req.glyph_id) else {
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
            self.glyph_cache.insert(key, empty);
            return Ok(Some(empty));
        }

        let (rect, is_color) =
            self.insert_glyph_image(width, height, image.content, &image.data)?;
        let cached = CachedGlyph {
            rect,
            left: image.placement.left,
            top: image.placement.top,
            width,
            height,
            is_color,
        };
        self.glyph_cache.insert(key, cached);
        Ok(Some(cached))
    }

    fn insert_glyph_image(
        &mut self,
        width: u32,
        height: u32,
        content: SwashImageContent,
        data: &[u8],
    ) -> Result<(AtlasRect, bool), Error2D> {
        match content {
            SwashImageContent::Mask => Ok((self.atlas.insert_alpha(width, height, data)?, false)),
            SwashImageContent::Color => {
                Ok((self.color_atlas.insert_rgba(width, height, data)?, true))
            }
            SwashImageContent::SubpixelMask => {
                // Convert RGB subpixel coverage to grayscale alpha for resolution-independent compositing.
                let alpha: Vec<u8> = data
                    .chunks_exact(3)
                    .map(|rgb| {
                        let sum = u16::from(rgb[0]) + u16::from(rgb[1]) + u16::from(rgb[2]);
                        u8::try_from(sum / 3).unwrap_or(255)
                    })
                    .collect();
                Ok((self.atlas.insert_alpha(width, height, &alpha)?, false))
            }
        }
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

fn measure_layout(layout: &Layout<()>, fallback_line_height: f32) -> TextMetrics {
    let line_count = layout.len();
    let height = if line_count == 0 {
        fallback_line_height.max(0.0)
    } else {
        layout.height()
    };
    TextMetrics {
        width: layout.width(),
        height,
        line_count,
    }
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

    #[test]
    fn empty_text_measures_and_shapes_without_glyphs() {
        let mut fonts = FontAtlas::new_empty(64, 64).unwrap();
        let style = TextStyle {
            font_size: 16.0,
            line_height: 24.0,
            ..TextStyle::default()
        };
        let metrics = fonts.measure("", &style);
        assert_eq!(metrics.width, 0.0);
        assert_eq!(metrics.height, 24.0);
        assert_eq!(metrics.line_count, 0);

        let shaped = fonts.shape_and_cache("", &style).unwrap();
        assert!(shaped.glyphs.is_empty());
        assert_eq!(shaped.metrics, metrics);
    }

    #[test]
    fn system_fonts_shape_multiline_and_wrapped_text() {
        let mut fonts = FontAtlas::new(512, 512).unwrap();
        let style = TextStyle {
            font_size: 16.0,
            line_height: 22.0,
            ..TextStyle::default()
        };

        let single = fonts
            .shape_and_cache("Hello world", &style)
            .unwrap()
            .clone();
        if single.glyphs.is_empty() {
            // Skip glyph assertions on headless environments without installed system fonts.
            return;
        }
        assert_eq!(single.metrics.line_count, 1);
        assert!(single.metrics.width > 0.0);
        assert!(single.metrics.height >= 22.0);
        assert!(fonts.atlas().is_dirty());

        let multiline = fonts
            .shape_and_cache("Hello\nworld", &style)
            .unwrap()
            .clone();
        assert_eq!(multiline.metrics.line_count, 2);
        assert!(multiline.metrics.height >= 44.0);

        let wrapped_style = TextStyle {
            max_width: Some((single.metrics.width * 0.5).max(1.0)),
            ..style
        };
        let wrapped = fonts.measure("Hello world", &wrapped_style);
        assert!(wrapped.line_count >= 2);
    }
}
