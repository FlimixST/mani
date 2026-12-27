use std::fmt;
use std::sync::Arc;

use parley::{
    FontContext, Layout, LayoutContext, PositionedLayoutItem, RangedBuilder, TreeBuilder,
};
use peniko::{Blob, Brush, BrushRef, Fill};
use vello::kurbo::{Affine, Rect};

/// Text shaping and layout context wrapping Parley's [`FontContext`] and [`LayoutContext`].
pub struct TextEngine<B: parley::Brush = Brush> {
    font_cx: FontContext,
    layout_cx: LayoutContext<B>,
}

impl<B: parley::Brush> fmt::Debug for TextEngine<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextEngine").finish_non_exhaustive()
    }
}

impl<B: parley::Brush> Default for TextEngine<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: parley::Brush> TextEngine<B> {
    /// Creates a new text engine, discovering system fonts when available.
    pub fn new() -> Self {
        Self {
            font_cx: FontContext::new(),
            layout_cx: LayoutContext::new(),
        }
    }

    /// Registers raw font bytes (TTF/OTF/TTC) into the font collection.
    pub fn register_font(&mut self, data: Vec<u8>) {
        let blob = Blob::new(Arc::new(data));
        let _ = self.font_cx.collection.register_fonts(blob, None);
    }

    /// Returns a shared reference to the underlying [`FontContext`].
    #[inline]
    pub fn font_context(&self) -> &FontContext {
        &self.font_cx
    }

    /// Returns a mutable reference to the underlying [`FontContext`].
    #[inline]
    pub fn font_context_mut(&mut self) -> &mut FontContext {
        &mut self.font_cx
    }

    /// Returns a shared reference to the underlying [`LayoutContext`].
    #[inline]
    pub fn layout_context(&self) -> &LayoutContext<B> {
        &self.layout_cx
    }

    /// Returns a mutable reference to the underlying [`LayoutContext`].
    #[inline]
    pub fn layout_context_mut(&mut self) -> &mut LayoutContext<B> {
        &mut self.layout_cx
    }

    /// Creates a ranged style layout builder for `text`.
    pub fn ranged_builder<'a>(
        &'a mut self,
        text: &'a str,
        scale: f32,
        quantize: bool,
    ) -> RangedBuilder<'a, B> {
        self.layout_cx
            .ranged_builder(&mut self.font_cx, text, scale, quantize)
    }

    /// Creates a tree style layout builder with `root_style`.
    pub fn tree_builder<'a>(
        &'a mut self,
        scale: f32,
        quantize: bool,
        root_style: &parley::TextStyle<'_, '_, B>,
    ) -> TreeBuilder<'a, B> {
        self.layout_cx
            .tree_builder(&mut self.font_cx, scale, quantize, root_style)
    }
}

/// Encodes all glyph runs and text decorations of `layout` into `scene` at `transform`.
pub fn draw_layout<B>(scene: &mut vello::Scene, layout: &Layout<B>, transform: Affine)
where
    B: parley::Brush,
    for<'a> &'a B: Into<BrushRef<'a>>,
{
    for line in layout.lines() {
        for item in line.items() {
            let PositionedLayoutItem::GlyphRun(glyph_run) = item else {
                continue;
            };
            draw_glyph_run(scene, &glyph_run, transform);
        }
    }
}

fn draw_glyph_run<B>(
    scene: &mut vello::Scene,
    glyph_run: &parley::GlyphRun<'_, B>,
    transform: Affine,
) where
    B: parley::Brush,
    for<'a> &'a B: Into<BrushRef<'a>>,
{
    let run = glyph_run.run();
    let style = glyph_run.style();
    let metrics = run.font_metrics();
    let glyph_xform = run
        .synthesis()
        .skew()
        .map(|angle| Affine::skew(f64::from(angle.to_radians().tan()), 0.0));

    let glyphs = glyph_run.positioned_glyphs().map(|g| vello::Glyph {
        id: g.id,
        x: g.x,
        y: g.y,
    });

    let raw_coords = run.normalized_coords();
    let coords: Vec<i16> = if raw_coords.is_empty() {
        Vec::new()
    } else {
        raw_coords.iter().map(|c| c.to_bits()).collect()
    };

    scene
        .draw_glyphs(run.font())
        .font_size(run.font_size())
        .transform(transform)
        .glyph_transform(glyph_xform)
        .normalized_coords(&coords)
        .brush(&style.brush)
        .hint(false)
        .draw(Fill::NonZero, glyphs);

    if let Some(underline) = &style.underline {
        let offset = underline.offset.unwrap_or(metrics.underline_offset);
        let size = underline.size.unwrap_or(metrics.underline_size);
        draw_decoration_line(
            scene,
            transform,
            &underline.brush,
            glyph_run.offset(),
            glyph_run.baseline() - offset,
            glyph_run.advance(),
            size,
        );
    }

    if let Some(strikethrough) = &style.strikethrough {
        let offset = strikethrough.offset.unwrap_or(metrics.strikethrough_offset);
        let size = strikethrough.size.unwrap_or(metrics.strikethrough_size);
        draw_decoration_line(
            scene,
            transform,
            &strikethrough.brush,
            glyph_run.offset(),
            glyph_run.baseline() - offset,
            glyph_run.advance(),
            size,
        );
    }
}

fn draw_decoration_line<'a>(
    scene: &mut vello::Scene,
    transform: Affine,
    brush: impl Into<BrushRef<'a>>,
    x: f32,
    y: f32,
    width: f32,
    thickness: f32,
) {
    if width <= 0.0 || thickness <= 0.0 {
        return;
    }
    let rect = Rect::from_origin_size(
        (f64::from(x), f64::from(y)),
        (f64::from(width), f64::from(thickness)),
    );
    scene.fill(Fill::NonZero, transform, brush, None, &rect);
}

#[cfg(test)]
mod tests {
    use super::*;
    use parley::StyleProperty;
    use peniko::Color;

    #[test]
    fn layout_and_draw_text_into_vello_scene() {
        let mut engine = TextEngine::new();
        let text = "Hello mani-2d";
        let mut builder = engine.ranged_builder(text, 1.0, true);
        builder.push_default(StyleProperty::FontSize(20.0));
        builder.push_default(StyleProperty::Brush(Brush::Solid(Color::WHITE)));
        builder.push_default(StyleProperty::Underline(true));
        let mut layout = builder.build(text);
        layout.break_all_lines(Some(200.0));

        let mut scene = vello::Scene::new();
        draw_layout(&mut scene, &layout, Affine::translate((8.0, 12.0)));
        assert!(layout.height() > 0.0);
        if layout.width() > 0.0 {
            assert!(!scene.encoding().is_empty());
        }
    }
}
