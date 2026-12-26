use std::path::Path;

use bytemuck::{Pod, Zeroable};

use super::atlas::AtlasRegion;
use super::font::{FontAtlas, FontId, PositionedGlyph};
use super::svg::{SvgCache, SvgError};

pub const MAX_UI_QUADS: u32 = 32768;
const MAX_CLIP_DEPTH: usize = 32;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum QuadKind {
    Rect = 0,
    Glyph = 1,
    Icon = 2,
    Shadow = 3,
    Gradient = 4,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct UiQuad {
    pub rect: [f32; 4],
    pub uv_rect: [f32; 4],
    pub color: [f32; 4],
    pub border_color: [f32; 4],
    pub radii: [f32; 4],
    pub clip_rect: [f32; 4],
    pub params: [f32; 4],
    pub clip_radii: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<UiQuad>() == 128);

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct UiShaderId {
    pub(crate) index: u32,
    pub(crate) generation: u32,
}

impl UiShaderId {
    pub const fn is_valid(self) -> bool {
        self.generation != 0
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct CustomQuadMeta {
    pub quad_index: u32,
    pub shader_id: UiShaderId,
    pub tex_slot: u32,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct ClipRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub radii: [f32; 4],
}

pub struct UiLayer<'a> {
    pub draw_list: &'a UiDrawList,
    pub fonts: Option<&'a FontAtlas>,
    pub svgs: Option<&'a SvgCache>,
}

#[derive(Copy, Clone, Debug)]
pub struct RectDesc {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub color: [f32; 4],
    pub radii: [f32; 4],
    pub border_width: f32,
    pub border_color: [f32; 4],
}

impl Default for RectDesc {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            w: 0.0,
            h: 0.0,
            color: [1.0, 1.0, 1.0, 1.0],
            radii: [0.0; 4],
            border_width: 0.0,
            border_color: [0.0; 4],
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct ShadowDesc {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub color: [f32; 4],
    pub radii: [f32; 4],
    pub blur: f32,
    pub spread: f32,
}

impl Default for ShadowDesc {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            w: 0.0,
            h: 0.0,
            color: [0.0, 0.0, 0.0, 0.35],
            radii: [0.0; 4],
            blur: 12.0,
            spread: 0.0,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct IconDesc {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub tint: [f32; 4],
    pub radii: [f32; 4],
}

impl Default for IconDesc {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            w: 0.0,
            h: 0.0,
            tint: [1.0, 1.0, 1.0, 1.0],
            radii: [0.0; 4],
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct GradientDesc {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub start_color: [f32; 4],
    pub end_color: [f32; 4],
    pub angle_rad: f32,
    pub radial: bool,
    pub radii: [f32; 4],
}

impl Default for GradientDesc {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            w: 0.0,
            h: 0.0,
            start_color: [1.0, 1.0, 1.0, 1.0],
            end_color: [0.0, 0.0, 0.0, 1.0],
            angle_rad: 0.0,
            radial: false,
            radii: [0.0; 4],
        }
    }
}

#[derive(Clone, Debug)]
pub struct ShaderQuadDesc {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub shader_id: UiShaderId,
    pub color: [f32; 4],
    pub extra: [f32; 4],
    pub radii: [f32; 4],
    pub params: [f32; 4],
    pub uv: [f32; 4],
    pub texture: Option<wgpu::TextureView>,
}

impl Default for ShaderQuadDesc {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            w: 0.0,
            h: 0.0,
            shader_id: UiShaderId::default(),
            color: [1.0, 1.0, 1.0, 1.0],
            extra: [0.0; 4],
            radii: [0.0; 4],
            params: [0.0; 4],
            uv: [0.0, 0.0, 1.0, 1.0],
            texture: None,
        }
    }
}

pub fn clamp_radii(radii: [f32; 4], w: f32, h: f32) -> [f32; 4] {
    let max_r = (w * 0.5).min(h * 0.5).max(0.0);
    [
        radii[0].clamp(0.0, max_r),
        radii[1].clamp(0.0, max_r),
        radii[2].clamp(0.0, max_r),
        radii[3].clamp(0.0, max_r),
    ]
}

/// Immediate-mode UI quad recorder with nested rounded clip intersection.
pub struct UiDrawList {
    quads: Vec<UiQuad>,
    pub external_views: Vec<wgpu::TextureView>,
    custom_quads: Vec<CustomQuadMeta>,
    glyph_scratch: Vec<PositionedGlyph>,
    clip_stack: [[f32; 4]; MAX_CLIP_DEPTH],
    clip_radii_stack: [[f32; 4]; MAX_CLIP_DEPTH],
    clip_depth: usize,
    clip_overflow: u32,
}

impl Default for UiDrawList {
    fn default() -> Self {
        Self::new()
    }
}

impl UiDrawList {
    pub fn new() -> Self {
        Self {
            quads: Vec::new(),
            external_views: Vec::new(),
            custom_quads: Vec::new(),
            glyph_scratch: Vec::new(),
            clip_stack: [[-1e6, -1e6, 1e6, 1e6]; MAX_CLIP_DEPTH],
            clip_radii_stack: [[0.0; 4]; MAX_CLIP_DEPTH],
            clip_depth: 0,
            clip_overflow: 0,
        }
    }

    pub fn clear(&mut self) {
        self.quads.clear();
        self.external_views.clear();
        self.custom_quads.clear();
        self.clip_depth = 0;
        self.clip_overflow = 0;
    }

    pub fn slice(&self) -> &[UiQuad] {
        &self.quads
    }

    pub(crate) fn custom_quads(&self) -> &[CustomQuadMeta] {
        &self.custom_quads
    }

    pub fn push_clip(&mut self, rect: ClipRect) {
        if self.clip_depth >= MAX_CLIP_DEPTH {
            self.clip_overflow += 1;
            return;
        }
        let parent = self.current_clip();
        let parent_radii = self.current_clip_radii();
        let child_w = rect.w.max(0.0);
        let child_h = rect.h.max(0.0);
        let child = [rect.x, rect.y, rect.x + child_w, rect.y + child_h];
        let child_radii = clamp_radii(rect.radii, child_w, child_h);

        let next = [
            parent[0].max(child[0]),
            parent[1].max(child[1]),
            parent[2].min(child[2]),
            parent[3].min(child[3]),
        ];
        let next_w = (next[2] - next[0]).max(0.0);
        let next_h = (next[3] - next[1]).max(0.0);

        let eff_radii = intersect_clip_radii(parent, parent_radii, child, child_radii, next);
        self.clip_stack[self.clip_depth] = next;
        self.clip_radii_stack[self.clip_depth] = clamp_radii(eff_radii, next_w, next_h);
        self.clip_depth += 1;
    }

    pub fn pop_clip(&mut self) {
        if self.clip_overflow > 0 {
            self.clip_overflow -= 1;
            return;
        }
        if self.clip_depth > 0 {
            self.clip_depth -= 1;
        }
    }

    fn current_clip(&self) -> [f32; 4] {
        if self.clip_depth == 0 {
            [-1e6, -1e6, 1e6, 1e6]
        } else {
            self.clip_stack[self.clip_depth - 1]
        }
    }

    fn current_clip_radii(&self) -> [f32; 4] {
        if self.clip_depth == 0 {
            [0.0; 4]
        } else {
            self.clip_radii_stack[self.clip_depth - 1]
        }
    }

    fn push_quad(&mut self, q: UiQuad) {
        if self.quads.len() < MAX_UI_QUADS as usize {
            self.quads.push(q);
        }
    }

    pub fn add_rect(&mut self, desc: RectDesc) {
        if desc.w <= 0.0 || desc.h <= 0.0 {
            return;
        }
        self.push_quad(UiQuad {
            rect: [desc.x, desc.y, desc.w, desc.h],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            color: desc.color,
            border_color: desc.border_color,
            radii: clamp_radii(desc.radii, desc.w, desc.h),
            clip_rect: self.current_clip(),
            clip_radii: self.current_clip_radii(),
            params: [f32::from(QuadKind::Rect as u8), desc.border_width.max(0.0), 0.0, 0.0],
        });
    }

    pub fn add_shadow(&mut self, desc: ShadowDesc) {
        let w = desc.w + desc.spread * 2.0;
        let h = desc.h + desc.spread * 2.0;
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        self.push_quad(UiQuad {
            rect: [desc.x - desc.spread, desc.y - desc.spread, w, h],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            color: desc.color,
            border_color: [0.0; 4],
            radii: clamp_radii(desc.radii, w, h),
            clip_rect: self.current_clip(),
            clip_radii: self.current_clip_radii(),
            params: [f32::from(QuadKind::Shadow as u8), 0.0, desc.blur.max(1.0), 0.0],
        });
    }

    pub fn add_gradient(&mut self, desc: GradientDesc) {
        if desc.w <= 0.0 || desc.h <= 0.0 {
            return;
        }
        self.push_quad(UiQuad {
            rect: [desc.x, desc.y, desc.w, desc.h],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            color: desc.start_color,
            border_color: desc.end_color,
            radii: clamp_radii(desc.radii, desc.w, desc.h),
            clip_rect: self.current_clip(),
            clip_radii: self.current_clip_radii(),
            params: [
                f32::from(QuadKind::Gradient as u8),
                desc.angle_rad,
                if desc.radial { 1.0 } else { 0.0 },
                0.0,
            ],
        });
    }

    pub fn add_icon_region(&mut self, region: AtlasRegion, desc: IconDesc) {
        if desc.w <= 0.0 || desc.h <= 0.0 {
            return;
        }
        self.push_quad(UiQuad {
            rect: [desc.x, desc.y, desc.w, desc.h],
            uv_rect: region.uv,
            color: desc.tint,
            border_color: [0.0; 4],
            radii: clamp_radii(desc.radii, desc.w, desc.h),
            clip_rect: self.current_clip(),
            clip_radii: self.current_clip_radii(),
            params: [f32::from(QuadKind::Icon as u8), 0.0, 0.0, 0.0],
        });
    }

    fn register_external_view(&mut self, texture_view: wgpu::TextureView) -> u32 {
        if let Some(idx) = self
            .external_views
            .iter()
            .position(|existing| existing == &texture_view)
        {
            (idx + 1) as u32
        } else {
            self.external_views.push(texture_view);
            self.external_views.len() as u32
        }
    }

    pub fn add_external_texture(
        &mut self,
        texture_view: wgpu::TextureView,
        uv: [f32; 4],
        desc: IconDesc,
        force_opaque: bool,
    ) {
        if desc.w <= 0.0 || desc.h <= 0.0 || self.quads.len() >= MAX_UI_QUADS as usize {
            return;
        }
        let slot = self.register_external_view(texture_view);
        self.push_quad(UiQuad {
            rect: [desc.x, desc.y, desc.w, desc.h],
            uv_rect: uv,
            color: desc.tint,
            border_color: [0.0; 4],
            radii: clamp_radii(desc.radii, desc.w, desc.h),
            clip_rect: self.current_clip(),
            clip_radii: self.current_clip_radii(),
            params: [
                f32::from(QuadKind::Icon as u8),
                if force_opaque { 1.0 } else { 0.0 },
                0.0,
                slot as f32,
            ],
        });
    }

    /// Records a quad rendered with a custom fragment shader registered on `UiRenderer`.
    pub fn add_shader_quad(&mut self, desc: ShaderQuadDesc) {
        if desc.w <= 0.0
            || desc.h <= 0.0
            || !desc.shader_id.is_valid()
            || self.quads.len() >= MAX_UI_QUADS as usize
        {
            return;
        }
        let tex_slot = match desc.texture {
            Some(view) => self.register_external_view(view),
            None => 0,
        };
        let quad_index = self.quads.len() as u32;
        self.push_quad(UiQuad {
            rect: [desc.x, desc.y, desc.w, desc.h],
            uv_rect: desc.uv,
            color: desc.color,
            border_color: desc.extra,
            radii: clamp_radii(desc.radii, desc.w, desc.h),
            clip_rect: self.current_clip(),
            clip_radii: self.current_clip_radii(),
            params: desc.params,
        });
        self.custom_quads.push(CustomQuadMeta {
            quad_index,
            shader_id: desc.shader_id,
            tex_slot,
        });
    }

    pub fn add_svg_memory(
        &mut self,
        cache: &mut SvgCache,
        svg_bytes: &[u8],
        desc: IconDesc,
    ) -> Result<(), SvgError> {
        let pw = desc.w.ceil().clamp(1.0, 1024.0) as u16;
        let ph = desc.h.ceil().clamp(1.0, 1024.0) as u16;
        let region = cache.get_or_rasterize_memory(svg_bytes, pw, ph)?;
        self.add_icon_region(region, desc);
        Ok(())
    }

    pub fn add_svg_file(
        &mut self,
        cache: &mut SvgCache,
        path: impl AsRef<Path>,
        desc: IconDesc,
    ) -> Result<(), SvgError> {
        let pw = desc.w.ceil().clamp(1.0, 1024.0) as u16;
        let ph = desc.h.ceil().clamp(1.0, 1024.0) as u16;
        let region = cache.get_or_rasterize_file(path, pw, ph)?;
        self.add_icon_region(region, desc);
        Ok(())
    }

    pub fn add_text(
        &mut self,
        fonts: &mut FontAtlas,
        font_id: FontId,
        px_size: u16,
        origin: [f32; 2],
        utf8: &str,
        color: [f32; 4],
    ) -> f32 {
        self.add_text_with_emoji(fonts, None, font_id, px_size, origin, utf8, color)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_text_with_emoji(
        &mut self,
        fonts: &mut FontAtlas,
        svgs: Option<&mut SvgCache>,
        font_id: FontId,
        px_size: u16,
        origin: [f32; 2],
        utf8: &str,
        color: [f32; 4],
    ) -> f32 {
        self.glyph_scratch.clear();
        let adv = fonts.layout_text_with_color(
            font_id,
            px_size,
            origin[0],
            origin[1],
            utf8,
            svgs,
            &mut self.glyph_scratch,
        );
        let clip = self.current_clip();
        let clip_radii = self.current_clip_radii();
        let glyphs = std::mem::take(&mut self.glyph_scratch);
        for g in &glyphs {
            let kind = if g.is_color {
                QuadKind::Icon
            } else {
                QuadKind::Glyph
            };
            let qcolor = if g.is_color {
                [1.0, 1.0, 1.0, color[3]]
            } else {
                color
            };
            self.push_quad(UiQuad {
                rect: [g.x, g.y, g.w, g.h],
                uv_rect: g.uv,
                color: qcolor,
                border_color: [0.0; 4],
                radii: [0.0; 4],
                clip_rect: clip,
                clip_radii,
                params: [f32::from(kind as u8), 0.0, 0.0, 0.0],
            });
        }
        self.glyph_scratch = glyphs;
        adv
    }
}

fn intersect_clip_radii(
    parent: [f32; 4],
    p_rad: [f32; 4],
    child: [f32; 4],
    c_rad: [f32; 4],
    next: [f32; 4],
) -> [f32; 4] {
    let p_tl = ((parent[0] + p_rad[0]) - next[0])
        .min((parent[1] + p_rad[0]) - next[1])
        .max(0.0);
    let c_tl = ((child[0] + c_rad[0]) - next[0])
        .min((child[1] + c_rad[0]) - next[1])
        .max(0.0);

    let p_tr = (next[2] - (parent[2] - p_rad[1]))
        .min((parent[1] + p_rad[1]) - next[1])
        .max(0.0);
    let c_tr = (next[2] - (child[2] - c_rad[1]))
        .min((child[1] + c_rad[1]) - next[1])
        .max(0.0);

    let p_br = (next[2] - (parent[2] - p_rad[2]))
        .min(next[3] - (parent[3] - p_rad[2]))
        .max(0.0);
    let c_br = (next[2] - (child[2] - c_rad[2]))
        .min(next[3] - (child[3] - c_rad[2]))
        .max(0.0);

    let p_bl = ((parent[0] + p_rad[3]) - next[0])
        .min(next[3] - (parent[3] - p_rad[3]))
        .max(0.0);
    let c_bl = ((child[0] + c_rad[3]) - next[0])
        .min(next[3] - (child[3] - c_rad[3]))
        .max(0.0);

    [
        p_tl.max(c_tl),
        p_tr.max(c_tr),
        p_br.max(c_br),
        p_bl.max(c_bl),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_draw_list_clips_and_preserves_stack_balance_on_overflow() {
        let mut dl = UiDrawList::new();
        dl.push_clip(ClipRect {
            x: 10.0,
            y: 10.0,
            w: 200.0,
            h: 100.0,
            radii: [0.0; 4],
        });
        dl.add_shadow(ShadowDesc {
            x: 20.0,
            y: 20.0,
            w: 100.0,
            h: 40.0,
            blur: 8.0,
            ..Default::default()
        });
        dl.add_rect(RectDesc {
            x: 20.0,
            y: 20.0,
            w: 100.0,
            h: 40.0,
            radii: [8.0; 4],
            border_width: 1.5,
            border_color: [1.0, 1.0, 1.0, 0.5],
            ..Default::default()
        });

        for _ in 0..40 {
            dl.push_clip(ClipRect {
                x: 15.0,
                y: 15.0,
                w: 50.0,
                h: 50.0,
                radii: [0.0; 4],
            });
        }
        for _ in 0..40 {
            dl.pop_clip();
        }
        assert_eq!(dl.clip_depth, 1);
        dl.pop_clip();
        assert_eq!(dl.clip_depth, 0);

        assert_eq!(dl.slice().len(), 2);
        assert!((dl.slice()[0].clip_rect[0] - 10.0).abs() < 1e-5);
        assert!((dl.slice()[0].clip_rect[2] - 210.0).abs() < 1e-5);
    }

    #[test]
    fn nested_rounded_clip_preserves_parent_corner_radii() {
        let mut dl = UiDrawList::new();
        dl.push_clip(ClipRect {
            x: 0.0,
            y: 0.0,
            w: 100.0,
            h: 100.0,
            radii: [16.0; 4],
        });
        dl.push_clip(ClipRect {
            x: 0.0,
            y: 0.0,
            w: 100.0,
            h: 50.0,
            radii: [0.0; 4],
        });
        dl.add_rect(RectDesc {
            x: 0.0,
            y: 0.0,
            w: 100.0,
            h: 50.0,
            radii: [80.0; 4],
            ..Default::default()
        });

        let q = dl.slice()[0];
        assert!((q.clip_radii[0] - 16.0).abs() < 1e-4);
        assert!((q.clip_radii[1] - 16.0).abs() < 1e-4);
        assert!(q.clip_radii[2].abs() < 1e-4);
        assert!(q.clip_radii[3].abs() < 1e-4);
        assert!((q.radii[0] - 25.0).abs() < 1e-4);
        assert!((q.radii[2] - 25.0).abs() < 1e-4);
    }
}
