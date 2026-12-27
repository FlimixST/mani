use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::Vec2;
use mani_core::{DirtyTracker, LinearColor, Version};
use mani_gpu::TextureId;
use mani_shader::ShaderId;

use crate::atlas::AtlasRect;
use crate::error::Error2D;
use crate::font::ShapedText;

static NEXT_DRAW_LIST_ID: AtomicU64 = AtomicU64::new(1);

/// Monotonic identifier distinguishing separate [`UiDrawList`] instances in [`crate::UiRenderer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DrawListId(u64);

impl DrawListId {
    pub fn next() -> Self {
        Self(NEXT_DRAW_LIST_ID.fetch_add(1, Ordering::Relaxed))
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Axis-aligned clip rectangle with optional per-corner radii `[tl, tr, br, bl]` in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipRect {
    pub min: Vec2,
    pub max: Vec2,
    pub radii: [f32; 4],
}

impl ClipRect {
    pub const UNBOUNDED: Self = Self {
        min: Vec2::new(-1.0e9, -1.0e9),
        max: Vec2::new(1.0e9, 1.0e9),
        radii: [0.0; 4],
    };

    #[inline]
    pub const fn new(min: Vec2, max: Vec2) -> Self {
        Self {
            min,
            max,
            radii: [0.0; 4],
        }
    }

    #[inline]
    pub fn from_pos_size(pos: Vec2, size: Vec2) -> Self {
        Self {
            min: pos,
            max: pos + size.max(Vec2::ZERO),
            radii: [0.0; 4],
        }
    }

    #[inline]
    pub fn from_pos_size_rounded(pos: Vec2, size: Vec2, radii: [f32; 4]) -> Self {
        let clamped_size = size.max(Vec2::ZERO);
        Self {
            min: pos,
            max: pos + clamped_size,
            radii: clamp_clip_radii(radii, clamped_size.x, clamped_size.y),
        }
    }

    #[inline]
    pub fn with_radii(mut self, radii: [f32; 4]) -> Self {
        let size = (self.max - self.min).max(Vec2::ZERO);
        self.radii = clamp_clip_radii(radii, size.x, size.y);
        self
    }

    #[inline]
    pub fn intersect(self, other: Self) -> Self {
        let min = self.min.max(other.min);
        let max = self.max.min(other.max);
        let next = [min.x, min.y, max.x, max.y];
        let next_w = (max.x - min.x).max(0.0);
        let next_h = (max.y - min.y).max(0.0);
        let radii = intersect_clip_radii(
            self.to_array(),
            self.radii,
            other.to_array(),
            other.radii,
            next,
        );
        Self {
            min,
            max,
            radii: clamp_clip_radii(radii, next_w, next_h),
        }
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.max.x <= self.min.x || self.max.y <= self.min.y
    }

    #[inline]
    pub fn intersects_aabb(self, pos: Vec2, size: Vec2) -> bool {
        let max = pos + size;
        max.x > self.min.x && pos.x < self.max.x && max.y > self.min.y && pos.y < self.max.y
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 4] {
        [self.min.x, self.min.y, self.max.x, self.max.y]
    }
}

fn clamp_clip_radii(radii: [f32; 4], width: f32, height: f32) -> [f32; 4] {
    let limit = (width.min(height) * 0.5).max(0.0);
    radii.map(|r| {
        if r.is_finite() {
            r.clamp(0.0, limit)
        } else {
            0.0
        }
    })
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

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "radius is checked finite and clamped to [0, u16::MAX]"
)]
#[inline]
fn pack_radius_u16(radius: f32) -> u16 {
    if !radius.is_finite() || radius <= 0.0 {
        return 0;
    }
    let scaled = (radius * 16.0).round();
    if scaled >= f32::from(u16::MAX) {
        u16::MAX
    } else {
        scaled as u16
    }
}

#[inline]
fn pack_radii(radii: [f32; 4]) -> [u32; 2] {
    let r0 = u32::from(pack_radius_u16(radii[0]));
    let r1 = u32::from(pack_radius_u16(radii[1]));
    let r2 = u32::from(pack_radius_u16(radii[2]));
    let r3 = u32::from(pack_radius_u16(radii[3]));
    [r0 | (r1 << 16), r2 | (r3 << 16)]
}

/// Explicit primitive kind tag stored as `u32` in [`UiQuad`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum UiQuadKind {
    SolidRect = 0,
    GradientRect = 1,
    Textured = 2,
    TextMask = 3,
    Shadow = 4,
    ColorGlyph = 5,
}

/// Explicit `u32` bitflags for [`UiQuad`].
pub mod quad_flags {
    pub const NONE: u32 = 0;
    pub const HAS_BORDER: u32 = 1 << 0;
    pub const PREMULTIPLIED_TEXTURE: u32 = 1 << 1;
    pub const RADIAL_GRADIENT: u32 = 1 << 2;
}

/// GPU-ready instanced UI quad uploaded via storage buffer.
///
/// Mutually exclusive fields (`color_secondary`, `param0`, `param1`) are aliased by `kind`,
/// and corner/clip radii are packed as 1/16 px unsigned 16-bit fixed-point values.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct UiQuad {
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
    pub color: LinearColor,
    pub color_secondary: LinearColor,
    pub clip_rect: [f32; 4],
    pub corner_radii_packed: [u32; 2],
    pub clip_radii_packed: [u32; 2],
    pub param0: f32,
    pub param1: f32,
    pub kind: u32,
    pub flags: u32,
}

const _: () = assert!(size_of::<UiQuad>() == 112);

/// Parameters for a rounded rectangle with optional border and drop shadow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoundedRectDesc {
    pub pos: Vec2,
    pub size: Vec2,
    pub color: LinearColor,
    pub corner_radii: [f32; 4],
    pub border_width: f32,
    pub border_color: LinearColor,
    pub shadow_color: LinearColor,
    pub shadow_blur: f32,
    pub shadow_offset: Vec2,
    pub shadow_spread: f32,
}

impl Default for RoundedRectDesc {
    fn default() -> Self {
        Self {
            pos: Vec2::ZERO,
            size: Vec2::ZERO,
            color: LinearColor::WHITE,
            corner_radii: [0.0; 4],
            border_width: 0.0,
            border_color: LinearColor::TRANSPARENT,
            shadow_color: LinearColor::TRANSPARENT,
            shadow_blur: 0.0,
            shadow_offset: Vec2::ZERO,
            shadow_spread: 0.0,
        }
    }
}

/// Ordered draw command emitted by [`UiDrawList`].
#[derive(Debug, Clone, PartialEq)]
pub enum UiDrawCommand {
    /// Quads sampling the bound font/UI atlas (or solid/gradient/shadow SDF quads).
    AtlasQuads { range: Range<u32> },
    /// Quads sampling an external texture identified by [`TextureId`].
    TexturedQuads {
        texture_id: TextureId,
        range: Range<u32>,
    },
    /// Quad rendered with a custom WGSL shader and per-draw uniform payload.
    CustomShader {
        shader_id: ShaderId,
        pos: Vec2,
        size: Vec2,
        clip: ClipRect,
        uniform_offset: usize,
        uniform_len: usize,
    },
}

/// Pure-CPU retained 2D UI draw list with monotonic dirty tracking.
///
/// Callers can check [`Self::version`] or [`Self::needs_sync`] to skip GPU uploads and
/// re-rendering when the UI has not changed.
#[derive(Debug)]
pub struct UiDrawList {
    id: DrawListId,
    quads: Vec<UiQuad>,
    commands: Vec<UiDrawCommand>,
    custom_uniforms: Vec<u8>,
    clip_stack: Vec<ClipRect>,
    tracker: DirtyTracker,
}

impl Default for UiDrawList {
    fn default() -> Self {
        Self::new()
    }
}

impl UiDrawList {
    pub fn new() -> Self {
        Self {
            id: DrawListId::next(),
            quads: Vec::new(),
            commands: Vec::new(),
            custom_uniforms: Vec::new(),
            clip_stack: Vec::new(),
            tracker: DirtyTracker::new_dirty(),
        }
    }

    #[inline]
    pub const fn id(&self) -> DrawListId {
        self.id
    }

    /// Starts a new recording pass, clearing previous geometry and advancing [`Version`].
    pub fn begin(&mut self) {
        self.quads.clear();
        self.commands.clear();
        self.custom_uniforms.clear();
        self.clip_stack.clear();
        self.tracker.mark_dirty();
    }

    /// Clears all recorded commands; marks dirty only when content was non-empty.
    pub fn clear(&mut self) {
        let had_content =
            !self.quads.is_empty() || !self.commands.is_empty() || !self.custom_uniforms.is_empty();
        self.quads.clear();
        self.commands.clear();
        self.custom_uniforms.clear();
        self.clip_stack.clear();
        if had_content {
            self.tracker.mark_dirty();
        }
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
    pub fn mark_clean(&mut self) {
        self.tracker.mark_clean();
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    #[inline]
    pub fn quads(&self) -> &[UiQuad] {
        &self.quads
    }

    #[inline]
    pub fn commands(&self) -> &[UiDrawCommand] {
        &self.commands
    }

    #[inline]
    pub fn custom_uniform_slice(&self, offset: usize, len: usize) -> &[u8] {
        let end = offset.saturating_add(len).min(self.custom_uniforms.len());
        let start = offset.min(end);
        &self.custom_uniforms[start..end]
    }

    /// Pushes a clip rectangle intersected with the active clip region.
    pub fn push_clip(&mut self, rect: ClipRect) {
        let combined = match self.clip_stack.last() {
            Some(&top) => top.intersect(rect),
            None => rect,
        };
        self.clip_stack.push(combined);
    }

    /// Pops the top clip rectangle from the dynamic clip stack.
    pub fn pop_clip(&mut self) -> Result<ClipRect, Error2D> {
        self.clip_stack.pop().ok_or(Error2D::InvalidClipPop)
    }

    #[inline]
    pub fn current_clip(&self) -> ClipRect {
        self.clip_stack
            .last()
            .copied()
            .unwrap_or(ClipRect::UNBOUNDED)
    }

    #[inline]
    pub fn clip_depth(&self) -> usize {
        self.clip_stack.len()
    }

    /// Emits a solid axis-aligned rectangle.
    pub fn push_rect(&mut self, pos: Vec2, size: Vec2, color: LinearColor) {
        self.push_rounded_rect(&RoundedRectDesc {
            pos,
            size,
            color,
            ..RoundedRectDesc::default()
        });
    }

    /// Emits a rounded rectangle with optional border and soft drop shadow.
    pub fn push_rounded_rect(&mut self, desc: &RoundedRectDesc) {
        let clip = self.current_clip();
        if clip.is_empty() || desc.size.x <= 0.0 || desc.size.y <= 0.0 {
            return;
        }
        let clip_arr = clip.to_array();
        let clip_radii_packed = pack_radii(clip.radii);

        if desc.shadow_color.a > 0.0 && (desc.shadow_blur > 0.0 || desc.shadow_spread != 0.0) {
            let expand = desc.shadow_blur.max(0.0) * 2.0 + desc.shadow_spread;
            let shadow_pos = desc.pos + desc.shadow_offset - Vec2::splat(expand);
            let shadow_size = (desc.size + Vec2::splat(expand * 2.0)).max(Vec2::ZERO);
            if clip.intersects_aabb(shadow_pos, shadow_size) {
                let shadow_radii = desc.corner_radii.map(|r| (r + desc.shadow_spread).max(0.0));
                let shadow_quad = UiQuad {
                    pos: shadow_pos.to_array(),
                    size: shadow_size.to_array(),
                    uv_min: [0.0, 0.0],
                    uv_max: [1.0, 1.0],
                    color: desc.shadow_color,
                    color_secondary: LinearColor::TRANSPARENT,
                    clip_rect: clip_arr,
                    corner_radii_packed: pack_radii(shadow_radii),
                    clip_radii_packed,
                    param0: desc.shadow_blur.max(1.0),
                    param1: 0.0,
                    kind: UiQuadKind::Shadow as u32,
                    flags: quad_flags::NONE,
                };
                self.push_atlas_command_quad(shadow_quad);
            }
        }

        if !clip.intersects_aabb(desc.pos, desc.size) {
            return;
        }

        let has_border = desc.border_width > 0.0 && desc.border_color.a > 0.0;
        let flags = if has_border {
            quad_flags::HAS_BORDER
        } else {
            quad_flags::NONE
        };
        let quad = UiQuad {
            pos: desc.pos.to_array(),
            size: desc.size.to_array(),
            uv_min: [0.0, 0.0],
            uv_max: [1.0, 1.0],
            color: desc.color,
            color_secondary: desc.border_color,
            clip_rect: clip_arr,
            corner_radii_packed: pack_radii(desc.corner_radii),
            clip_radii_packed,
            param0: desc.border_width.max(0.0),
            param1: 0.0,
            kind: UiQuadKind::SolidRect as u32,
            flags,
        };
        self.push_atlas_command_quad(quad);
    }

    /// Emits a rounded linear-gradient rectangle oriented by `angle_rad`.
    pub fn push_gradient_rect(
        &mut self,
        pos: Vec2,
        size: Vec2,
        start_color: LinearColor,
        end_color: LinearColor,
        angle_rad: f32,
        corner_radii: [f32; 4],
    ) {
        self.push_gradient_rect_with_flags(
            pos,
            size,
            start_color,
            end_color,
            angle_rad,
            corner_radii,
            quad_flags::NONE,
        );
    }

    /// Emits a rounded radial-gradient rectangle from center (`start_color`) to edge (`end_color`).
    pub fn push_radial_gradient_rect(
        &mut self,
        pos: Vec2,
        size: Vec2,
        start_color: LinearColor,
        end_color: LinearColor,
        corner_radii: [f32; 4],
    ) {
        self.push_gradient_rect_with_flags(
            pos,
            size,
            start_color,
            end_color,
            0.0,
            corner_radii,
            quad_flags::RADIAL_GRADIENT,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn push_gradient_rect_with_flags(
        &mut self,
        pos: Vec2,
        size: Vec2,
        start_color: LinearColor,
        end_color: LinearColor,
        angle_rad: f32,
        corner_radii: [f32; 4],
        flags: u32,
    ) {
        let clip = self.current_clip();
        if clip.is_empty() || size.x <= 0.0 || size.y <= 0.0 || !clip.intersects_aabb(pos, size) {
            return;
        }
        let (sin_a, cos_a) = if (flags & quad_flags::RADIAL_GRADIENT) != 0 || angle_rad == 0.0 {
            (0.0, 1.0)
        } else {
            angle_rad.sin_cos()
        };
        let quad = UiQuad {
            pos: pos.to_array(),
            size: size.to_array(),
            uv_min: [0.0, 0.0],
            uv_max: [1.0, 1.0],
            color: start_color,
            color_secondary: end_color,
            clip_rect: clip.to_array(),
            corner_radii_packed: pack_radii(corner_radii),
            clip_radii_packed: pack_radii(clip.radii),
            param0: cos_a,
            param1: sin_a,
            kind: UiQuadKind::GradientRect as u32,
            flags,
        };
        self.push_atlas_command_quad(quad);
    }

    /// Emits a textured quad referencing an external GPU texture by [`TextureId`].
    #[allow(clippy::too_many_arguments)]
    pub fn push_textured_quad(
        &mut self,
        texture_id: TextureId,
        pos: Vec2,
        size: Vec2,
        uv_min: Vec2,
        uv_max: Vec2,
        tint: LinearColor,
        corner_radii: [f32; 4],
    ) {
        let clip = self.current_clip();
        if clip.is_empty() || size.x <= 0.0 || size.y <= 0.0 || !clip.intersects_aabb(pos, size) {
            return;
        }
        let quad = UiQuad {
            pos: pos.to_array(),
            size: size.to_array(),
            uv_min: uv_min.to_array(),
            uv_max: uv_max.to_array(),
            color: tint,
            color_secondary: LinearColor::TRANSPARENT,
            clip_rect: clip.to_array(),
            corner_radii_packed: pack_radii(corner_radii),
            clip_radii_packed: pack_radii(clip.radii),
            param0: 0.0,
            param1: 0.0,
            kind: UiQuadKind::Textured as u32,
            flags: quad_flags::NONE,
        };
        self.push_textured_command_quad(texture_id, quad);
    }

    /// Emits a quad sampling a region of the active font or icon atlas.
    pub fn push_atlas_quad(
        &mut self,
        rect: AtlasRect,
        atlas_size: (u32, u32),
        pos: Vec2,
        size: Vec2,
        tint: LinearColor,
        is_alpha_mask: bool,
    ) {
        let clip = self.current_clip();
        if clip.is_empty()
            || rect.is_empty()
            || size.x <= 0.0
            || size.y <= 0.0
            || !clip.intersects_aabb(pos, size)
        {
            return;
        }
        let uv_min = rect.uv_min(atlas_size.0, atlas_size.1);
        let uv_max = rect.uv_max(atlas_size.0, atlas_size.1);
        let kind = if is_alpha_mask {
            UiQuadKind::TextMask as u32
        } else {
            UiQuadKind::Textured as u32
        };
        let quad = UiQuad {
            pos: pos.to_array(),
            size: size.to_array(),
            uv_min: uv_min.to_array(),
            uv_max: uv_max.to_array(),
            color: tint,
            color_secondary: LinearColor::TRANSPARENT,
            clip_rect: clip.to_array(),
            corner_radii_packed: [0, 0],
            clip_radii_packed: pack_radii(clip.radii),
            param0: 0.0,
            param1: 0.0,
            kind,
            flags: quad_flags::NONE,
        };
        self.push_atlas_command_quad(quad);
    }

    /// Emits an untinted RGBA glyph quad sampling the color glyph atlas.
    pub fn push_color_glyph_quad(
        &mut self,
        rect: AtlasRect,
        color_atlas_size: (u32, u32),
        pos: Vec2,
        size: Vec2,
        alpha: f32,
    ) {
        let clip = self.current_clip();
        if clip.is_empty()
            || rect.is_empty()
            || size.x <= 0.0
            || size.y <= 0.0
            || !clip.intersects_aabb(pos, size)
        {
            return;
        }
        let uv_min = rect.uv_min(color_atlas_size.0, color_atlas_size.1);
        let uv_max = rect.uv_max(color_atlas_size.0, color_atlas_size.1);
        let quad = UiQuad {
            pos: pos.to_array(),
            size: size.to_array(),
            uv_min: uv_min.to_array(),
            uv_max: uv_max.to_array(),
            color: LinearColor::WHITE.with_alpha(alpha.clamp(0.0, 1.0)),
            color_secondary: LinearColor::TRANSPARENT,
            clip_rect: clip.to_array(),
            corner_radii_packed: [0, 0],
            clip_radii_packed: pack_radii(clip.radii),
            param0: 0.0,
            param1: 0.0,
            kind: UiQuadKind::ColorGlyph as u32,
            flags: quad_flags::NONE,
        };
        self.push_atlas_command_quad(quad);
    }

    /// Emits all rasterized glyphs of a [`ShapedText`] run at `origin`.
    pub fn push_text_run(
        &mut self,
        origin: Vec2,
        shaped: &ShapedText,
        atlas_size: (u32, u32),
        color: LinearColor,
    ) {
        self.push_text_run_with_color_atlas(origin, shaped, atlas_size, atlas_size, color);
    }

    /// Emits all rasterized glyphs of a [`ShapedText`] run using explicit mask and color atlas sizes.
    pub fn push_text_run_with_color_atlas(
        &mut self,
        origin: Vec2,
        shaped: &ShapedText,
        mask_atlas_size: (u32, u32),
        color_atlas_size: (u32, u32),
        color: LinearColor,
    ) {
        let clip = self.current_clip();
        if clip.is_empty() || shaped.glyphs.is_empty() {
            return;
        }

        // Snap run origin to integer pixels so glyphs align with the rasterized grid.
        let snapped_origin = origin.round();
        // Pad run bounds to account for italic overhang and ascender/descender bearing.
        let pad = shaped.metrics.height.max(32.0);
        let run_min = snapped_origin - Vec2::splat(pad);
        let run_size = Vec2::new(
            shaped.metrics.width + pad * 2.0,
            shaped.metrics.height + pad * 2.0,
        );
        if !clip.intersects_aabb(run_min, run_size) {
            return;
        }

        let Ok(start_index) = u32::try_from(self.quads.len()) else {
            return;
        };

        let inv_mask_w = if mask_atlas_size.0 > 0 {
            1.0 / mask_atlas_size.0 as f32
        } else {
            0.0
        };
        let inv_mask_h = if mask_atlas_size.1 > 0 {
            1.0 / mask_atlas_size.1 as f32
        } else {
            0.0
        };
        let inv_color_w = if color_atlas_size.0 > 0 {
            1.0 / color_atlas_size.0 as f32
        } else {
            0.0
        };
        let inv_color_h = if color_atlas_size.1 > 0 {
            1.0 / color_atlas_size.1 as f32
        } else {
            0.0
        };
        let clip_arr = clip.to_array();
        let clip_radii_packed = pack_radii(clip.radii);
        let color_glyph_tint = LinearColor::WHITE.with_alpha(color.a.clamp(0.0, 1.0));

        self.quads.reserve(shaped.glyphs.len());
        for glyph in &shaped.glyphs {
            if glyph.rect.is_empty() || glyph.size.x <= 0.0 || glyph.size.y <= 0.0 {
                continue;
            }
            let pos = snapped_origin + glyph.offset;
            if !clip.intersects_aabb(pos, glyph.size) {
                continue;
            }
            let (inv_w, inv_h, quad_color, kind) = if glyph.is_color {
                (
                    inv_color_w,
                    inv_color_h,
                    color_glyph_tint,
                    UiQuadKind::ColorGlyph as u32,
                )
            } else {
                (inv_mask_w, inv_mask_h, color, UiQuadKind::TextMask as u32)
            };
            let rx = glyph.rect.x as f32;
            let ry = glyph.rect.y as f32;
            let rx_max = glyph.rect.x.saturating_add(glyph.rect.width) as f32;
            let ry_max = glyph.rect.y.saturating_add(glyph.rect.height) as f32;
            self.quads.push(UiQuad {
                pos: pos.to_array(),
                size: glyph.size.to_array(),
                uv_min: [rx * inv_w, ry * inv_h],
                uv_max: [rx_max * inv_w, ry_max * inv_h],
                color: quad_color,
                color_secondary: LinearColor::TRANSPARENT,
                clip_rect: clip_arr,
                corner_radii_packed: [0, 0],
                clip_radii_packed,
                param0: 0.0,
                param1: 0.0,
                kind,
                flags: quad_flags::NONE,
            });
        }

        let Ok(end_index) = u32::try_from(self.quads.len()) else {
            return;
        };
        if end_index > start_index {
            match self.commands.last_mut() {
                Some(UiDrawCommand::AtlasQuads { range }) if range.end == start_index => {
                    range.end = end_index;
                }
                _ => {
                    self.commands.push(UiDrawCommand::AtlasQuads {
                        range: start_index..end_index,
                    });
                }
            }
            self.tracker.mark_dirty();
        }
    }

    /// Emits a quad rendered by a custom shader from `ShaderRegistry` with inline uniform bytes.
    pub fn push_custom_shader(
        &mut self,
        shader_id: ShaderId,
        pos: Vec2,
        size: Vec2,
        uniform_bytes: &[u8],
    ) {
        let clip = self.current_clip();
        if clip.is_empty() || size.x <= 0.0 || size.y <= 0.0 || !clip.intersects_aabb(pos, size) {
            return;
        }
        let uniform_offset = self.custom_uniforms.len();
        self.custom_uniforms.extend_from_slice(uniform_bytes);
        self.commands.push(UiDrawCommand::CustomShader {
            shader_id,
            pos,
            size,
            clip,
            uniform_offset,
            uniform_len: uniform_bytes.len(),
        });
        self.tracker.mark_dirty();
    }

    fn push_atlas_command_quad(&mut self, quad: UiQuad) {
        let Ok(index) = u32::try_from(self.quads.len()) else {
            return;
        };
        self.quads.push(quad);
        let next = index.saturating_add(1);
        match self.commands.last_mut() {
            Some(UiDrawCommand::AtlasQuads { range }) if range.end == index => {
                range.end = next;
            }
            _ => {
                self.commands
                    .push(UiDrawCommand::AtlasQuads { range: index..next });
            }
        }
        self.tracker.mark_dirty();
    }

    fn push_textured_command_quad(&mut self, texture_id: TextureId, quad: UiQuad) {
        let Ok(index) = u32::try_from(self.quads.len()) else {
            return;
        };
        self.quads.push(quad);
        let next = index.saturating_add(1);
        match self.commands.last_mut() {
            Some(UiDrawCommand::TexturedQuads {
                texture_id: prev_id,
                range,
            }) if *prev_id == texture_id && range.end == index => {
                range.end = next;
            }
            _ => {
                self.commands.push(UiDrawCommand::TexturedQuads {
                    texture_id,
                    range: index..next,
                });
            }
        }
        self.tracker.mark_dirty();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_tracking_skips_when_clean_and_bumps_on_mutation() {
        let mut list = UiDrawList::new();
        assert!(list.is_dirty());

        list.push_rect(
            Vec2::new(10.0, 20.0),
            Vec2::new(100.0, 40.0),
            LinearColor::WHITE,
        );
        let v1 = list.version();
        list.mark_clean();
        assert!(!list.is_dirty());
        assert!(!list.needs_sync(v1));

        // Unchanged list stays clean across frames.
        assert_eq!(list.version(), v1);

        // Mutating advances version and flags consumers.
        list.push_gradient_rect(
            Vec2::ZERO,
            Vec2::new(50.0, 50.0),
            LinearColor::BLACK,
            LinearColor::WHITE,
            0.5,
            [4.0; 4],
        );
        assert!(list.is_dirty());
        assert!(list.needs_sync(v1));
        assert_eq!(list.quads().len(), 2);
        assert_eq!(list.commands().len(), 1);
    }

    #[test]
    fn dynamic_clip_stack_exceeds_32_levels_and_intersects() {
        let mut list = UiDrawList::new();
        for i in 0..48u32 {
            let offset = i as f32;
            list.push_clip(ClipRect::new(
                Vec2::new(offset, offset),
                Vec2::new(200.0 - offset, 200.0 - offset),
            ));
        }
        assert_eq!(list.clip_depth(), 48);
        assert_eq!(
            list.current_clip(),
            ClipRect::new(Vec2::new(47.0, 47.0), Vec2::new(153.0, 153.0))
        );

        for _ in 0..48 {
            assert!(list.pop_clip().is_ok());
        }
        assert!(matches!(list.pop_clip(), Err(Error2D::InvalidClipPop)));
    }

    #[test]
    fn cpu_clip_culling_drops_quads_outside_clip_rect() {
        let mut list = UiDrawList::new();
        list.push_clip(ClipRect::from_pos_size(
            Vec2::new(100.0, 100.0),
            Vec2::splat(50.0),
        ));
        list.push_rect(Vec2::ZERO, Vec2::splat(50.0), LinearColor::WHITE);
        list.push_rect(
            Vec2::new(200.0, 200.0),
            Vec2::splat(50.0),
            LinearColor::WHITE,
        );
        assert_eq!(list.quads().len(), 0);

        // Partially overlapping rect is kept.
        list.push_rect(Vec2::new(90.0, 90.0), Vec2::splat(20.0), LinearColor::WHITE);
        assert_eq!(list.quads().len(), 1);
        let _ = list.pop_clip();
    }

    #[test]
    fn textured_quads_batch_by_texture_id() {
        let mut list = UiDrawList::new();
        let tex_a = TextureId::next();
        let tex_b = TextureId::next();

        list.push_textured_quad(
            tex_a,
            Vec2::ZERO,
            Vec2::splat(32.0),
            Vec2::ZERO,
            Vec2::ONE,
            LinearColor::WHITE,
            [0.0; 4],
        );
        list.push_textured_quad(
            tex_a,
            Vec2::new(40.0, 0.0),
            Vec2::splat(32.0),
            Vec2::ZERO,
            Vec2::ONE,
            LinearColor::WHITE,
            [0.0; 4],
        );
        list.push_textured_quad(
            tex_b,
            Vec2::new(80.0, 0.0),
            Vec2::splat(32.0),
            Vec2::ZERO,
            Vec2::ONE,
            LinearColor::WHITE,
            [0.0; 4],
        );

        assert_eq!(list.quads().len(), 3);
        assert_eq!(list.commands().len(), 2);
    }

    #[test]
    fn text_run_emits_tinted_mask_and_untinted_color_glyph_quads() {
        use crate::font::{FontAtlas, GlyphPlacement, TextMetrics};

        let mut fonts = FontAtlas::new_empty(64, 64).unwrap();
        let mask_rect = fonts
            .atlas_mut()
            .insert_alpha(8, 12, &[255u8; 8 * 12])
            .unwrap();
        let color_rect = fonts
            .color_atlas_mut()
            .insert_rgba(16, 16, &[255u8; 16 * 16 * 4])
            .unwrap();

        let shaped = ShapedText {
            glyphs: vec![
                GlyphPlacement {
                    rect: mask_rect,
                    offset: Vec2::new(0.0, 2.0),
                    size: Vec2::new(8.0, 12.0),
                    is_color: false,
                },
                GlyphPlacement {
                    rect: color_rect,
                    offset: Vec2::new(10.0, 0.0),
                    size: Vec2::new(16.0, 16.0),
                    is_color: true,
                },
            ],
            metrics: TextMetrics {
                width: 26.0,
                height: 16.0,
                line_count: 1,
            },
        };

        let text_color = LinearColor::new(0.8, 0.2, 0.1, 0.75);
        let mut list = UiDrawList::new();
        list.push_text_run_with_color_atlas(
            Vec2::new(4.0, 6.0),
            &shaped,
            fonts.atlas().size(),
            fonts.color_atlas().size(),
            text_color,
        );

        assert_eq!(list.quads().len(), 2);
        assert_eq!(
            list.commands(),
            &[UiDrawCommand::AtlasQuads { range: 0..2 }]
        );

        let mask_quad = list.quads()[0];
        assert_eq!(mask_quad.kind, UiQuadKind::TextMask as u32);
        assert_eq!(mask_quad.color, text_color);

        let color_quad = list.quads()[1];
        assert_eq!(color_quad.kind, UiQuadKind::ColorGlyph as u32);
        assert_eq!(color_quad.color, LinearColor::WHITE.with_alpha(0.75));
        assert_eq!(color_quad.uv_min, color_rect.uv_min(64, 64).to_array());
        assert_eq!(color_quad.uv_max, color_rect.uv_max(64, 64).to_array());
    }
}
