const std = @import("std");

pub const atlas = @import("atlas.zig");
pub const Atlas = atlas.Atlas;
pub const AtlasRegion = atlas.AtlasRegion;
pub const DirtyBand = atlas.DirtyBand;

pub const svg = @import("svg.zig");
pub const SvgCache = svg.SvgCache;

pub const font = @import("font.zig");
pub const FontAtlas = font.FontAtlas;
pub const FontId = font.FontId;
pub const FontMetrics = font.FontMetrics;
pub const CachedGlyph = font.CachedGlyph;
pub const PositionedGlyph = font.PositionedGlyph;
pub const GlyphKey = font.GlyphKey;
pub const TextBounds = font.TextBounds;

pub const draw_list = @import("draw_list.zig");
pub const UiDrawList = draw_list.UiDrawList;
pub const UiQuad = draw_list.UiQuad;
pub const UiLayer = draw_list.UiLayer;
pub const QuadKind = draw_list.QuadKind;
pub const ClipRect = draw_list.ClipRect;
pub const RectDesc = draw_list.RectDesc;
pub const ShadowDesc = draw_list.ShadowDesc;
pub const IconDesc = draw_list.IconDesc;
pub const GradientDesc = draw_list.GradientDesc;

test {
    std.testing.refAllDecls(@This());
    _ = atlas;
    _ = svg;
    _ = font;
    _ = draw_list;
}
