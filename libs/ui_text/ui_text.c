#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <ft2build.h>
#include FT_FREETYPE_H
#include FT_MULTIPLE_MASTERS_H
#include <hb.h>
#include <hb-ft.h>

typedef struct Z3dTextContext {
    FT_Library ft;
    hb_buffer_t *hb_buf;
} Z3dTextContext;

typedef struct Z3dFontFace {
    FT_Library ft_lib;
    FT_Face ft_face;
    hb_font_t *hb_font;
    uint8_t *owned_bytes;
    uint32_t current_px;
} Z3dFontFace;

typedef struct Z3dShapedGlyph {
    uint32_t glyph_id;
    uint32_t cluster;
    float x_advance;
    float y_advance;
    float x_offset;
    float y_offset;
} Z3dShapedGlyph;

typedef struct Z3dGlyphBitmap {
    int32_t bearing_x;
    int32_t bearing_y;
    uint32_t width;
    uint32_t height;
    int32_t pitch;
    const uint8_t *pixels;
    uint32_t is_color;
} Z3dGlyphBitmap;

typedef struct Z3dFontMetrics {
    float ascender;
    float descender;
    float line_height;
} Z3dFontMetrics;

Z3dTextContext *z3d_text_init(void) {
    Z3dTextContext *ctx = (Z3dTextContext *)calloc(1, sizeof(Z3dTextContext));
    if (!ctx) return NULL;
    if (FT_Init_FreeType(&ctx->ft) != 0) {
        free(ctx);
        return NULL;
    }
    ctx->hb_buf = hb_buffer_create();
    if (!ctx->hb_buf) {
        FT_Done_FreeType(ctx->ft);
        free(ctx);
        return NULL;
    }
    return ctx;
}

void z3d_text_deinit(Z3dTextContext *ctx) {
    if (!ctx) return;
    if (ctx->hb_buf) hb_buffer_destroy(ctx->hb_buf);
    if (ctx->ft) FT_Done_FreeType(ctx->ft);
    free(ctx);
}

static int ensure_pixel_size(Z3dFontFace *face, uint32_t px_size) {
    if (px_size == 0) px_size = 16;
    if (face->current_px == px_size) return 1;
    if (FT_IS_SCALABLE(face->ft_face)) {
        if (FT_Set_Pixel_Sizes(face->ft_face, 0, px_size) != 0) return 0;
    } else if (face->ft_face->num_fixed_sizes > 0) {
        int best = 0;
        int best_diff = 1 << 30;
        for (int i = 0; i < face->ft_face->num_fixed_sizes; i++) {
            int h = face->ft_face->available_sizes[i].height;
            int diff = h > (int)px_size ? h - (int)px_size : (int)px_size - h;
            if (diff < best_diff) {
                best_diff = diff;
                best = i;
            }
        }
        if (FT_Select_Size(face->ft_face, best) != 0) return 0;
    } else {
        return 0;
    }
    face->current_px = px_size;
    if (face->hb_font) hb_ft_font_changed(face->hb_font);
    return 1;
}

Z3dFontFace *z3d_text_load_font_file(Z3dTextContext *ctx, const char *path) {
    if (!ctx || !path) return NULL;
    Z3dFontFace *face = (Z3dFontFace *)calloc(1, sizeof(Z3dFontFace));
    if (!face) return NULL;
    face->ft_lib = ctx->ft;
    if (FT_New_Face(ctx->ft, path, 0, &face->ft_face) != 0) {
        free(face);
        return NULL;
    }
    ensure_pixel_size(face, 16);
    face->hb_font = hb_ft_font_create_referenced(face->ft_face);
    if (!face->hb_font) {
        FT_Done_Face(face->ft_face);
        free(face);
        return NULL;
    }
    hb_ft_font_set_load_flags(face->hb_font, FT_LOAD_COLOR | FT_LOAD_TARGET_LIGHT);
    return face;
}

Z3dFontFace *z3d_text_load_font_memory(
    Z3dTextContext *ctx,
    const uint8_t *bytes,
    size_t len
) {
    if (!ctx || !bytes || len == 0) return NULL;
    Z3dFontFace *face = (Z3dFontFace *)calloc(1, sizeof(Z3dFontFace));
    if (!face) return NULL;
    face->ft_lib = ctx->ft;
    face->owned_bytes = (uint8_t *)malloc(len);
    if (!face->owned_bytes) {
        free(face);
        return NULL;
    }
    memcpy(face->owned_bytes, bytes, len);
    if (FT_New_Memory_Face(ctx->ft, face->owned_bytes, (FT_Long)len, 0, &face->ft_face) != 0) {
        free(face->owned_bytes);
        free(face);
        return NULL;
    }
    ensure_pixel_size(face, 16);
    face->hb_font = hb_ft_font_create_referenced(face->ft_face);
    if (!face->hb_font) {
        FT_Done_Face(face->ft_face);
        free(face->owned_bytes);
        free(face);
        return NULL;
    }
    hb_ft_font_set_load_flags(face->hb_font, FT_LOAD_COLOR | FT_LOAD_TARGET_LIGHT);
    return face;
}

void z3d_text_free_font(Z3dFontFace *face) {
    if (!face) return;
    if (face->hb_font) hb_font_destroy(face->hb_font);
    if (face->ft_face) FT_Done_Face(face->ft_face);
    if (face->owned_bytes) free(face->owned_bytes);
    free(face);
}

int z3d_text_font_metrics(Z3dFontFace *face, uint32_t px_size, Z3dFontMetrics *out) {
    if (!face || !out) return 0;
    if (!ensure_pixel_size(face, px_size)) return 0;
    out->ascender = (float)face->ft_face->size->metrics.ascender / 64.0f;
    out->descender = (float)face->ft_face->size->metrics.descender / 64.0f;
    out->line_height = (float)face->ft_face->size->metrics.height / 64.0f;
    return 1;
}

uint32_t z3d_text_has_codepoint(Z3dFontFace *face, uint32_t codepoint) {
    if (!face) return 0;
    return (uint32_t)FT_Get_Char_Index(face->ft_face, codepoint);
}

uint32_t z3d_text_shape(
    Z3dTextContext *ctx,
    Z3dFontFace *face,
    uint32_t px_size,
    const char *utf8,
    int32_t utf8_len,
    Z3dShapedGlyph *out_glyphs,
    uint32_t max_glyphs
) {
    if (!ctx || !face || !utf8 || utf8_len <= 0 || !out_glyphs || max_glyphs == 0) return 0;
    if (!ensure_pixel_size(face, px_size)) return 0;

    hb_buffer_clear_contents(ctx->hb_buf);
    hb_buffer_add_utf8(ctx->hb_buf, utf8, utf8_len, 0, utf8_len);
    hb_buffer_guess_segment_properties(ctx->hb_buf);
    hb_shape(face->hb_font, ctx->hb_buf, NULL, 0);

    unsigned int count = 0;
    hb_glyph_info_t *infos = hb_buffer_get_glyph_infos(ctx->hb_buf, &count);
    hb_glyph_position_t *pos = hb_buffer_get_glyph_positions(ctx->hb_buf, &count);

    uint32_t n = count < max_glyphs ? (uint32_t)count : max_glyphs;
    for (uint32_t i = 0; i < n; i++) {
        out_glyphs[i].glyph_id = infos[i].codepoint;
        out_glyphs[i].cluster = infos[i].cluster;
        out_glyphs[i].x_advance = (float)pos[i].x_advance / 64.0f;
        out_glyphs[i].y_advance = (float)pos[i].y_advance / 64.0f;
        out_glyphs[i].x_offset = (float)pos[i].x_offset / 64.0f;
        out_glyphs[i].y_offset = (float)pos[i].y_offset / 64.0f;
    }
    return n;
}

int z3d_text_rasterize_glyph(
    Z3dFontFace *face,
    uint32_t px_size,
    uint32_t glyph_id,
    Z3dGlyphBitmap *out
) {
    if (!face || !out) return 0;
    if (!ensure_pixel_size(face, px_size)) return 0;
    if (FT_Load_Glyph(face->ft_face, glyph_id, FT_LOAD_RENDER | FT_LOAD_COLOR | FT_LOAD_TARGET_LIGHT) != 0) {
        return 0;
    }
    FT_GlyphSlot slot = face->ft_face->glyph;
    out->bearing_x = slot->bitmap_left;
    out->bearing_y = slot->bitmap_top;
    out->width = slot->bitmap.width;
    out->height = slot->bitmap.rows;
    out->pitch = slot->bitmap.pitch;
    out->pixels = slot->bitmap.buffer;
    out->is_color = (slot->bitmap.pixel_mode == FT_PIXEL_MODE_BGRA) ? 1 : 0;
    return 1;
}

int z3d_text_set_variations(
    Z3dFontFace *face,
    const uint32_t *tags,
    const float *values,
    uint32_t count
) {
    if (!face || !tags || !values || count == 0) return 0;
    uint32_t n = count > 16 ? 16 : count;

    FT_MM_Var *mm = NULL;
    if (FT_Get_MM_Var(face->ft_face, &mm) == 0 && mm != NULL) {
        uint32_t num_axes = mm->num_axis > 16 ? 16 : mm->num_axis;
        FT_Fixed coords[16];
        for (uint32_t i = 0; i < num_axes; i++) {
            coords[i] = mm->axis[i].def;
            for (uint32_t j = 0; j < n; j++) {
                if ((uint32_t)mm->axis[i].tag == tags[j]) {
                    float min_v = (float)mm->axis[i].minimum / 65536.0f;
                    float max_v = (float)mm->axis[i].maximum / 65536.0f;
                    float v = values[j];
                    if (v < min_v) v = min_v;
                    if (v > max_v) v = max_v;
                    coords[i] = (FT_Fixed)(v * 65536.0f);
                }
            }
        }
        FT_Set_Var_Design_Coordinates(face->ft_face, num_axes, coords);
        FT_Done_MM_Var(face->ft_lib, mm);
    }

    if (face->hb_font) {
        hb_variation_t hb_vars[16];
        for (uint32_t j = 0; j < n; j++) {
            hb_vars[j].tag = (hb_tag_t)tags[j];
            hb_vars[j].value = values[j];
        }
        hb_font_set_variations(face->hb_font, hb_vars, n);
        hb_ft_font_changed(face->hb_font);
    }
    return 1;
}
