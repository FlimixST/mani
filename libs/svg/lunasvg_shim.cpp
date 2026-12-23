#include <cstddef>
#include <cstdint>
#include <cstring>
#include <lunasvg.h>

namespace {

int rasterize_document(const lunasvg::Document &doc, int width, int height, uint8_t *out_rgba) {
    if (width <= 0 || height <= 0 || out_rgba == nullptr) return 0;

    const float doc_w = doc.width();
    const float doc_h = doc.height();
    if (doc_w <= 0.0f || doc_h <= 0.0f) return 0;

    const float sx = static_cast<float>(width) / doc_w;
    const float sy = static_cast<float>(height) / doc_h;
    const float scale = sx < sy ? sx : sy;
    const float tx = (static_cast<float>(width) - doc_w * scale) * 0.5f;
    const float ty = (static_cast<float>(height) - doc_h * scale) * 0.5f;

    std::memset(out_rgba, 0, static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4u);
    lunasvg::Bitmap bitmap(out_rgba, width, height, width * 4);
    if (bitmap.isNull()) return 0;

    doc.render(bitmap, lunasvg::Matrix(scale, 0.0f, 0.0f, scale, tx, ty));
    bitmap.convertToRGBA();
    return 1;
}

} // namespace

extern "C" {

int z3d_svg_rasterize_memory(
    const char *svg_bytes,
    std::size_t svg_len,
    int width,
    int height,
    uint8_t *out_rgba
) {
    if (svg_bytes == nullptr || svg_len == 0) return 0;
    auto doc = lunasvg::Document::loadFromData(svg_bytes, svg_len);
    if (!doc) return 0;
    return rasterize_document(*doc, width, height, out_rgba);
}

int z3d_svg_rasterize_file(
    const char *path,
    int width,
    int height,
    uint8_t *out_rgba
) {
    if (path == nullptr || path[0] == '\0') return 0;
    auto doc = lunasvg::Document::loadFromFile(path);
    if (!doc) return 0;
    return rasterize_document(*doc, width, height, out_rgba);
}

} // extern "C"
