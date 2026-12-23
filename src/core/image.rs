use std::fs;
use std::path::Path;

use thiserror::Error;

pub const FILE_SIZE_MAX: usize = 64 * 1024 * 1024;
pub const DIMENSION_PX_MAX: u32 = 16384;

#[derive(Debug, Error)]
pub enum ImageError {
    #[error("invalid image data")]
    InvalidImage,
    #[error("image dimensions exceed limit")]
    ImageTooLarge,
    #[error("image file exceeds size limit")]
    FileTooLarge,
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("decode failed: {0}")]
    Decode(#[from] image::ImageError),
}

/// Decoded RGBA8 image.
#[derive(Clone, Debug)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

pub fn is_webp(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP"
}

/// Decodes PNG, JPEG, BMP, TGA, or WebP from memory into RGBA8 pixels.
/// Pass `max_dim_px > 0` to downscale images whose larger dimension exceeds the limit.
pub fn decode_memory(bytes: &[u8], max_dim_px: u32) -> Result<DecodedImage, ImageError> {
    if bytes.is_empty() {
        return Err(ImageError::InvalidImage);
    }
    let img = image::load_from_memory(bytes)?.to_rgba8();
    let (src_w, src_h) = img.dimensions();
    if src_w == 0 || src_h == 0 {
        return Err(ImageError::InvalidImage);
    }
    if src_w > DIMENSION_PX_MAX || src_h > DIMENSION_PX_MAX {
        return Err(ImageError::ImageTooLarge);
    }

    let raw = img.into_raw();
    if max_dim_px > 0 && (src_w > max_dim_px || src_h > max_dim_px) {
        let (dst_w, dst_h) = fit_dimensions(src_w, src_h, max_dim_px);
        let mut dst = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
        downsample_rgba(&raw, src_w, src_h, &mut dst, dst_w, dst_h);
        return Ok(DecodedImage {
            width: dst_w,
            height: dst_h,
            pixels: dst,
        });
    }

    Ok(DecodedImage {
        width: src_w,
        height: src_h,
        pixels: raw,
    })
}

/// Reads an image file from disk and decodes it into RGBA8 pixels.
pub fn decode_file(path: impl AsRef<Path>, max_dim_px: u32) -> Result<DecodedImage, ImageError> {
    let path = path.as_ref();
    if path.as_os_str().is_empty() {
        return Err(ImageError::InvalidImage);
    }
    let meta = fs::metadata(path)?;
    if meta.len() as usize > FILE_SIZE_MAX {
        return Err(ImageError::FileTooLarge);
    }
    let bytes = fs::read(path)?;
    decode_memory(&bytes, max_dim_px)
}

pub fn fit_dimensions(src_w: u32, src_h: u32, max_dim_px: u32) -> (u32, u32) {
    assert!(src_w > 0 && src_h > 0 && max_dim_px > 0);
    if src_w >= src_h {
        let h = (((src_h as u64) * (max_dim_px as u64)) / (src_w as u64)).max(1) as u32;
        (max_dim_px, h)
    } else {
        let w = (((src_w as u64) * (max_dim_px as u64)) / (src_h as u64)).max(1) as u32;
        (w, max_dim_px)
    }
}

/// Downscales straight RGBA8 pixels using an alpha-weighted area box filter.
pub fn downsample_rgba(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
) {
    assert!(src_w > 0 && src_h > 0 && dst_w > 0 && dst_h > 0);
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    assert!(src.len() >= sw * sh * 4);
    assert!(dst.len() >= dw * dh * 4);

    for y in 0..dh {
        let sy0 = (y * sh) / dh;
        let sy1 = ((y + 1) * sh).div_ceil(dh).min(sh).max(sy0 + 1);
        for x in 0..dw {
            let sx0 = (x * sw) / dw;
            let sx1 = ((x + 1) * sw).div_ceil(dw).min(sw).max(sx0 + 1);
            let mut sum_r: u32 = 0;
            let mut sum_g: u32 = 0;
            let mut sum_b: u32 = 0;
            let mut sum_a: u32 = 0;
            let mut count: u32 = 0;
            for sy in sy0..sy1 {
                let row = sy * sw * 4;
                for sx in sx0..sx1 {
                    let off = row + sx * 4;
                    let a = u32::from(src[off + 3]);
                    sum_r += u32::from(src[off]) * a;
                    sum_g += u32::from(src[off + 1]) * a;
                    sum_b += u32::from(src[off + 2]) * a;
                    sum_a += a;
                    count += 1;
                }
            }
            let dst_off = (y * dw + x) * 4;
            if let Some(r) = sum_r.checked_div(sum_a) {
                dst[dst_off] = r as u8;
                dst[dst_off + 1] = (sum_g / sum_a) as u8;
                dst[dst_off + 2] = (sum_b / sum_a) as u8;
                dst[dst_off + 3] = (sum_a / count) as u8;
            } else {
                dst[dst_off..dst_off + 4].fill(0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_webp_recognizes_header() {
        assert!(is_webp(b"RIFF\x1a\x00\x00\x00WEBPVP8L"));
        assert!(!is_webp(b"\x89PNG\r\n\x1a\n0000"));
        assert!(!is_webp(b"short"));
    }

    #[test]
    fn decode_memory_decodes_lossless_1x1_webp() {
        let webp_1x1: [u8; 34] = [
            0x52, 0x49, 0x46, 0x46, 0x1a, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x4c, 0x0d, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x10, 0x07, 0x10, 0x11,
            0x11, 0x88, 0x88, 0xfe, 0x07, 0x00,
        ];
        let img = decode_memory(&webp_1x1, 0).unwrap();
        assert_eq!(img.width, 1);
        assert_eq!(img.height, 1);
        assert_eq!(img.pixels.len(), 4);
    }

    #[test]
    fn downsample_rgba_averages_2x2_block() {
        let src = [
            100, 0, 0, 255, 200, 0, 0, 255, 100, 0, 0, 255, 200, 0, 0, 255,
        ];
        let mut dst = [0u8; 4];
        downsample_rgba(&src, 2, 2, &mut dst, 1, 1);
        assert_eq!(dst, [150, 0, 0, 255]);
    }
}
