use std::path::Path;
use std::sync::LazyLock;

use crate::color::{linear_to_srgb, srgb_to_linear};
use crate::error::CoreError;

const LINEAR_LUT_LEN: usize = 4096;
const LINEAR_LUT_MAX_INDEX: f32 = (LINEAR_LUT_LEN - 1) as f32;

static SRGB_TO_LINEAR_LUT: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut table = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = srgb_to_linear(i as f32 / 255.0);
        i += 1;
    }
    table
});

static LINEAR_TO_SRGB_LUT: LazyLock<[u8; LINEAR_LUT_LEN]> = LazyLock::new(|| {
    let mut table = [0u8; LINEAR_LUT_LEN];
    let mut i = 0;
    while i < LINEAR_LUT_LEN {
        let linear = i as f32 / LINEAR_LUT_MAX_INDEX;
        table[i] = unit_f32_to_u8(linear_to_srgb(linear));
        i += 1;
    }
    table
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ColorSpace {
    #[default]
    Srgb,
    Linear,
}

#[derive(Debug, Clone)]
pub struct ImageData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl ImageData {
    pub fn from_rgba(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, CoreError> {
        if width == 0 || height == 0 {
            return Err(CoreError::InvalidDimensions { width, height });
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or(CoreError::InvalidDimensions { width, height })?;
        if rgba.len() != expected {
            return Err(CoreError::InvalidBufferSize {
                expected,
                actual: rgba.len(),
            });
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }
}

pub fn decode_memory(bytes: &[u8]) -> Result<ImageData, CoreError> {
    decode_memory_resized(bytes, None)
}

/// Decodes an image from memory and proportionally scales it down when `max_dim` is exceeded.
pub fn decode_memory_resized(bytes: &[u8], max_dim: Option<u32>) -> Result<ImageData, CoreError> {
    let img = image::load_from_memory(bytes)?;
    let (width, height) = (img.width(), img.height());
    let img = if let Some(limit) = max_dim {
        let (target_w, target_h) = fit_dimensions(width, height, limit)?;
        if (target_w, target_h) != (width, height) {
            img.resize_exact(target_w, target_h, image::imageops::FilterType::Triangle)
        } else {
            img
        }
    } else {
        img
    };
    let rgba = img.to_rgba8();
    let (out_w, out_h) = rgba.dimensions();
    ImageData::from_rgba(out_w, out_h, rgba.into_raw())
}

pub fn decode_file(path: impl AsRef<Path>) -> Result<ImageData, CoreError> {
    decode_file_resized(path, None)
}

/// Reads and decodes an image from disk, proportionally scaling down when `max_dim` is exceeded.
pub fn decode_file_resized(
    path: impl AsRef<Path>,
    max_dim: Option<u32>,
) -> Result<ImageData, CoreError> {
    let bytes = std::fs::read(path)?;
    decode_memory_resized(&bytes, max_dim)
}

/// Scales dimensions proportionally to fit within `max_dim`, returning `None` if zero.
pub fn fit_dimensions(width: u32, height: u32, max_dim: u32) -> Result<(u32, u32), CoreError> {
    if width == 0 || height == 0 || max_dim == 0 {
        return Err(CoreError::InvalidDimensions { width, height });
    }
    let longest = width.max(height);
    if longest <= max_dim {
        return Ok((width, height));
    }
    let scale = f64::from(max_dim) / f64::from(longest);
    let new_w = round_f64_to_u32(f64::from(width) * scale, max_dim).max(1);
    let new_h = round_f64_to_u32(f64::from(height) * scale, max_dim).max(1);
    Ok((new_w, new_h))
}

/// Alpha-weighted 2x2 box downsample for mipmap generation.
pub fn downsample_rgba(src: &ImageData, color_space: ColorSpace) -> Result<ImageData, CoreError> {
    match color_space {
        ColorSpace::Srgb => downsample_rgba_impl::<true>(src),
        ColorSpace::Linear => downsample_rgba_impl::<false>(src),
    }
}

fn downsample_rgba_impl<const IS_SRGB: bool>(src: &ImageData) -> Result<ImageData, CoreError> {
    let dst_w = (src.width / 2).max(1);
    let dst_h = (src.height / 2).max(1);
    let mut dst = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];

    let srgb_to_lin: &[f32; 256] = &SRGB_TO_LINEAR_LUT;
    let lin_to_srgb: &[u8; LINEAR_LUT_LEN] = &LINEAR_TO_SRGB_LUT;
    let src_w = src.width as usize;
    let src_h = src.height as usize;
    let dst_w_usize = dst_w as usize;
    let src_rgba = src.rgba.as_slice();
    const INV_255: f32 = 1.0 / 255.0;

    for y in 0..dst_h as usize {
        let sy0 = (y * 2).min(src_h - 1);
        let sy1 = (sy0 + 1).min(src_h - 1);
        let row0 = sy0 * src_w;
        let row1 = sy1 * src_w;
        let dst_row = y * dst_w_usize;

        for x in 0..dst_w_usize {
            let sx0 = (x * 2).min(src_w - 1);
            let sx1 = (sx0 + 1).min(src_w - 1);

            let offsets = [
                (row0 + sx0) * 4,
                (row0 + sx1) * 4,
                (row1 + sx0) * 4,
                (row1 + sx1) * 4,
            ];
            let mut sum_r = 0.0f32;
            let mut sum_g = 0.0f32;
            let mut sum_b = 0.0f32;
            let mut sum_a = 0.0f32;
            let mut weight = 0.0f32;

            for idx in offsets {
                let a_u8 = src_rgba[idx + 3];
                if a_u8 == 0 {
                    continue;
                }
                let a = f32::from(a_u8) * INV_255;
                sum_a += a;
                weight += a;
                if IS_SRGB {
                    sum_r += srgb_to_lin[usize::from(src_rgba[idx])] * a;
                    sum_g += srgb_to_lin[usize::from(src_rgba[idx + 1])] * a;
                    sum_b += srgb_to_lin[usize::from(src_rgba[idx + 2])] * a;
                } else {
                    sum_r += f32::from(src_rgba[idx]) * INV_255 * a;
                    sum_g += f32::from(src_rgba[idx + 1]) * INV_255 * a;
                    sum_b += f32::from(src_rgba[idx + 2]) * INV_255 * a;
                }
            }

            let out = (dst_row + x) * 4;
            if weight > 1e-6 {
                let inv_weight = 1.0 / weight;
                let r = sum_r * inv_weight;
                let g = sum_g * inv_weight;
                let b = sum_b * inv_weight;
                if IS_SRGB {
                    dst[out] = encode_srgb_lut(r, lin_to_srgb);
                    dst[out + 1] = encode_srgb_lut(g, lin_to_srgb);
                    dst[out + 2] = encode_srgb_lut(b, lin_to_srgb);
                } else {
                    dst[out] = unit_f32_to_u8(r);
                    dst[out + 1] = unit_f32_to_u8(g);
                    dst[out + 2] = unit_f32_to_u8(b);
                }
            }
            dst[out + 3] = unit_f32_to_u8(sum_a * 0.25);
        }
    }

    ImageData::from_rgba(dst_w, dst_h, dst)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "index is clamped to [0, LINEAR_LUT_LEN - 1]"
)]
fn encode_srgb_lut(linear: f32, lut: &[u8; LINEAR_LUT_LEN]) -> u8 {
    let clamped = linear.clamp(0.0, 1.0);
    // Use the exact linear toe below the sRGB threshold where the 4096-entry grid is coarsest.
    if clamped <= 0.003_130_8 {
        return unit_f32_to_u8(clamped * 12.92);
    }
    let idx = (clamped * LINEAR_LUT_MAX_INDEX + 0.5) as usize;
    lut[idx.min(LINEAR_LUT_LEN - 1)]
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "input is clamped to [0.0, 255.0]"
)]
fn unit_f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "input is clamped to [0.0, max_val]"
)]
fn round_f64_to_u32(v: f64, max_val: u32) -> u32 {
    v.clamp(0.0, f64::from(max_val)).round() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downsample_srgb_preserves_linear_light_average() {
        // 2x2 checkerboard of black (0) and white (255) in sRGB averages to 0.5 linear (~188 sRGB).
        let src = ImageData::from_rgba(
            2,
            2,
            vec![
                0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255,
            ],
        )
        .unwrap();
        let mip = downsample_rgba(&src, ColorSpace::Srgb).unwrap();
        assert_eq!((mip.width, mip.height), (1, 1));
        assert!((i16::from(mip.rgba[0]) - 188).abs() <= 2);
        assert_eq!(mip.rgba[3], 255);
    }

    #[test]
    fn downsample_srgb_lut_matches_reference_within_one_lsb() {
        for v in (0u8..=255).step_by(5) {
            let src = ImageData::from_rgba(
                2,
                2,
                vec![v, v, v, 255, v, v, v, 255, v, v, v, 255, v, v, v, 255],
            )
            .unwrap();
            let mip = downsample_rgba(&src, ColorSpace::Srgb).unwrap();
            assert!(
                (i16::from(mip.rgba[0]) - i16::from(v)).abs() <= 1,
                "v={v}, got={}",
                mip.rgba[0]
            );
        }
    }

    #[test]
    fn image_data_rejects_invalid_buffer_size() {
        assert!(ImageData::from_rgba(2, 2, vec![0; 4]).is_err());
        assert!(ImageData::from_rgba(0, 2, Vec::new()).is_err());
    }
}
