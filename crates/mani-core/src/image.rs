use std::path::Path;

use crate::color::{linear_to_srgb, srgb_to_linear};
use crate::error::CoreError;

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
    let dst_w = (src.width / 2).max(1);
    let dst_h = (src.height / 2).max(1);
    let mut dst = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];

    let decode = |v: u8| -> f32 {
        let f = f32::from(v) / 255.0;
        match color_space {
            ColorSpace::Srgb => srgb_to_linear(f),
            ColorSpace::Linear => f,
        }
    };
    let encode = |v: f32| -> u8 {
        let f = match color_space {
            ColorSpace::Srgb => linear_to_srgb(v),
            ColorSpace::Linear => v,
        };
        unit_f32_to_u8(f)
    };

    for y in 0..dst_h {
        let sy0 = (y * 2).min(src.height - 1);
        let sy1 = (sy0 + 1).min(src.height - 1);
        for x in 0..dst_w {
            let sx0 = (x * 2).min(src.width - 1);
            let sx1 = (sx0 + 1).min(src.width - 1);

            let coords = [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)];
            let mut sum_rgb = [0.0f32; 3];
            let mut sum_a = 0.0f32;
            let mut weight = 0.0f32;

            for (sx, sy) in coords {
                let idx = ((sy * src.width + sx) as usize) * 4;
                let a = f32::from(src.rgba[idx + 3]) / 255.0;
                sum_a += a;
                if a > 0.0 {
                    sum_rgb[0] += decode(src.rgba[idx]) * a;
                    sum_rgb[1] += decode(src.rgba[idx + 1]) * a;
                    sum_rgb[2] += decode(src.rgba[idx + 2]) * a;
                    weight += a;
                }
            }

            let out = ((y * dst_w + x) as usize) * 4;
            if weight > 1e-6 {
                dst[out] = encode(sum_rgb[0] / weight);
                dst[out + 1] = encode(sum_rgb[1] / weight);
                dst[out + 2] = encode(sum_rgb[2] / weight);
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
    fn image_data_rejects_invalid_buffer_size() {
        assert!(ImageData::from_rgba(2, 2, vec![0; 4]).is_err());
        assert!(ImageData::from_rgba(0, 2, Vec::new()).is_err());
    }
}
