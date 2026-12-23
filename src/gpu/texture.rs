use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::asset::{TextureColorSpace, TextureData, TextureSource};
use crate::core::color;
use crate::core::image::{self, ImageError};
use crate::gpu::device::Device;

static NEXT_TEXTURE_ID: AtomicU64 = AtomicU64::new(1);

pub struct GpuTexture {
    pub id: u64,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width_px: u32,
    pub height_px: u32,
    pub mip_levels: u32,
    pub color_space: TextureColorSpace,
}

pub fn compute_mip_level_count(width_px: u32, height_px: u32) -> u32 {
    assert!(width_px > 0 && height_px > 0);
    let mut dim = width_px.max(height_px);
    let mut levels = 1u32;
    while dim > 1 {
        dim >>= 1;
        levels += 1;
    }
    levels
}

pub const fn format_for_color_space(color_space: TextureColorSpace) -> wgpu::TextureFormat {
    match color_space {
        TextureColorSpace::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        TextureColorSpace::Linear => wgpu::TextureFormat::Rgba8Unorm,
    }
}

impl GpuTexture {
    /// Uploads an RGBA8 image with optional mipmap chain. sRGB textures are downsampled
    /// in linear light so minified mip levels do not darken.
    pub fn upload_rgba8(
        device: &Device,
        width_px: u32,
        height_px: u32,
        pixels: &[u8],
        color_space: TextureColorSpace,
        generate_mips: bool,
    ) -> Self {
        assert!(width_px > 0 && height_px > 0);
        assert!(pixels.len() >= (width_px as usize) * (height_px as usize) * 4);

        let mip_levels = if generate_mips {
            compute_mip_level_count(width_px, height_px)
        } else {
            1
        };
        let format = format_for_color_space(color_space);

        let texture = device.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani-texture"),
            size: wgpu::Extent3d {
                width: width_px,
                height: height_px,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(format),
            dimension: Some(wgpu::TextureViewDimension::D2),
            mip_level_count: Some(mip_levels),
            array_layer_count: Some(1),
            ..Default::default()
        });

        let gpu_tex = Self {
            id: NEXT_TEXTURE_ID.fetch_add(1, Ordering::Relaxed),
            texture,
            view,
            width_px,
            height_px,
            mip_levels,
            color_space,
        };
        gpu_tex.upload_mip_chain(&device.queue, pixels);
        gpu_tex
    }

    pub fn update_rgba8(&self, device: &Device, pixels: &[u8]) {
        assert!(pixels.len() >= (self.width_px as usize) * (self.height_px as usize) * 4);
        self.upload_mip_chain(&device.queue, pixels);
    }

    pub fn create_solid_rgba8(
        device: &Device,
        rgba: [u8; 4],
        color_space: TextureColorSpace,
    ) -> Self {
        Self::upload_rgba8(device, 1, 1, &rgba, color_space, false)
    }

    pub fn load_from_source(
        device: &Device,
        source: &TextureSource,
        generate_mips: bool,
    ) -> Result<Self, ImageError> {
        match &source.data {
            TextureData::Rgba8 {
                width_px,
                height_px,
                pixels,
            } => Ok(Self::upload_rgba8(
                device,
                *width_px,
                *height_px,
                pixels,
                source.color_space,
                generate_mips,
            )),
            TextureData::EncodedBytes(bytes) => {
                let img = image::decode_memory(bytes, 0)?;
                Ok(Self::upload_rgba8(
                    device,
                    img.width,
                    img.height,
                    &img.pixels,
                    source.color_space,
                    generate_mips,
                ))
            }
            TextureData::FilePath(raw_path) => {
                let normalized = raw_path.replace('\\', "/");
                let img = match image::decode_file(&normalized, 0) {
                    Ok(img) => img,
                    Err(err) => {
                        if let Some(ci_path) = resolve_case_insensitive_path(Path::new(&normalized))
                        {
                            image::decode_file(&ci_path, 0)?
                        } else {
                            return Err(err);
                        }
                    }
                };
                Ok(Self::upload_rgba8(
                    device,
                    img.width,
                    img.height,
                    &img.pixels,
                    source.color_space,
                    generate_mips,
                ))
            }
        }
    }

    fn upload_mip_chain(&self, queue: &wgpu::Queue, base_pixels: &[u8]) {
        let base_size = (self.width_px as usize) * (self.height_px as usize) * 4;
        write_mip_level(
            queue,
            &self.texture,
            0,
            self.width_px,
            self.height_px,
            &base_pixels[..base_size],
        );

        if self.mip_levels <= 1 {
            return;
        }

        let mut cur_w = self.width_px;
        let mut cur_h = self.height_px;
        let mut cur_buf: Vec<u8> = base_pixels[..base_size].to_vec();

        for level in 1..self.mip_levels {
            let next_w = (cur_w >> 1).max(1);
            let next_h = (cur_h >> 1).max(1);
            let mut next_buf = vec![0u8; (next_w as usize) * (next_h as usize) * 4];
            downsample_2x(
                &cur_buf,
                cur_w,
                cur_h,
                &mut next_buf,
                next_w,
                next_h,
                self.color_space,
            );
            write_mip_level(queue, &self.texture, level, next_w, next_h, &next_buf);
            cur_buf = next_buf;
            cur_w = next_w;
            cur_h = next_h;
        }
    }
}

fn write_mip_level(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    mip_level: u32,
    width_px: u32,
    height_px: u32,
    pixels: &[u8],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width_px * 4),
            rows_per_image: Some(height_px),
        },
        wgpu::Extent3d {
            width: width_px,
            height: height_px,
            depth_or_array_layers: 1,
        },
    );
}

pub fn downsample_2x(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    color_space: TextureColorSpace,
) {
    let sw = src_w as usize;
    let dw = dst_w as usize;
    for y in 0..(dst_h as usize) {
        let sy0 = y * 2;
        let sy1 = (sy0 + 1).min((src_h - 1) as usize);
        for x in 0..dw {
            let sx0 = x * 2;
            let sx1 = (sx0 + 1).min((src_w - 1) as usize);

            let p00 = (sy0 * sw + sx0) * 4;
            let p10 = (sy0 * sw + sx1) * 4;
            let p01 = (sy1 * sw + sx0) * 4;
            let p11 = (sy1 * sw + sx1) * 4;
            let dst_off = (y * dw + x) * 4;

            match color_space {
                TextureColorSpace::Srgb => {
                    for c in 0..3 {
                        let avg = 0.25
                            * (color::srgb8_to_linear(src[p00 + c])
                                + color::srgb8_to_linear(src[p10 + c])
                                + color::srgb8_to_linear(src[p01 + c])
                                + color::srgb8_to_linear(src[p11 + c]));
                        dst[dst_off + c] = color::linear_to_srgb8(avg);
                    }
                    let a_sum = u32::from(src[p00 + 3])
                        + u32::from(src[p10 + 3])
                        + u32::from(src[p01 + 3])
                        + u32::from(src[p11 + 3]);
                    dst[dst_off + 3] = ((a_sum + 2) >> 2) as u8;
                }
                TextureColorSpace::Linear => {
                    for c in 0..4 {
                        let sum = u32::from(src[p00 + c])
                            + u32::from(src[p10 + c])
                            + u32::from(src[p01 + c])
                            + u32::from(src[p11 + c]);
                        dst[dst_off + c] = ((sum + 2) >> 2) as u8;
                    }
                }
            }
        }
    }
}

fn resolve_case_insensitive_path(path: &Path) -> Option<PathBuf> {
    if cfg!(windows) {
        return None;
    }
    let s = path.to_str()?;
    if s.is_empty() {
        return None;
    }

    let mut current = PathBuf::new();
    let mut parts = s.split('/');
    if s.starts_with('/') {
        current.push("/");
        let _ = parts.next();
    }

    for seg in parts {
        if seg.is_empty() || seg == "." {
            continue;
        }
        let dir = if current.as_os_str().is_empty() {
            Path::new(".")
        } else {
            current.as_path()
        };
        let mut matched = None;
        for entry in fs::read_dir(dir).ok()? {
            let entry = entry.ok()?;
            let name = entry.file_name();
            if let Some(name_str) = name.to_str()
                && name_str.eq_ignore_ascii_case(seg)
            {
                matched = Some(name);
                break;
            }
        }
        current.push(matched?);
    }

    Some(current)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_downsample_preserves_linear_light_average() {
        let src = [
            0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255,
        ];
        let mut dst_srgb = [0u8; 4];
        downsample_2x(&src, 2, 2, &mut dst_srgb, 1, 1, TextureColorSpace::Srgb);
        assert!((186..=190).contains(&dst_srgb[0]));
        assert_eq!(dst_srgb[3], 255);

        let mut dst_lin = [0u8; 4];
        downsample_2x(&src, 2, 2, &mut dst_lin, 1, 1, TextureColorSpace::Linear);
        assert_eq!(dst_lin[0], 128);
    }
}
