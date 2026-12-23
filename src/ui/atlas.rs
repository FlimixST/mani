#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct AtlasRegion {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub uv: [f32; 4],
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DirtyBand {
    pub y_min: u32,
    pub y_max: u32,
}

const HISTORY_CAPACITY: usize = 32;

#[derive(Copy, Clone, Default)]
struct DirtySpan {
    version: u64,
    y_min: u32,
    y_max: u32,
}

/// Fixed-size CPU texture atlas with shelf packing and versioned dirty-band tracking.
pub struct Atlas {
    pub width: u32,
    pub height: u32,
    pub bytes_per_pixel: u32,
    pub pixels: Vec<u8>,
    cursor_x: u32,
    cursor_y: u32,
    shelf_h: u32,
    pub version: u64,
    pub generation: u64,
    history: [DirtySpan; HISTORY_CAPACITY],
    history_head: usize,
}

impl Atlas {
    pub fn new(width: u32, height: u32, bytes_per_pixel: u32) -> Self {
        assert!(width > 0 && height > 0);
        assert!(bytes_per_pixel == 1 || bytes_per_pixel == 4);
        let total = (width as usize) * (height as usize) * (bytes_per_pixel as usize);
        let mut atlas = Self {
            width,
            height,
            bytes_per_pixel,
            pixels: vec![0u8; total],
            cursor_x: 1,
            cursor_y: 1,
            shelf_h: 0,
            version: 1,
            generation: 1,
            history: [DirtySpan::default(); HISTORY_CAPACITY],
            history_head: 0,
        };
        atlas.record_dirty_span(0, height);
        atlas
    }

    pub fn reset(&mut self) {
        self.pixels.fill(0);
        self.cursor_x = 1;
        self.cursor_y = 1;
        self.shelf_h = 0;
        self.generation += 1;
        self.version += 1;
        self.record_dirty_span(0, self.height);
    }

    pub fn allocate(&mut self, w: u32, h: u32) -> Option<AtlasRegion> {
        if w == 0 || h == 0 {
            return None;
        }
        let pad = 1u32;
        if w + pad * 2 > self.width || h + pad * 2 > self.height {
            return None;
        }

        if self.cursor_x + w + pad > self.width {
            self.cursor_x = pad;
            self.cursor_y += self.shelf_h + pad;
            self.shelf_h = 0;
        }
        if self.cursor_y + h + pad > self.height {
            return None;
        }

        let rx = self.cursor_x;
        let ry = self.cursor_y;
        self.cursor_x += w + pad;
        if h > self.shelf_h {
            self.shelf_h = h;
        }

        let inv_w = 1.0 / (self.width as f32);
        let inv_h = 1.0 / (self.height as f32);
        Some(AtlasRegion {
            x: rx,
            y: ry,
            w,
            h,
            uv: [
                (rx as f32) * inv_w,
                (ry as f32) * inv_h,
                ((rx + w) as f32) * inv_w,
                ((ry + h) as f32) * inv_h,
            ],
        })
    }

    pub fn blit(&mut self, region: AtlasRegion, src: &[u8], src_stride_bytes: usize) {
        if region.w == 0 || region.h == 0 {
            return;
        }
        let bpp = self.bytes_per_pixel as usize;
        let row_bytes = (region.w as usize) * bpp;
        let dst_stride = (self.width as usize) * bpp;
        for row in 0..(region.h as usize) {
            let dst_off = ((region.y as usize) + row) * dst_stride + (region.x as usize) * bpp;
            let src_off = row * src_stride_bytes;
            if src_off + row_bytes <= src.len() && dst_off + row_bytes <= self.pixels.len() {
                self.pixels[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&src[src_off..src_off + row_bytes]);
            }
        }
        let y0 = region.y.min(self.height);
        let y1 = (region.y + region.h).min(self.height);
        self.version += 1;
        self.record_dirty_span(y0, y1);
    }

    /// Returns the union of dirty rows modified after `uploaded_version`, or None if up to date.
    pub fn dirty_band_since(&self, uploaded_version: u64) -> Option<DirtyBand> {
        if uploaded_version >= self.version {
            return None;
        }
        if uploaded_version == 0 || self.version - uploaded_version > HISTORY_CAPACITY as u64 {
            return Some(DirtyBand {
                y_min: 0,
                y_max: self.height,
            });
        }

        let mut y_min = self.height;
        let mut y_max = 0u32;
        let mut found = false;
        for span in &self.history {
            if span.version > uploaded_version && span.version <= self.version {
                y_min = y_min.min(span.y_min);
                y_max = y_max.max(span.y_max);
                found = true;
            }
        }
        if !found || y_max <= y_min {
            return Some(DirtyBand {
                y_min: 0,
                y_max: self.height,
            });
        }
        Some(DirtyBand { y_min, y_max })
    }

    fn record_dirty_span(&mut self, y_min: u32, y_max: u32) {
        self.history[self.history_head] = DirtySpan {
            version: self.version,
            y_min,
            y_max,
        };
        self.history_head = (self.history_head + 1) % HISTORY_CAPACITY;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_shelf_packer_allocates_non_overlapping_regions() {
        let mut atlas = Atlas::new(64, 64, 1);
        let a = atlas.allocate(20, 16).unwrap();
        let b = atlas.allocate(20, 16).unwrap();
        let c = atlas.allocate(30, 16).unwrap();

        assert_eq!(a.y, b.y);
        assert!(b.x >= a.x + a.w);
        assert!(c.y >= a.y + a.h);
    }

    #[test]
    fn atlas_versioned_dirty_bands_serve_multiple_renderers() {
        let mut atlas = Atlas::new(64, 64, 4);
        let mut ver_a = 0u64;

        let init_band = atlas.dirty_band_since(ver_a).unwrap();
        assert_eq!(init_band, DirtyBand { y_min: 0, y_max: 64 });
        ver_a = atlas.version;
        let ver_b = atlas.version;
        assert!(atlas.dirty_band_since(ver_a).is_none());

        let r1 = atlas.allocate(40, 10).unwrap();
        atlas.blit(r1, &vec![255u8; 40 * 10 * 4], 40 * 4);

        let band_a1 = atlas.dirty_band_since(ver_a).unwrap();
        assert_eq!(band_a1, DirtyBand { y_min: r1.y, y_max: r1.y + r1.h });
        ver_a = atlas.version;

        let r2 = atlas.allocate(40, 12).unwrap();
        atlas.blit(r2, &vec![128u8; 40 * 12 * 4], 40 * 4);

        let band_a2 = atlas.dirty_band_since(ver_a).unwrap();
        assert_eq!(band_a2, DirtyBand { y_min: r2.y, y_max: r2.y + r2.h });

        let band_b = atlas.dirty_band_since(ver_b).unwrap();
        assert_eq!(band_b, DirtyBand { y_min: r1.y, y_max: r2.y + r2.h });

        let prev_gen = atlas.generation;
        atlas.reset();
        assert_eq!(atlas.generation, prev_gen + 1);
        assert_eq!(
            atlas.dirty_band_since(ver_a).unwrap(),
            DirtyBand { y_min: 0, y_max: 64 }
        );
    }
}
