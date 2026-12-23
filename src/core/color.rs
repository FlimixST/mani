use bytemuck::{Pod, Zeroable};

/// Linear-space RGBA color.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct LinearColor {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Default for LinearColor {
    fn default() -> Self {
        Self::WHITE
    }
}

impl LinearColor {
    pub const WHITE: Self = Self {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };
    pub const BLACK: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };
    pub const TRANSPARENT: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };

    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    pub const fn to_array(self) -> [f32; 4] {
        [self.r, self.g, self.b, self.a]
    }

    pub fn from_srgb(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self {
            r: srgb_channel_to_linear(r),
            g: srgb_channel_to_linear(g),
            b: srgb_channel_to_linear(b),
            a,
        }
    }

    pub fn from_srgb8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: srgb8_to_linear(r),
            g: srgb8_to_linear(g),
            b: srgb8_to_linear(b),
            a: f32::from(a) / 255.0,
        }
    }

    pub fn premultiplied(self) -> Self {
        Self {
            r: self.r * self.a,
            g: self.g * self.a,
            b: self.b * self.a,
            a: self.a,
        }
    }
}

/// IEC 61966-2-1 sRGB to linear transfer function.
pub fn srgb_channel_to_linear(c: f32) -> f32 {
    let clamped = c.clamp(0.0, 1.0);
    if clamped <= 0.04045 {
        clamped / 12.92
    } else {
        ((clamped + 0.055) / 1.055).powf(2.4)
    }
}

/// IEC 61966-2-1 linear to sRGB transfer function.
pub fn linear_channel_to_srgb(c: f32) -> f32 {
    let clamped = c.clamp(0.0, 1.0);
    if clamped <= 0.0031308 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    }
}

pub fn srgb8_to_linear(v: u8) -> f32 {
    srgb_channel_to_linear(f32::from(v) / 255.0)
}

pub fn linear_to_srgb8(v: f32) -> u8 {
    (linear_channel_to_srgb(v) * 255.0).round() as u8
}

const _: () = assert!(std::mem::size_of::<LinearColor>() == 16);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_linear_round_trip_preserves_endpoints_and_midtone() {
        assert_eq!(linear_to_srgb8(srgb8_to_linear(0)), 0);
        assert_eq!(linear_to_srgb8(srgb8_to_linear(255)), 255);
        assert_eq!(linear_to_srgb8(srgb8_to_linear(128)), 128);
        assert!((srgb8_to_linear(128) - 0.21586).abs() < 1e-3);
    }
}
