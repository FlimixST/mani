use glam::Vec3;
use mani_core::LinearColor;

const EPSILON_SQ: f32 = 1e-10;

/// Infinite-distance directional light (for example, sun or moon).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectionalLight {
    pub direction: Vec3,
    pub color: LinearColor,
    pub intensity: f32,
    pub shadows_enabled: bool,
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self {
            direction: Vec3::new(-0.4, -1.0, -0.3).normalize(),
            color: LinearColor::WHITE,
            intensity: 1.0,
            shadows_enabled: false,
        }
    }
}

impl DirectionalLight {
    #[inline]
    pub fn normalized_direction(&self) -> Vec3 {
        if self.direction.length_squared() > EPSILON_SQ {
            self.direction.normalize()
        } else {
            Vec3::NEG_Y
        }
    }
}

/// Omnidirectional point light with finite attenuation range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointLight {
    pub position: Vec3,
    pub color: LinearColor,
    pub intensity: f32,
    pub range: f32,
}

impl Default for PointLight {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            color: LinearColor::WHITE,
            intensity: 1.0,
            range: 10.0,
        }
    }
}

/// Cone-shaped spotlight with inner and outer falloff angles in radians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotLight {
    pub position: Vec3,
    pub direction: Vec3,
    pub color: LinearColor,
    pub intensity: f32,
    pub range: f32,
    pub inner_cone_radians: f32,
    pub outer_cone_radians: f32,
}

impl Default for SpotLight {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            direction: Vec3::NEG_Y,
            color: LinearColor::WHITE,
            intensity: 1.0,
            range: 15.0,
            inner_cone_radians: 20.0_f32.to_radians(),
            outer_cone_radians: 35.0_f32.to_radians(),
        }
    }
}

impl SpotLight {
    #[inline]
    pub fn normalized_direction(&self) -> Vec3 {
        if self.direction.length_squared() > EPSILON_SQ {
            self.direction.normalize()
        } else {
            Vec3::NEG_Y
        }
    }
}

/// Unified light component enum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightKind {
    Directional(DirectionalLight),
    Point(PointLight),
    Spot(SpotLight),
}

impl From<DirectionalLight> for LightKind {
    #[inline]
    fn from(light: DirectionalLight) -> Self {
        Self::Directional(light)
    }
}

impl From<PointLight> for LightKind {
    #[inline]
    fn from(light: PointLight) -> Self {
        Self::Point(light)
    }
}

impl From<SpotLight> for LightKind {
    #[inline]
    fn from(light: SpotLight) -> Self {
        Self::Spot(light)
    }
}
