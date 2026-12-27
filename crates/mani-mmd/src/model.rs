use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use mmd_anim_format::pmx::PmxParsedMaterial;
use mmd_anim_format::{
    PmxParsedModel, VmdClipBuildOptions, build_mmd_registered_pair_clip_with_options,
    import_pmx_runtime, import_vmd_motion, parse_pmx_model,
};
use mmd_anim_runtime::{BoneIndex, ModelArena, MorphIndex};

use crate::error::MmdError;
use crate::player::{MmdClip, MmdPlayer};

/// Scale factor converting MMD model units to meters (1 MMD unit = 8 cm).
pub const MMD_TO_METERS: f32 = 0.08;

/// Sphere environment map blend mode from a PMX material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MmdSphereMode {
    #[default]
    None,
    Multiply,
    Add,
    SubTexture,
}

/// Toon material metadata extracted from a PMX material for shader setup.
#[derive(Debug, Clone, PartialEq)]
pub struct MmdMaterial {
    pub name: String,
    pub diffuse: [f32; 4],
    pub specular: [f32; 3],
    pub specular_power: f32,
    pub ambient: [f32; 3],
    pub double_sided: bool,
    pub cast_shadow: bool,
    pub receive_shadow: bool,
    pub draw_edge: bool,
    pub edge_color: [f32; 4],
    pub edge_size_meters: f32,
    pub albedo_texture: Option<String>,
    pub sphere_texture: Option<String>,
    pub sphere_mode: MmdSphereMode,
    pub toon_texture: Option<String>,
    pub shared_toon_index: Option<u8>,
}

impl MmdMaterial {
    /// Converts a parsed PMX material into shader-facing material metadata.
    #[must_use]
    pub fn from_parsed(mat: &PmxParsedMaterial) -> Self {
        let sphere_mode = match mat.sphere_mode.as_str() {
            "multiply" => MmdSphereMode::Multiply,
            "add" => MmdSphereMode::Add,
            "subTexture" => MmdSphereMode::SubTexture,
            _ => MmdSphereMode::None,
        };
        let edge_size_meters = if mat.edge_size.is_finite() && mat.edge_size > 0.0 {
            mat.edge_size * MMD_TO_METERS * 0.02
        } else {
            0.0
        };

        Self {
            name: mat.name.clone(),
            diffuse: mat.diffuse,
            specular: mat.specular,
            specular_power: mat.specular_power,
            ambient: mat.ambient,
            double_sided: mat.flags.double_sided,
            cast_shadow: mat.flags.self_shadow_map,
            receive_shadow: mat.flags.self_shadow,
            draw_edge: mat.flags.edge,
            edge_color: mat.edge_color,
            edge_size_meters,
            albedo_texture: non_empty_string(&mat.texture_path),
            sphere_texture: non_empty_string(&mat.sphere_texture_path),
            sphere_mode,
            toon_texture: non_empty_string(&mat.toon_texture_path),
            shared_toon_index: mat.shared_toon_index,
        }
    }
}

/// Evaluated per-frame material override applied to [`crate::MmdToonMaterial`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MmdMaterialOverride {
    pub diffuse: [f32; 4],
    pub specular: [f32; 3],
    pub specular_power: f32,
    pub ambient: [f32; 3],
    pub edge_color: [f32; 4],
    pub edge_size_meters: f32,
    pub tex_tint: [f32; 4],
    pub tex_add_tint: [f32; 4],
    pub sphere_tint: [f32; 4],
    pub sphere_add_tint: [f32; 4],
    pub toon_tint: [f32; 4],
    pub toon_add_tint: [f32; 4],
}

impl MmdMaterialOverride {
    /// Initializes an unmorphed override from a base PMX material.
    #[must_use]
    pub fn from_material(base: &MmdMaterial) -> Self {
        Self {
            diffuse: base.diffuse,
            specular: base.specular,
            specular_power: base.specular_power,
            ambient: base.ambient,
            edge_color: base.edge_color,
            edge_size_meters: base.edge_size_meters,
            tex_tint: [1.0, 1.0, 1.0, 1.0],
            tex_add_tint: [0.0, 0.0, 0.0, 0.0],
            sphere_tint: [1.0, 1.0, 1.0, 1.0],
            sphere_add_tint: [0.0, 0.0, 0.0, 0.0],
            toon_tint: [1.0, 1.0, 1.0, 1.0],
            toon_add_tint: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Immutable shared PMX model combining parsed geometry/materials with a compiled runtime arena.
#[derive(Debug)]
pub struct MmdModel {
    parsed: PmxParsedModel,
    runtime: Arc<ModelArena>,
    bone_names: Vec<String>,
    bone_name_to_index: HashMap<Vec<u8>, BoneIndex>,
    morph_name_to_index: HashMap<Vec<u8>, MorphIndex>,
    ik_solver_bone_name_to_index: HashMap<Vec<u8>, usize>,
    materials: Vec<MmdMaterial>,
}

impl MmdModel {
    /// Parses a PMX binary buffer into both its full model representation and runtime arena.
    ///
    /// # Errors
    /// Returns [`MmdError::Import`] if the PMX header, sections, or skeleton are malformed.
    pub fn from_pmx_bytes(bytes: &[u8]) -> Result<Self, MmdError> {
        let parsed = parse_pmx_model(bytes)?;
        let imported = import_pmx_runtime(bytes)?;
        let materials = parsed
            .materials
            .iter()
            .map(MmdMaterial::from_parsed)
            .collect();

        Ok(Self {
            parsed,
            runtime: Arc::new(imported.model),
            bone_names: imported.bone_names,
            bone_name_to_index: imported.bone_name_to_index,
            morph_name_to_index: imported.morph_name_to_index,
            ik_solver_bone_name_to_index: imported.ik_solver_bone_name_to_index,
            materials,
        })
    }

    /// Reads and parses a `.pmx` file from disk.
    ///
    /// # Errors
    /// Returns [`MmdError::Io`] on read failure or [`MmdError::Import`] on invalid PMX data.
    pub fn from_pmx_file(path: impl AsRef<Path>) -> Result<Self, MmdError> {
        let bytes = std::fs::read(path)?;
        Self::from_pmx_bytes(&bytes)
    }

    #[inline]
    #[must_use]
    pub fn parsed(&self) -> &PmxParsedModel {
        &self.parsed
    }

    #[inline]
    #[must_use]
    pub fn runtime_arena(&self) -> &Arc<ModelArena> {
        &self.runtime
    }

    #[inline]
    #[must_use]
    pub fn bone_names(&self) -> &[String] {
        &self.bone_names
    }

    #[inline]
    #[must_use]
    pub fn bone_count(&self) -> usize {
        self.runtime.bone_count()
    }

    #[inline]
    #[must_use]
    pub fn morph_count(&self) -> usize {
        self.runtime.morph_count() as usize
    }

    #[inline]
    #[must_use]
    pub fn materials(&self) -> &[MmdMaterial] {
        &self.materials
    }

    /// Looks up a bone index by UTF-8 name.
    #[must_use]
    pub fn find_bone(&self, name: &str) -> Option<BoneIndex> {
        self.bone_name_to_index.get(name.as_bytes()).copied()
    }

    /// Looks up a morph index by UTF-8 name.
    #[must_use]
    pub fn find_morph(&self, name: &str) -> Option<MorphIndex> {
        self.morph_name_to_index.get(name.as_bytes()).copied()
    }

    /// Imports a VMD binary buffer and binds its bone, morph, and IK tracks to this model.
    ///
    /// # Errors
    /// Returns [`MmdError::Import`] on invalid VMD data or [`MmdError::VmdClipBuild`] if
    /// binding fails.
    pub fn load_vmd_bytes(&self, bytes: &[u8]) -> Result<MmdClip, MmdError> {
        self.load_vmd_bytes_with_options(bytes, VmdClipBuildOptions::default())
    }

    /// Imports a VMD binary buffer with explicit clip construction options.
    ///
    /// # Errors
    /// Returns [`MmdError::Import`] on invalid VMD data or [`MmdError::VmdClipBuild`] if
    /// binding fails.
    pub fn load_vmd_bytes_with_options(
        &self,
        bytes: &[u8],
        options: VmdClipBuildOptions,
    ) -> Result<MmdClip, MmdError> {
        let imported = import_vmd_motion(bytes)?;
        let visibility_keys: Vec<(f32, bool)> = imported
            .property_ik_frames
            .iter()
            .map(|entry| (entry.frame as f32, entry.show != 0))
            .collect();
        let clip = build_mmd_registered_pair_clip_with_options(
            &self.runtime,
            &imported,
            &self.bone_name_to_index,
            &self.morph_name_to_index,
            &self.ik_solver_bone_name_to_index,
            self.runtime.ik_count(),
            options,
        )?;
        Ok(MmdClip::from_runtime_clip(clip, visibility_keys))
    }

    /// Reads a `.vmd` file from disk and binds it to this model.
    ///
    /// # Errors
    /// Returns [`MmdError::Io`] on read failure or [`MmdError::Import`] on invalid VMD data.
    pub fn load_vmd_file(&self, path: impl AsRef<Path>) -> Result<MmdClip, MmdError> {
        let bytes = std::fs::read(path)?;
        self.load_vmd_bytes(&bytes)
    }

    /// Creates a new animation player for this model with physics disabled.
    #[must_use]
    pub fn instantiate(&self) -> MmdPlayer {
        MmdPlayer::new(self)
    }

    /// Creates a new animation player with a Bullet physics world built from the PMX rigid bodies
    /// and joints.
    ///
    /// # Errors
    /// Returns [`MmdError::PhysicsBuild`] or [`MmdError::Bullet`] if Bullet world construction
    /// or initial settling fails.
    pub fn instantiate_with_physics(&self) -> Result<MmdPlayer, MmdError> {
        MmdPlayer::with_physics(self)
    }
}

fn non_empty_string(value: &str) -> Option<String> {
    if value.is_empty() {
        None
    } else {
        Some(value.to_owned())
    }
}
