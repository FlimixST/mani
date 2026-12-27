use std::collections::HashMap;
use std::path::Path;

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use mani_core::{
    ColorSpace, ImageData, LinearColor, MeshData, SkinWeights, StaticVertex, SubMesh, Transform,
};

use crate::clip::{AnimationClip, BoneTrack, Interpolation, KeyframeTrack, MorphTrack};
use crate::error::AnimError;
use crate::morph::{MorphTargetDef, MorphTargetDelta, MorphTargetSet};
use crate::skeleton::{Bone, Skeleton, safe_normalize_quat};

/// Alpha blending mode for a loaded PBR material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AlphaMode {
    Opaque,
    Mask { cutoff: f32 },
    Blend,
}

/// Reference to a shared texture image with the color space expected by the material slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureRef {
    pub image_index: usize,
    pub color_space: ColorSpace,
    pub tex_coord: u32,
}

/// Format-agnostic PBR metallic-roughness material descriptor.
#[derive(Debug, Clone, PartialEq)]
pub struct PbrMaterial {
    pub name: String,
    pub base_color_factor: LinearColor,
    pub base_color_texture: Option<TextureRef>,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub metallic_roughness_texture: Option<TextureRef>,
    pub normal_texture: Option<TextureRef>,
    pub normal_scale: f32,
    pub occlusion_texture: Option<TextureRef>,
    pub occlusion_strength: f32,
    pub emissive_factor: Vec3,
    pub emissive_texture: Option<TextureRef>,
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
    pub unlit: bool,
}

/// Decoded RGBA8 image stored immutably so materials can share it across color spaces.
#[derive(Debug, Clone)]
pub struct LoadedTexture {
    pub name: Option<String>,
    pub image: ImageData,
}

/// Loaded mesh with optional packed morph targets.
#[derive(Debug, Clone)]
pub struct LoadedMesh {
    pub name: String,
    pub mesh: MeshData,
    pub morph_targets: Option<MorphTargetSet>,
    pub default_morph_weights: Vec<f32>,
}

/// Scene node loaded from a glTF asset.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedNode {
    pub name: String,
    pub parent: Option<u32>,
    pub local_transform: Transform,
    pub mesh: Option<usize>,
    pub skin: Option<usize>,
}

/// Complete asset bundle returned by [`load_gltf_file`] and [`load_gltf_bytes`].
#[derive(Debug, Clone)]
pub struct LoadedGltf {
    pub meshes: Vec<LoadedMesh>,
    pub materials: Vec<PbrMaterial>,
    pub textures: Vec<LoadedTexture>,
    pub skeletons: Vec<Skeleton>,
    pub clips: Vec<AnimationClip>,
    pub nodes: Vec<LoadedNode>,
}

/// Loads a `.gltf` or `.glb` file from disk.
///
/// # Errors
/// Returns [`AnimError`] on I/O failure, malformed glTF data, or out-of-range indices.
pub fn load_gltf_file(path: impl AsRef<Path>) -> Result<LoadedGltf, AnimError> {
    let path_ref = path.as_ref();
    let bytes = std::fs::read(path_ref)?;
    load_gltf_bytes(&bytes, path_ref.parent())
}

/// Loads a `.gltf` or `.glb` payload from memory.
///
/// `base_dir` is used to resolve external buffer and image URIs when present.
///
/// # Errors
/// Returns [`AnimError`] on malformed glTF data, unsupported image formats, or invalid indices.
pub fn load_gltf_bytes(bytes: &[u8], base_dir: Option<&Path>) -> Result<LoadedGltf, AnimError> {
    let gltf = gltf::Gltf::from_slice(bytes)?;
    let buffers = gltf::import_buffers(&gltf.document, base_dir, gltf.blob)?;
    validate_buffer_views(&gltf.document, &buffers)?;
    let raw_images = gltf::import_images(&gltf.document, base_dir, &buffers)?;

    let textures = load_textures(&gltf.document, &raw_images)?;
    let materials = load_materials(&gltf.document, textures.len())?;
    let (nodes, node_parents) = load_nodes(&gltf.document)?;
    let (skeletons, node_to_bone) = load_skeletons(&gltf.document, &buffers, &node_parents)?;
    let meshes = load_meshes(&gltf.document, &buffers, materials.len())?;
    let clips = load_animations(&gltf.document, &buffers, &node_to_bone)?;

    Ok(LoadedGltf {
        meshes,
        materials,
        textures,
        skeletons,
        clips,
        nodes,
    })
}

/// Validates all buffer view slices before `gltf::import_images` or accessor readers index them.
fn validate_buffer_views(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
) -> Result<(), AnimError> {
    for view in document.views() {
        let buf_idx = view.buffer().index();
        let Some(buf) = buffers.get(buf_idx) else {
            return Err(AnimError::InvalidBufferIndex {
                index: buf_idx,
                count: buffers.len(),
            });
        };
        let end = view
            .offset()
            .checked_add(view.length())
            .ok_or(AnimError::IndexOverflow {
                context: "buffer view range",
            })?;
        if end > buf.0.len() {
            return Err(AnimError::InvalidGltf {
                detail: format!(
                    "buffer view {} range {}..{end} exceeds buffer {buf_idx} length {}",
                    view.index(),
                    view.offset(),
                    buf.0.len()
                ),
            });
        }
    }
    Ok(())
}

fn load_textures(
    document: &gltf::Document,
    raw_images: &[gltf::image::Data],
) -> Result<Vec<LoadedTexture>, AnimError> {
    let mut textures = Vec::with_capacity(raw_images.len());
    for (index, raw) in raw_images.iter().enumerate() {
        let name = document
            .images()
            .nth(index)
            .and_then(|img| img.name().map(str::to_owned));
        let image = convert_gltf_image(raw)?;
        textures.push(LoadedTexture { name, image });
    }
    Ok(textures)
}

fn convert_gltf_image(raw: &gltf::image::Data) -> Result<ImageData, AnimError> {
    let pixel_count = (raw.width as usize)
        .checked_mul(raw.height as usize)
        .ok_or(AnimError::IndexOverflow {
            context: "image pixel count",
        })?;
    let rgba_len = pixel_count.checked_mul(4).ok_or(AnimError::IndexOverflow {
        context: "image rgba byte count",
    })?;

    let mut rgba = Vec::with_capacity(rgba_len);
    match raw.format {
        gltf::image::Format::R8 => {
            check_pixel_bytes(&raw.pixels, pixel_count, 1)?;
            for &r in &raw.pixels[..pixel_count] {
                rgba.extend_from_slice(&[r, r, r, 255]);
            }
        }
        gltf::image::Format::R8G8 => {
            check_pixel_bytes(&raw.pixels, pixel_count, 2)?;
            for px in raw.pixels[..pixel_count * 2].chunks_exact(2) {
                rgba.extend_from_slice(&[px[0], px[1], 0, 255]);
            }
        }
        gltf::image::Format::R8G8B8 => {
            check_pixel_bytes(&raw.pixels, pixel_count, 3)?;
            for px in raw.pixels[..pixel_count * 3].chunks_exact(3) {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        gltf::image::Format::R8G8B8A8 => {
            check_pixel_bytes(&raw.pixels, pixel_count, 4)?;
            rgba.extend_from_slice(&raw.pixels[..rgba_len]);
        }
        gltf::image::Format::R16 => {
            check_pixel_bytes(&raw.pixels, pixel_count, 2)?;
            for px in raw.pixels[..pixel_count * 2].chunks_exact(2) {
                let r = u16_le_to_u8(px[0], px[1]);
                rgba.extend_from_slice(&[r, r, r, 255]);
            }
        }
        gltf::image::Format::R16G16 => {
            check_pixel_bytes(&raw.pixels, pixel_count, 4)?;
            for px in raw.pixels[..pixel_count * 4].chunks_exact(4) {
                let r = u16_le_to_u8(px[0], px[1]);
                let g = u16_le_to_u8(px[2], px[3]);
                rgba.extend_from_slice(&[r, g, 0, 255]);
            }
        }
        gltf::image::Format::R16G16B16 => {
            check_pixel_bytes(&raw.pixels, pixel_count, 6)?;
            for px in raw.pixels[..pixel_count * 6].chunks_exact(6) {
                let r = u16_le_to_u8(px[0], px[1]);
                let g = u16_le_to_u8(px[2], px[3]);
                let b = u16_le_to_u8(px[4], px[5]);
                rgba.extend_from_slice(&[r, g, b, 255]);
            }
        }
        gltf::image::Format::R16G16B16A16 => {
            check_pixel_bytes(&raw.pixels, pixel_count, 8)?;
            for px in raw.pixels[..pixel_count * 8].chunks_exact(8) {
                let r = u16_le_to_u8(px[0], px[1]);
                let g = u16_le_to_u8(px[2], px[3]);
                let b = u16_le_to_u8(px[4], px[5]);
                let a = u16_le_to_u8(px[6], px[7]);
                rgba.extend_from_slice(&[r, g, b, a]);
            }
        }
        gltf::image::Format::R32G32B32FLOAT => {
            check_pixel_bytes(&raw.pixels, pixel_count, 12)?;
            for px in raw.pixels[..pixel_count * 12].chunks_exact(12) {
                let r = f32_le_to_u8(&px[0..4]);
                let g = f32_le_to_u8(&px[4..8]);
                let b = f32_le_to_u8(&px[8..12]);
                rgba.extend_from_slice(&[r, g, b, 255]);
            }
        }
        gltf::image::Format::R32G32B32A32FLOAT => {
            check_pixel_bytes(&raw.pixels, pixel_count, 16)?;
            for px in raw.pixels[..pixel_count * 16].chunks_exact(16) {
                let r = f32_le_to_u8(&px[0..4]);
                let g = f32_le_to_u8(&px[4..8]);
                let b = f32_le_to_u8(&px[8..12]);
                let a = f32_le_to_u8(&px[12..16]);
                rgba.extend_from_slice(&[r, g, b, a]);
            }
        }
    }

    Ok(ImageData::from_rgba(raw.width, raw.height, rgba)?)
}

fn check_pixel_bytes(pixels: &[u8], pixel_count: usize, bpp: usize) -> Result<(), AnimError> {
    let required = pixel_count
        .checked_mul(bpp)
        .ok_or(AnimError::IndexOverflow {
            context: "image byte size",
        })?;
    if pixels.len() < required {
        return Err(AnimError::InvalidGltf {
            detail: format!(
                "image buffer too small: expected at least {required} bytes, got {}",
                pixels.len()
            ),
        });
    }
    Ok(())
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "u16 scaled to [0, 255] fits in u8"
)]
fn u16_le_to_u8(lo: u8, hi: u8) -> u8 {
    let v = u16::from_le_bytes([lo, hi]);
    ((u32::from(v) * 255 + 32_768) / 65_535) as u8
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped finite f32 in [0.0, 255.0] fits in u8"
)]
fn f32_le_to_u8(bytes: &[u8]) -> u8 {
    let v = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let clamped = if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (clamped * 255.0).round() as u8
}

fn load_materials(
    document: &gltf::Document,
    image_count: usize,
) -> Result<Vec<PbrMaterial>, AnimError> {
    let mut materials = Vec::with_capacity(document.materials().len());
    for (idx, mat) in document.materials().enumerate() {
        let pbr = mat.pbr_metallic_roughness();
        let base_color_texture = pbr
            .base_color_texture()
            .map(|info| {
                resolve_texture_ref(
                    info.texture().source().index(),
                    info.tex_coord(),
                    ColorSpace::Srgb,
                    image_count,
                )
            })
            .transpose()?;
        let metallic_roughness_texture = pbr
            .metallic_roughness_texture()
            .map(|info| {
                resolve_texture_ref(
                    info.texture().source().index(),
                    info.tex_coord(),
                    ColorSpace::Linear,
                    image_count,
                )
            })
            .transpose()?;
        let (normal_texture, normal_scale) = match mat.normal_texture() {
            Some(info) => (
                Some(resolve_texture_ref(
                    info.texture().source().index(),
                    info.tex_coord(),
                    ColorSpace::Linear,
                    image_count,
                )?),
                info.scale(),
            ),
            None => (None, 1.0),
        };
        let (occlusion_texture, occlusion_strength) = match mat.occlusion_texture() {
            Some(info) => (
                Some(resolve_texture_ref(
                    info.texture().source().index(),
                    info.tex_coord(),
                    ColorSpace::Linear,
                    image_count,
                )?),
                info.strength(),
            ),
            None => (None, 1.0),
        };
        let emissive_texture = mat
            .emissive_texture()
            .map(|info| {
                resolve_texture_ref(
                    info.texture().source().index(),
                    info.tex_coord(),
                    ColorSpace::Srgb,
                    image_count,
                )
            })
            .transpose()?;

        let alpha_mode = match mat.alpha_mode() {
            gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
            gltf::material::AlphaMode::Mask => AlphaMode::Mask {
                cutoff: mat.alpha_cutoff().unwrap_or(0.5),
            },
            gltf::material::AlphaMode::Blend => AlphaMode::Blend,
        };

        materials.push(PbrMaterial {
            name: mat
                .name()
                .map_or_else(|| format!("material_{idx}"), str::to_owned),
            base_color_factor: LinearColor::from(pbr.base_color_factor()),
            base_color_texture,
            metallic_factor: pbr.metallic_factor(),
            roughness_factor: pbr.roughness_factor(),
            metallic_roughness_texture,
            normal_texture,
            normal_scale,
            occlusion_texture,
            occlusion_strength,
            emissive_factor: Vec3::from_array(mat.emissive_factor()),
            emissive_texture,
            alpha_mode,
            double_sided: mat.double_sided(),
            unlit: mat.unlit(),
        });
    }
    Ok(materials)
}

fn resolve_texture_ref(
    image_index: usize,
    tex_coord: u32,
    color_space: ColorSpace,
    image_count: usize,
) -> Result<TextureRef, AnimError> {
    if image_index >= image_count {
        return Err(AnimError::InvalidImageIndex {
            index: image_index,
            count: image_count,
        });
    }
    Ok(TextureRef {
        image_index,
        color_space,
        tex_coord,
    })
}

fn load_nodes(
    document: &gltf::Document,
) -> Result<(Vec<LoadedNode>, Vec<Option<usize>>), AnimError> {
    let node_count = document.nodes().len();
    let mut parents = vec![None; node_count];
    for node in document.nodes() {
        let parent_idx = node.index();
        for child in node.children() {
            if let Some(slot) = parents.get_mut(child.index()) {
                *slot = Some(parent_idx);
            }
        }
    }

    let mut nodes = Vec::with_capacity(node_count);
    for node in document.nodes() {
        let idx = node.index();
        let parent = match parents.get(idx).copied().flatten() {
            Some(p) => Some(u32::try_from(p).map_err(|_| AnimError::IndexOverflow {
                context: "node parent index",
            })?),
            None => None,
        };
        let (t, r, s) = node.transform().decomposed();
        let local_transform = Transform {
            position: Vec3::from_array(t),
            rotation: safe_normalize_quat(Quat::from_array(r)),
            scale: Vec3::from_array(s),
        };
        nodes.push(LoadedNode {
            name: node
                .name()
                .map_or_else(|| format!("node_{idx}"), str::to_owned),
            parent,
            local_transform,
            mesh: node.mesh().map(|m| m.index()),
            skin: node.skin().map(|s| s.index()),
        });
    }

    Ok((nodes, parents))
}

fn load_skeletons(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    node_parents: &[Option<usize>],
) -> Result<(Vec<Skeleton>, HashMap<usize, u32>), AnimError> {
    let mut skeletons = Vec::with_capacity(document.skins().len());
    let mut node_to_bone = HashMap::new();

    for skin in document.skins() {
        let joints: Vec<gltf::Node<'_>> = skin.joints().collect();
        let mut skin_node_map = HashMap::with_capacity(joints.len());
        for (bone_idx, joint) in joints.iter().enumerate() {
            let bone_id = u32::try_from(bone_idx).map_err(|_| AnimError::IndexOverflow {
                context: "skeleton bone index",
            })?;
            skin_node_map.insert(joint.index(), bone_id);
            node_to_bone.entry(joint.index()).or_insert(bone_id);
        }

        let reader = skin.reader(|buffer| buffers.get(buffer.index()).map(|b| b.0.as_slice()));
        let inv_binds: Vec<Mat4> = match reader.read_inverse_bind_matrices() {
            Some(iter) => iter.map(|m| Mat4::from_cols_array_2d(&m)).collect(),
            None => Vec::new(),
        };

        let mut bones = Vec::with_capacity(joints.len());
        for (bone_idx, joint) in joints.iter().enumerate() {
            let parent = node_parents
                .get(joint.index())
                .copied()
                .flatten()
                .and_then(|parent_node| skin_node_map.get(&parent_node).copied());
            let (t, r, s) = joint.transform().decomposed();
            let rest_local = Transform {
                position: Vec3::from_array(t),
                rotation: safe_normalize_quat(Quat::from_array(r)),
                scale: Vec3::from_array(s),
            };
            let inverse_bind = inv_binds.get(bone_idx).copied().unwrap_or(Mat4::IDENTITY);

            bones.push(Bone {
                name: joint
                    .name()
                    .map_or_else(|| format!("bone_{bone_idx}"), str::to_owned),
                parent,
                rest_local,
                inverse_bind,
            });
        }

        skeletons.push(Skeleton::new(bones));
    }

    Ok((skeletons, node_to_bone))
}

fn load_meshes(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    material_count: usize,
) -> Result<Vec<LoadedMesh>, AnimError> {
    let mut loaded_meshes = Vec::with_capacity(document.meshes().len());

    for (mesh_idx, mesh) in document.meshes().enumerate() {
        let mut vertices = Vec::new();
        let mut skin_weights = Vec::new();
        let mut has_skin = false;
        let mut indices = Vec::new();
        let mut submeshes = Vec::new();
        let mut morph_defs: Vec<MorphTargetDef> = Vec::new();

        for primitive in mesh.primitives() {
            let reader =
                primitive.reader(|buffer| buffers.get(buffer.index()).map(|b| b.0.as_slice()));

            let Some(pos_iter) = reader.read_positions() else {
                return Err(AnimError::InvalidGltf {
                    detail: format!("mesh {mesh_idx} primitive is missing POSITION attribute"),
                });
            };
            let positions: Vec<[f32; 3]> = pos_iter.collect();
            let prim_vertex_count = positions.len();
            if prim_vertex_count == 0 {
                continue;
            }

            let base_vertex =
                u32::try_from(vertices.len()).map_err(|_| AnimError::IndexOverflow {
                    context: "mesh vertex count",
                })?;

            let normals: Vec<[f32; 3]> = reader.read_normals().map_or_else(
                || vec![[0.0, 1.0, 0.0]; prim_vertex_count],
                Iterator::collect,
            );
            let uvs: Vec<[f32; 2]> = reader.read_tex_coords(0).map_or_else(
                || vec![[0.0, 0.0]; prim_vertex_count],
                |tc| tc.into_f32().collect(),
            );
            let tangents: Vec<[f32; 4]> = reader.read_tangents().map_or_else(
                || vec![[1.0, 0.0, 0.0, 1.0]; prim_vertex_count],
                Iterator::collect,
            );

            for (i, &pos_raw) in positions.iter().enumerate() {
                let pos = Vec3::from_array(pos_raw);
                let norm = Vec3::from_array(normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]));
                let uv = Vec2::from_array(uvs.get(i).copied().unwrap_or([0.0, 0.0]));
                let tan =
                    Vec4::from_array(tangents.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 1.0]));
                vertices.push(StaticVertex::new(pos, norm, uv, tan));
            }

            let prim_joints: Option<Vec<[u16; 4]>> =
                reader.read_joints(0).map(|j| j.into_u16().collect());
            let prim_weights: Option<Vec<[f32; 4]>> =
                reader.read_weights(0).map(|w| w.into_f32().collect());

            if let (Some(joints), Some(weights)) = (prim_joints, prim_weights) {
                has_skin = true;
                for i in 0..prim_vertex_count {
                    let j = joints.get(i).copied().unwrap_or([0; 4]);
                    let w = normalize_skin_weights(
                        weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]),
                    );
                    skin_weights.push(SkinWeights {
                        joints: j,
                        weights: w,
                    });
                }
            } else {
                skin_weights.resize(
                    vertices.len(),
                    SkinWeights {
                        joints: [0; 4],
                        weights: [1.0, 0.0, 0.0, 0.0],
                    },
                );
            }

            let index_start =
                u32::try_from(indices.len()).map_err(|_| AnimError::IndexOverflow {
                    context: "mesh index count",
                })?;

            match reader.read_indices() {
                Some(read_indices) => {
                    for raw_idx in read_indices.into_u32() {
                        if raw_idx as usize >= prim_vertex_count {
                            return Err(AnimError::InvalidGltf {
                                detail: format!(
                                    "mesh {mesh_idx} index {raw_idx} exceeds primitive vertex count {prim_vertex_count}"
                                ),
                            });
                        }
                        let global_idx =
                            base_vertex
                                .checked_add(raw_idx)
                                .ok_or(AnimError::IndexOverflow {
                                    context: "global vertex index",
                                })?;
                        indices.push(global_idx);
                    }
                }
                None => {
                    for i in 0..prim_vertex_count {
                        let local_idx = u32::try_from(i).map_err(|_| AnimError::IndexOverflow {
                            context: "implicit vertex index",
                        })?;
                        let global_idx =
                            base_vertex
                                .checked_add(local_idx)
                                .ok_or(AnimError::IndexOverflow {
                                    context: "global vertex index",
                                })?;
                        indices.push(global_idx);
                    }
                }
            }

            let index_end = u32::try_from(indices.len()).map_err(|_| AnimError::IndexOverflow {
                context: "mesh index end",
            })?;

            let material_slot = match primitive.material().index() {
                Some(mat_idx) if mat_idx < material_count => {
                    u32::try_from(mat_idx).map_err(|_| AnimError::IndexOverflow {
                        context: "material slot",
                    })?
                }
                _ => 0,
            };

            submeshes.push(SubMesh {
                index_range: index_start..index_end,
                material_slot,
            });

            collect_primitive_morphs(&reader, base_vertex, prim_vertex_count, &mut morph_defs)?;
        }

        let bounds = MeshData::compute_bounds(&vertices);
        let total_vertices =
            u32::try_from(vertices.len()).map_err(|_| AnimError::IndexOverflow {
                context: "mesh total vertex count",
            })?;
        let morph_targets = if morph_defs.is_empty() {
            None
        } else {
            Some(MorphTargetSet::build(total_vertices, &morph_defs)?)
        };

        let default_morph_weights = mesh.weights().map_or_else(Vec::new, <[f32]>::to_vec);

        loaded_meshes.push(LoadedMesh {
            name: mesh
                .name()
                .map_or_else(|| format!("mesh_{mesh_idx}"), str::to_owned),
            mesh: MeshData {
                vertices,
                skin: if has_skin { Some(skin_weights) } else { None },
                indices,
                submeshes,
                bounds,
            },
            morph_targets,
            default_morph_weights,
        });
    }

    Ok(loaded_meshes)
}

fn collect_primitive_morphs<'a, F>(
    reader: &gltf::mesh::Reader<'a, 'a, F>,
    base_vertex: u32,
    prim_vertex_count: usize,
    morph_defs: &mut Vec<MorphTargetDef>,
) -> Result<(), AnimError>
where
    F: Clone + Fn(gltf::Buffer<'a>) -> Option<&'a [u8]>,
{
    for (target_idx, (pos_iter, norm_iter, _tan_iter)) in reader.read_morph_targets().enumerate() {
        while morph_defs.len() <= target_idx {
            morph_defs.push(MorphTargetDef {
                name: format!("morph_{}", morph_defs.len()),
                deltas: Vec::new(),
            });
        }

        let positions: Vec<[f32; 3]> = pos_iter.map_or_else(Vec::new, Iterator::collect);
        let normals: Vec<[f32; 3]> = norm_iter.map_or_else(Vec::new, Iterator::collect);
        let count = prim_vertex_count.min(positions.len().max(normals.len()));

        for i in 0..count {
            let dp = Vec3::from_array(positions.get(i).copied().unwrap_or([0.0; 3]));
            let dn = Vec3::from_array(normals.get(i).copied().unwrap_or([0.0; 3]));
            if dp.length_squared() <= 1e-12 && dn.length_squared() <= 1e-12 {
                continue;
            }
            let local_idx = u32::try_from(i).map_err(|_| AnimError::IndexOverflow {
                context: "morph vertex index",
            })?;
            let vertex_index =
                base_vertex
                    .checked_add(local_idx)
                    .ok_or(AnimError::IndexOverflow {
                        context: "morph global vertex index",
                    })?;
            morph_defs[target_idx].deltas.push(MorphTargetDelta {
                vertex_index,
                position: dp,
                normal: dn,
            });
        }
    }
    Ok(())
}

fn normalize_skin_weights(weights: [f32; 4]) -> [f32; 4] {
    let w0 = if weights[0].is_finite() {
        weights[0].max(0.0)
    } else {
        0.0
    };
    let w1 = if weights[1].is_finite() {
        weights[1].max(0.0)
    } else {
        0.0
    };
    let w2 = if weights[2].is_finite() {
        weights[2].max(0.0)
    } else {
        0.0
    };
    let w3 = if weights[3].is_finite() {
        weights[3].max(0.0)
    } else {
        0.0
    };
    let sum = w0 + w1 + w2 + w3;
    if sum > 1e-6 {
        [w0 / sum, w1 / sum, w2 / sum, w3 / sum]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

fn load_animations(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    node_to_bone: &HashMap<usize, u32>,
) -> Result<Vec<AnimationClip>, AnimError> {
    let mut clips = Vec::with_capacity(document.animations().len());

    for (anim_idx, anim) in document.animations().enumerate() {
        let mut bone_track_map: HashMap<u32, BoneTrack> = HashMap::new();
        let mut morph_tracks = Vec::new();
        let mut duration = 0.0f32;

        for channel in anim.channels() {
            let reader =
                channel.reader(|buffer| buffers.get(buffer.index()).map(|b| b.0.as_slice()));
            let Some(inputs) = reader.read_inputs() else {
                continue;
            };
            let times: Vec<f32> = inputs.collect();
            if times.is_empty() {
                continue;
            }
            if let Some(&last_time) = times.last()
                && last_time.is_finite()
            {
                duration = duration.max(last_time);
            }

            let interpolation = match channel.sampler().interpolation() {
                gltf::animation::Interpolation::Step => Interpolation::Step,
                gltf::animation::Interpolation::Linear => Interpolation::Linear,
                gltf::animation::Interpolation::CubicSpline => Interpolation::CubicSpline,
            };

            let Some(outputs) = reader.read_outputs() else {
                continue;
            };

            let target_node = channel.target().node().index();
            match outputs {
                gltf::animation::util::ReadOutputs::Translations(iter) => {
                    let Some(&bone_index) = node_to_bone.get(&target_node) else {
                        continue;
                    };
                    let values: Vec<Vec3> = iter.map(Vec3::from_array).collect();
                    let entry = bone_track_map
                        .entry(bone_index)
                        .or_insert_with(|| BoneTrack {
                            bone_index,
                            translation: None,
                            rotation: None,
                            scale: None,
                        });
                    entry.translation = Some(KeyframeTrack {
                        times,
                        values,
                        interpolation,
                    });
                }
                gltf::animation::util::ReadOutputs::Rotations(iter) => {
                    let Some(&bone_index) = node_to_bone.get(&target_node) else {
                        continue;
                    };
                    let values: Vec<Quat> = iter
                        .into_f32()
                        .map(|q| safe_normalize_quat(Quat::from_array(q)))
                        .collect();
                    let entry = bone_track_map
                        .entry(bone_index)
                        .or_insert_with(|| BoneTrack {
                            bone_index,
                            translation: None,
                            rotation: None,
                            scale: None,
                        });
                    entry.rotation = Some(KeyframeTrack {
                        times,
                        values,
                        interpolation,
                    });
                }
                gltf::animation::util::ReadOutputs::Scales(iter) => {
                    let Some(&bone_index) = node_to_bone.get(&target_node) else {
                        continue;
                    };
                    let values: Vec<Vec3> = iter.map(Vec3::from_array).collect();
                    let entry = bone_track_map
                        .entry(bone_index)
                        .or_insert_with(|| BoneTrack {
                            bone_index,
                            translation: None,
                            rotation: None,
                            scale: None,
                        });
                    entry.scale = Some(KeyframeTrack {
                        times,
                        values,
                        interpolation,
                    });
                }
                gltf::animation::util::ReadOutputs::MorphTargetWeights(iter) => {
                    let flat_weights: Vec<f32> = iter.into_f32().collect();
                    unpack_morph_tracks(&times, &flat_weights, &interpolation, &mut morph_tracks)?;
                }
            }
        }

        let mut bone_tracks: Vec<BoneTrack> = bone_track_map.into_values().collect();
        bone_tracks.sort_by_key(|t| t.bone_index);

        clips.push(AnimationClip {
            name: anim
                .name()
                .map_or_else(|| format!("clip_{anim_idx}"), str::to_owned),
            duration,
            bone_tracks,
            morph_tracks,
        });
    }

    Ok(clips)
}

fn unpack_morph_tracks(
    times: &[f32],
    flat_weights: &[f32],
    interpolation: &Interpolation,
    out: &mut Vec<MorphTrack>,
) -> Result<(), AnimError> {
    let key_count = times.len();
    if key_count == 0 || flat_weights.is_empty() {
        return Ok(());
    }
    let elements_per_key = match interpolation {
        Interpolation::CubicSpline => 3usize,
        Interpolation::Step
        | Interpolation::Linear
        | Interpolation::Bezier(_)
        | Interpolation::BezierVec3(_) => 1usize,
    };
    let divisor = key_count
        .checked_mul(elements_per_key)
        .ok_or(AnimError::IndexOverflow {
            context: "morph keyframe stride",
        })?;
    if divisor == 0 || flat_weights.len() % divisor != 0 {
        return Err(AnimError::InvalidGltf {
            detail: format!(
                "morph weight count {} is not divisible by {divisor}",
                flat_weights.len()
            ),
        });
    }
    let target_count = flat_weights.len() / divisor;

    for target_idx in 0..target_count {
        let target_id = u32::try_from(target_idx).map_err(|_| AnimError::IndexOverflow {
            context: "morph track target index",
        })?;
        let mut values = Vec::with_capacity(key_count * elements_per_key);
        match interpolation {
            Interpolation::Step
            | Interpolation::Linear
            | Interpolation::Bezier(_)
            | Interpolation::BezierVec3(_) => {
                for key in 0..key_count {
                    values.push(flat_weights[key * target_count + target_idx]);
                }
            }
            Interpolation::CubicSpline => {
                for key in 0..key_count {
                    let base = key * target_count * 3;
                    values.push(flat_weights[base + target_idx]);
                    values.push(flat_weights[base + target_count + target_idx]);
                    values.push(flat_weights[base + target_count * 2 + target_idx]);
                }
            }
        }
        out.push(MorphTrack {
            target_index: target_id,
            weights: KeyframeTrack {
                times: times.to_vec(),
                values,
                interpolation: interpolation.clone(),
            },
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_gltf_bytes_return_error_without_panicking() {
        assert!(load_gltf_bytes(b"not a gltf file", None).is_err());
        assert!(load_gltf_bytes(b"{}", None).is_err());

        // Valid JSON referencing an out-of-range buffer view / missing buffer.
        let malformed = br#"{
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 16, "uri": "does_not_exist.bin" }]
        }"#;
        assert!(load_gltf_bytes(malformed, None).is_err());
    }

    #[test]
    fn convert_16bit_and_float_images_preserves_channel_values() {
        let raw_16 = gltf::image::Data {
            width: 1,
            height: 1,
            format: gltf::image::Format::R16G16B16A16,
            pixels: [0u16, 32_768u16, 65_535u16, 65_535u16]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        };
        let img16 = convert_gltf_image(&raw_16).unwrap();
        assert_eq!(img16.rgba[0], 0);
        assert!((i16::from(img16.rgba[1]) - 128).abs() <= 1);
        assert_eq!(img16.rgba[2], 255);
        assert_eq!(img16.rgba[3], 255);

        let raw_f32 = gltf::image::Data {
            width: 1,
            height: 1,
            format: gltf::image::Format::R32G32B32A32FLOAT,
            pixels: [0.0f32, 0.5f32, 1.0f32, 0.25f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        };
        let img32 = convert_gltf_image(&raw_f32).unwrap();
        assert_eq!(img32.rgba[0], 0);
        assert!((i16::from(img32.rgba[1]) - 128).abs() <= 1);
        assert_eq!(img32.rgba[2], 255);
        assert!((i16::from(img32.rgba[3]) - 64).abs() <= 1);
    }

    #[test]
    fn truncated_image_buffer_returns_error() {
        let bad = gltf::image::Data {
            width: 4,
            height: 4,
            format: gltf::image::Format::R16G16B16,
            pixels: vec![0u8; 4],
        };
        assert!(convert_gltf_image(&bad).is_err());
    }

    #[test]
    fn valid_embedded_gltf_loads_mesh_and_preserves_shared_image_color_spaces() {
        // 3 vertices (36 bytes) + 3 u16 indices (6 bytes) + 2 bytes pad = 44 bytes.
        let mut bin = Vec::new();
        for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        for idx in [0u16, 1, 2] {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        bin.extend_from_slice(&[0u8; 2]);

        // Minimal 1x1 white PNG bytes embedded in a bufferView so slice import needs no base_dir.
        let png_bytes: &[u8] = &[
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1F, 0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41, 0x54, 0x78,
            0x9C, 0x63, 0xF8, 0xFF, 0xFF, 0xFF, 0x7F, 0x00, 0x09, 0xFB, 0x03, 0xFD, 0x2A, 0x86,
            0xE3, 0x8A, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        let png_offset = bin.len();
        bin.extend_from_slice(png_bytes);
        let bin_b64 = base64_encode(&bin);

        let json = format!(
            r#"{{
                "asset": {{ "version": "2.0" }},
                "buffers": [{{ "byteLength": {}, "uri": "data:application/octet-stream;base64,{bin_b64}" }}],
                "bufferViews": [
                    {{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }},
                    {{ "buffer": 0, "byteOffset": 36, "byteLength": 6 }},
                    {{ "buffer": 0, "byteOffset": {png_offset}, "byteLength": {} }}
                ],
                "accessors": [
                    {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0] }},
                    {{ "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }}
                ],
                "images": [{{ "bufferView": 2, "mimeType": "image/png" }}],
                "textures": [{{ "source": 0 }}],
                "materials": [
                    {{
                        "name": "shared_tex_mat",
                        "pbrMetallicRoughness": {{
                            "baseColorTexture": {{ "index": 0 }},
                            "metallicRoughnessTexture": {{ "index": 0 }}
                        }}
                    }}
                ],
                "meshes": [{{
                    "name": "tri",
                    "primitives": [{{
                        "attributes": {{ "POSITION": 0 }},
                        "indices": 1,
                        "material": 0
                    }}]
                }}]
            }}"#,
            bin.len(),
            png_bytes.len()
        );

        let loaded = load_gltf_bytes(json.as_bytes(), None).unwrap();
        assert_eq!(loaded.meshes.len(), 1);
        assert_eq!(loaded.meshes[0].mesh.vertices.len(), 3);
        assert_eq!(loaded.meshes[0].mesh.indices, vec![0, 1, 2]);
        assert_eq!(loaded.textures.len(), 1);

        let mat = &loaded.materials[0];
        let base_ref = mat.base_color_texture.unwrap();
        let mr_ref = mat.metallic_roughness_texture.unwrap();
        assert_eq!(base_ref.image_index, 0);
        assert_eq!(mr_ref.image_index, 0);
        assert_eq!(base_ref.color_space, ColorSpace::Srgb);
        assert_eq!(mr_ref.color_space, ColorSpace::Linear);
    }

    fn base64_encode(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        for chunk in input.chunks(3) {
            let b0 = chunk[0];
            let b1 = chunk.get(1).copied().unwrap_or(0);
            let b2 = chunk.get(2).copied().unwrap_or(0);
            let triple = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
            out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((triple >> 6) & 0x3F) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(triple & 0x3F) as usize] as char
            } else {
                '='
            });
        }
        out
    }
}
