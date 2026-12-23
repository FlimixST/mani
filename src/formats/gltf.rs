use std::path::Path;

use glam::{Mat3, Mat4, Vec3};
use thiserror::Error;

use crate::anim::gltf_anim::GltfRig;
use crate::core::asset::{
    AlphaMode, AssetData, Bone, Material, ShadingModel, Submesh, TextureColorSpace, TextureData,
    TextureSource, Vertex,
};

const MAX_NODE_DEPTH: usize = 128;

#[derive(Debug, Error)]
pub enum GltfError {
    #[error("glTF load failed: {0}")]
    Load(#[from] gltf::Error),
}

pub struct LoadedGltf {
    pub asset: AssetData,
    pub rig: Option<GltfRig>,
}

/// Loads a `.glb` or `.gltf` file in one pass, extracting mesh data and an optional animation rig.
pub fn load_file(path: impl AsRef<Path>) -> Result<LoadedGltf, GltfError> {
    let path = path.as_ref();
    let (document, buffers, images) = gltf::import(path)?;
    let asset = from_gltf(&document, &buffers, &images);
    let rig = GltfRig::from_gltf(&document, &buffers);
    Ok(LoadedGltf { asset, rig })
}

pub fn from_gltf(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
) -> AssetData {
    let mut textures: Vec<TextureSource> = images
        .iter()
        .map(|img| {
            let rgba = convert_image_to_rgba8(img);
            TextureSource {
                data: TextureData::Rgba8 {
                    width_px: img.width,
                    height_px: img.height,
                    pixels: rgba,
                },
                color_space: TextureColorSpace::Srgb,
            }
        })
        .collect();

    let mut materials: Vec<Material> = document
        .materials()
        .map(|m| {
            let pbr = m.pbr_metallic_roughness();
            let albedo_idx = pbr.base_color_texture().map(|t| t.texture().source().index() as u32);
            let normal_idx = m.normal_texture().map(|t| t.texture().source().index() as u32);
            let mr_idx = pbr
                .metallic_roughness_texture()
                .map(|t| t.texture().source().index() as u32);
            let occ_idx = m.occlusion_texture().map(|t| t.texture().source().index() as u32);
            let emissive_idx = m.emissive_texture().map(|t| t.texture().source().index() as u32);

            if let Some(i) = normal_idx {
                textures[i as usize].color_space = TextureColorSpace::Linear;
            }
            if let Some(i) = mr_idx {
                textures[i as usize].color_space = TextureColorSpace::Linear;
            }
            if let Some(i) = occ_idx {
                textures[i as usize].color_space = TextureColorSpace::Linear;
            }

            let alpha_mode = match m.alpha_mode() {
                gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
                gltf::material::AlphaMode::Mask => AlphaMode::Mask,
                gltf::material::AlphaMode::Blend => AlphaMode::Blend,
            };

            let shading = if m.unlit() {
                ShadingModel::Unlit
            } else {
                ShadingModel::Pbr
            };

            Material {
                name: m.name().unwrap_or("").to_owned(),
                shading,
                alpha_mode,
                alpha_cutoff: m.alpha_cutoff().unwrap_or(0.5),
                double_sided: m.double_sided(),
                base_color: pbr.base_color_factor(),
                emissive_color: m.emissive_factor(),
                metallic: pbr.metallic_factor(),
                roughness: pbr.roughness_factor(),
                albedo_texture: albedo_idx,
                normal_texture: normal_idx,
                metallic_roughness_texture: mr_idx,
                occlusion_texture: occ_idx,
                emissive_texture: emissive_idx,
                ..Default::default()
            }
        })
        .collect();

    let default_mat_index = materials.len() as u32;
    materials.push(Material {
        name: "default".to_owned(),
        shading: ShadingModel::Pbr,
        ..Default::default()
    });

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut submeshes = Vec::new();

    let mut parent_map = vec![-1i32; document.nodes().len()];
    for n in document.nodes() {
        for child in n.children() {
            parent_map[child.index()] = n.index() as i32;
        }
    }

    if let Some(scene) = document.default_scene().or_else(|| document.scenes().next()) {
        for node in scene.nodes() {
            traverse_node(
                &node,
                Mat4::IDENTITY,
                buffers,
                default_mat_index,
                &mut vertices,
                &mut indices,
                &mut submeshes,
                0,
            );
        }
    } else {
        for node in document.nodes() {
            if parent_map[node.index()] < 0 {
                traverse_node(
                    &node,
                    Mat4::IDENTITY,
                    buffers,
                    default_mat_index,
                    &mut vertices,
                    &mut indices,
                    &mut submeshes,
                    0,
                );
            }
        }
    }

    let bones: Vec<Bone> = if let Some(skin) = document.skins().next() {
        let mut node_to_joint = vec![-1i32; document.nodes().len()];
        for (joint_idx, j) in skin.joints().enumerate() {
            node_to_joint[j.index()] = joint_idx as i32;
        }
        skin.joints()
            .map(|j| {
                let (t, _, _) = j.transform().decomposed();
                let mut parent_joint = -1i32;
                let mut cur = parent_map[j.index()];
                let mut steps = 0usize;
                while cur >= 0 && steps < MAX_NODE_DEPTH {
                    let ji = node_to_joint[cur as usize];
                    if ji >= 0 {
                        parent_joint = ji;
                        break;
                    }
                    cur = parent_map[cur as usize];
                    steps += 1;
                }
                Bone {
                    name: j.name().unwrap_or("").to_owned(),
                    parent_index: parent_joint,
                    rest_position: t,
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let bounds = AssetData::compute_bounds(&vertices);
    AssetData {
        name: document
            .default_scene()
            .and_then(|s| s.name())
            .unwrap_or("gltf")
            .to_owned(),
        vertices,
        indices,
        materials,
        submeshes,
        textures,
        bones,
        morphs: None,
        sdef_vertices: Vec::new(),
        bounds,
    }
}

#[allow(clippy::too_many_arguments)]
fn traverse_node(
    node: &gltf::Node<'_>,
    parent_mat: Mat4,
    buffers: &[gltf::buffer::Data],
    default_mat_index: u32,
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    submeshes: &mut Vec<Submesh>,
    depth: usize,
) {
    if depth >= MAX_NODE_DEPTH {
        return;
    }
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world = parent_mat * local;
    let is_skinned = node.skin().is_some();

    if let Some(mesh) = node.mesh() {
        let linear_mat = Mat3::from_mat4(world);
        let flip_winding = !is_skinned && world.determinant() < 0.0;
        let normal_mat = linear_mat.inverse().transpose();
        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|buf| Some(&buffers[buf.index()].0));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            let pos_vec: Vec<[f32; 3]> = positions.collect();
            let norm_vec: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; pos_vec.len()]);
            let uv_vec: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; pos_vec.len()]);
            let tan_vec: Vec<[f32; 4]> = reader
                .read_tangents()
                .map(|it| it.collect())
                .unwrap_or_else(|| vec![[0.0; 4]; pos_vec.len()]);
            let joints_vec: Vec<[u16; 4]> = reader
                .read_joints(0)
                .map(|j| j.into_u16().collect())
                .unwrap_or_else(|| vec![[0; 4]; pos_vec.len()]);
            let weights_vec: Vec<[f32; 4]> = reader
                .read_weights(0)
                .map(|w| w.into_f32().collect())
                .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 0.0]; pos_vec.len()]);

            let base_vertex = vertices.len() as u32;
            for i in 0..pos_vec.len() {
                let (pos, norm, tangent) = if is_skinned {
                    (pos_vec[i], norm_vec[i], tan_vec[i])
                } else {
                    let wp = world.transform_point3(Vec3::from_array(pos_vec[i]));
                    let wn = (normal_mat * Vec3::from_array(norm_vec[i])).normalize_or(Vec3::Y);
                    let raw_t = tan_vec[i];
                    let wt = if raw_t[3].abs() > 0.5 {
                        let t_dir = (linear_mat * Vec3::new(raw_t[0], raw_t[1], raw_t[2]))
                            .normalize_or(Vec3::X);
                        let sign = if flip_winding { -raw_t[3] } else { raw_t[3] };
                        [t_dir.x, t_dir.y, t_dir.z, sign]
                    } else {
                        raw_t
                    };
                    (wp.to_array(), wn.to_array(), wt)
                };
                vertices.push(Vertex {
                    position: pos,
                    normal: norm,
                    uv: uv_vec[i],
                    tangent,
                    joints: joints_vec[i],
                    weights: weights_vec[i],
                    edge_scale: 1.0,
                });
            }

            let first_index = indices.len() as u32;
            if let Some(read_idx) = reader.read_indices() {
                for idx in read_idx.into_u32() {
                    indices.push(base_vertex + idx);
                }
            } else {
                for i in 0..(pos_vec.len() as u32) {
                    indices.push(base_vertex + i);
                }
            }
            if flip_winding {
                let start = first_index as usize;
                let tri_count = (indices.len() - start) / 3;
                for t in 0..tri_count {
                    indices.swap(start + t * 3 + 1, start + t * 3 + 2);
                }
            }
            let index_count = (indices.len() as u32) - first_index;
            let material_index = prim
                .material()
                .index()
                .map_or(default_mat_index, |i| i as u32);
            submeshes.push(Submesh {
                first_index,
                index_count,
                material_index,
            });
        }
    }

    for child in node.children() {
        traverse_node(
            &child,
            world,
            buffers,
            default_mat_index,
            vertices,
            indices,
            submeshes,
            depth + 1,
        );
    }
}

fn convert_image_to_rgba8(img: &gltf::image::Data) -> Vec<u8> {
    match img.format {
        gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
        gltf::image::Format::R8G8B8 => {
            let mut out = Vec::with_capacity((img.width as usize) * (img.height as usize) * 4);
            for &[r, g, b] in img.pixels.as_chunks::<3>().0 {
                out.extend_from_slice(&[r, g, b, 255]);
            }
            out
        }
        gltf::image::Format::R8 => {
            let mut out = Vec::with_capacity((img.width as usize) * (img.height as usize) * 4);
            for &v in &img.pixels {
                out.extend_from_slice(&[v, v, v, 255]);
            }
            out
        }
        gltf::image::Format::R8G8 => {
            let mut out = Vec::with_capacity((img.width as usize) * (img.height as usize) * 4);
            for &[r, g] in img.pixels.as_chunks::<2>().0 {
                out.extend_from_slice(&[r, g, 0, 255]);
            }
            out
        }
        _ => vec![255u8; (img.width as usize) * (img.height as usize) * 4],
    }
}
