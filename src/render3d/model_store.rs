use glam::Mat4;

use crate::core::asset::{
    AlphaMode, AssetData, Bounds, Material, MorphDelta, SdefVertex, ShadingModel, Submesh,
    TextureColorSpace,
};
use crate::core::handle::Pool;
use crate::gpu::device::Device;
use crate::gpu::texture::GpuTexture;
use crate::render3d::uniforms::{
    GpuBaseVertex, MaterialUniforms, SkinParams, SkinnedVertex, pack_base_vertex,
    pack_material_uniforms,
};
use crate::scene::world::{ModelId, ModelTag};

pub struct GpuMaterial {
    pub shading: ShadingModel,
    pub alpha_mode: AlphaMode,
    pub base_alpha_mode: AlphaMode,
    pub double_sided: bool,
    pub cast_shadow: bool,
    pub draw_edge: bool,
    pub base_draw_edge: bool,
    pub custom_shader: Option<u32>,
    pub uniform_buffer: wgpu::Buffer,
    pub bind_group: wgpu::BindGroup,
}

pub struct GpuModel {
    pub base_vertex_buffer: wgpu::Buffer,
    pub skinned_vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub bone_buffer: wgpu::Buffer,
    pub skin_params_buffer: wgpu::Buffer,
    pub morph_ranges_buffer: wgpu::Buffer,
    pub morph_deltas_buffer: wgpu::Buffer,
    pub morph_weights_buffer: wgpu::Buffer,
    pub sdef_buffer: wgpu::Buffer,
    pub skin_bg: wgpu::BindGroup,
    pub vertex_count: u32,
    pub index_count: u32,
    pub bone_count: u32,
    pub morph_count: u32,
    pub skin_dirty: bool,
    pub textures: Vec<Option<GpuTexture>>,
    pub materials: Vec<GpuMaterial>,
    pub submeshes: Vec<Submesh>,
    pub bounds: Bounds,
}

/// Generational GPU model store owning shared fallback textures and MMD toon ramps.
pub struct ModelStore {
    white_tex: GpuTexture,
    black_tex: GpuTexture,
    flat_normal_tex: GpuTexture,
    default_toon_tex: GpuTexture,
    shared_toon_textures: Vec<GpuTexture>,
    models: Pool<GpuModel, ModelTag>,
}

impl ModelStore {
    pub fn new(device: &Device) -> Self {
        let white_tex =
            GpuTexture::create_solid_rgba8(device, [255, 255, 255, 255], TextureColorSpace::Srgb);
        let black_tex =
            GpuTexture::create_solid_rgba8(device, [0, 0, 0, 255], TextureColorSpace::Srgb);
        let flat_normal_tex =
            GpuTexture::create_solid_rgba8(device, [128, 128, 255, 255], TextureColorSpace::Linear);
        let default_toon_tex = create_default_toon_ramp(device);
        let shared_toon_textures = (0..10)
            .map(|idx| create_shared_toon_ramp(device, idx))
            .collect();

        Self {
            white_tex,
            black_tex,
            flat_normal_tex,
            default_toon_tex,
            shared_toon_textures,
            models: Pool::new(),
        }
    }

    pub fn get(&self, id: ModelId) -> Option<&GpuModel> {
        self.models.get(id)
    }

    pub fn get_mut(&mut self, id: ModelId) -> Option<&mut GpuModel> {
        self.models.get_mut(id)
    }

    pub fn unload(&mut self, id: ModelId) -> bool {
        self.models.remove(id).is_some()
    }

    pub fn count(&self) -> u32 {
        self.models.len()
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (ModelId, &mut GpuModel)> {
        self.models.iter_mut()
    }

    pub fn upload(
        &mut self,
        device: &Device,
        sampler: &wgpu::Sampler,
        skin_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
        data: &AssetData,
    ) -> ModelId {
        let dev = &device.device;
        let vert_count = data.vertices.len().max(1);
        let base_verts: Vec<GpuBaseVertex> = if data.vertices.is_empty() {
            vec![GpuBaseVertex::default()]
        } else {
            data.vertices.iter().copied().map(pack_base_vertex).collect()
        };

        let base_vertex_buffer = create_buffer_with_data(
            dev,
            &device.queue,
            "mani-base-verts",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            bytemuck::cast_slice(&base_verts),
        );

        let skinned_vertex_buffer = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani-skinned-verts"),
            size: (vert_count as u64) * (std::mem::size_of::<SkinnedVertex>() as u64),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let idx_data: &[u32] = if data.indices.is_empty() {
            &[0u32]
        } else {
            &data.indices
        };
        let index_buffer = create_buffer_with_data(
            dev,
            &device.queue,
            "mani-indices",
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            bytemuck::cast_slice(idx_data),
        );

        let bone_count = data.bones.len().max(1);
        let identity_bones: Vec<[f32; 16]> = vec![Mat4::IDENTITY.to_cols_array(); bone_count];
        let bone_buffer = create_buffer_with_data(
            dev,
            &device.queue,
            "mani-bones",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            bytemuck::cast_slice(&identity_bones),
        );

        let (has_morphs, morph_count, morph_ranges_bytes, morph_deltas_bytes) =
            if let Some(m) = &data.morphs {
                (
                    1u32,
                    m.morph_count.max(1),
                    bytemuck::cast_slice(&m.vertex_ranges).to_vec(),
                    if m.deltas.is_empty() {
                        bytemuck::bytes_of(&MorphDelta::default()).to_vec()
                    } else {
                        bytemuck::cast_slice(&m.deltas).to_vec()
                    },
                )
            } else {
                (
                    0u32,
                    1u32,
                    bytemuck::cast_slice(&[[0u32; 2]]).to_vec(),
                    bytemuck::bytes_of(&MorphDelta::default()).to_vec(),
                )
            };

        let morph_ranges_buffer = create_buffer_with_data(
            dev,
            &device.queue,
            "mani-morph-ranges",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            &morph_ranges_bytes,
        );
        let morph_deltas_buffer = create_buffer_with_data(
            dev,
            &device.queue,
            "mani-morph-deltas",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            &morph_deltas_bytes,
        );
        let zero_weights = vec![0.0f32; morph_count as usize];
        let morph_weights_buffer = create_buffer_with_data(
            dev,
            &device.queue,
            "mani-morph-weights",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            bytemuck::cast_slice(&zero_weights),
        );

        let has_sdef = if data.sdef_vertices.len() == data.vertices.len() && !data.sdef_vertices.is_empty() {
            1u32
        } else {
            0u32
        };
        let sdef_bytes: Vec<u8> = if has_sdef != 0 {
            bytemuck::cast_slice(&data.sdef_vertices).to_vec()
        } else {
            bytemuck::bytes_of(&SdefVertex::default()).to_vec()
        };
        let sdef_buffer = create_buffer_with_data(
            dev,
            &device.queue,
            "mani-sdef",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            &sdef_bytes,
        );

        let skin_params = SkinParams {
            vertex_count: data.vertices.len() as u32,
            has_morphs,
            has_sdef,
            pad1: 0,
        };
        let skin_params_buffer = create_buffer_with_data(
            dev,
            &device.queue,
            "mani-skin-params",
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            bytemuck::bytes_of(&skin_params),
        );

        let skin_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani-skin-bg"),
            layout: skin_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: skin_params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: base_vertex_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bone_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: morph_ranges_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: morph_deltas_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: morph_weights_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: skinned_vertex_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: sdef_buffer.as_entire_binding(),
                },
            ],
        });

        let textures: Vec<Option<GpuTexture>> = data
            .textures
            .iter()
            .map(|src| GpuTexture::load_from_source(device, src, true).ok())
            .collect();

        let materials: Vec<GpuMaterial> = data
            .materials
            .iter()
            .map(|mat| self.build_gpu_material(device, sampler, material_bgl, mat, &textures))
            .collect();

        self.models.insert(GpuModel {
            base_vertex_buffer,
            skinned_vertex_buffer,
            index_buffer,
            bone_buffer,
            skin_params_buffer,
            morph_ranges_buffer,
            morph_deltas_buffer,
            morph_weights_buffer,
            sdef_buffer,
            skin_bg,
            vertex_count: data.vertices.len() as u32,
            index_count: data.indices.len() as u32,
            bone_count: bone_count as u32,
            morph_count,
            skin_dirty: true,
            textures,
            materials,
            submeshes: data.submeshes.clone(),
            bounds: data.bounds,
        })
    }

    pub fn update_bones(&mut self, device: &Device, id: ModelId, matrices: &[[f32; 16]]) {
        let Some(model) = self.models.get_mut(id) else {
            return;
        };
        let count = matrices.len().min(model.bone_count as usize);
        if count == 0 {
            return;
        }
        device
            .queue
            .write_buffer(&model.bone_buffer, 0, bytemuck::cast_slice(&matrices[..count]));
        model.skin_dirty = true;
    }

    pub fn update_morph_weights(&mut self, device: &Device, id: ModelId, weights: &[f32]) {
        let Some(model) = self.models.get_mut(id) else {
            return;
        };
        let count = weights.len().min(model.morph_count as usize);
        if count == 0 {
            return;
        }
        device.queue.write_buffer(
            &model.morph_weights_buffer,
            0,
            bytemuck::cast_slice(&weights[..count]),
        );
        model.skin_dirty = true;
    }

    pub fn update_material(
        &mut self,
        device: &Device,
        id: ModelId,
        material_index: usize,
        mat: &Material,
    ) {
        let Some(model) = self.models.get_mut(id) else {
            return;
        };
        let Some(gpu_mat) = model.materials.get_mut(material_index) else {
            return;
        };
        let u = pack_material_uniforms(mat);
        device
            .queue
            .write_buffer(&gpu_mat.uniform_buffer, 0, bytemuck::bytes_of(&u));
        gpu_mat.alpha_mode = if mat.base_color[3] < 0.995 {
            AlphaMode::Blend
        } else {
            gpu_mat.base_alpha_mode
        };
        gpu_mat.draw_edge = gpu_mat.base_draw_edge
            && mat.edge_size > 0.0
            && mat.base_color[3] >= 0.05
            && mat.edge_color[3] >= 0.05;
    }

    pub fn update_materials(&mut self, device: &Device, id: ModelId, materials: &[Material]) {
        let Some(model) = self.models.get_mut(id) else {
            return;
        };
        for (gpu_mat, mat) in model.materials.iter_mut().zip(materials.iter()) {
            let u = pack_material_uniforms(mat);
            device
                .queue
                .write_buffer(&gpu_mat.uniform_buffer, 0, bytemuck::bytes_of(&u));
            gpu_mat.alpha_mode = if mat.base_color[3] < 0.995 {
                AlphaMode::Blend
            } else {
                gpu_mat.base_alpha_mode
            };
            gpu_mat.draw_edge = gpu_mat.base_draw_edge
                && mat.edge_size > 0.0
                && mat.base_color[3] >= 0.05
                && mat.edge_color[3] >= 0.05;
        }
    }

    pub fn update_model_texture(
        &mut self,
        device: &Device,
        id: ModelId,
        texture_index: usize,
        rgba: &[u8],
    ) -> bool {
        let Some(model) = self.models.get(id) else {
            return false;
        };
        let Some(Some(tex)) = model.textures.get(texture_index) else {
            return false;
        };
        tex.update_rgba8(device, rgba);
        true
    }

    pub fn set_material_blend(&mut self, id: ModelId, material_index: usize, blend: bool) {
        let Some(model) = self.models.get_mut(id) else {
            return;
        };
        let Some(gpu_mat) = model.materials.get_mut(material_index) else {
            return;
        };
        gpu_mat.alpha_mode = if blend {
            AlphaMode::Blend
        } else {
            gpu_mat.base_alpha_mode
        };
    }

    pub fn set_material_custom_shader(
        &mut self,
        id: ModelId,
        material_index: usize,
        shader_id: Option<u32>,
    ) {
        let Some(model) = self.models.get_mut(id) else {
            return;
        };
        let Some(gpu_mat) = model.materials.get_mut(material_index) else {
            return;
        };
        gpu_mat.custom_shader = shader_id;
    }

    fn build_gpu_material(
        &self,
        device: &Device,
        sampler: &wgpu::Sampler,
        material_bgl: &wgpu::BindGroupLayout,
        mat: &Material,
        textures: &[Option<GpuTexture>],
    ) -> GpuMaterial {
        let u = pack_material_uniforms(mat);
        let uniform_buffer = create_buffer_with_data(
            &device.device,
            &device.queue,
            "mani-mat-uniforms",
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            bytemuck::bytes_of(&u),
        );

        let albedo_view = resolve_tex_view(textures, mat.albedo_texture, &self.white_tex);
        let (slot2_view, slot3_view, slot4_view) = if mat.shading == ShadingModel::MmdToon {
            let toon_view = if let Some(idx) = mat.toon_texture {
                resolve_tex_view(textures, Some(idx), &self.default_toon_tex)
            } else if let Some(shared) = mat.shared_toon_index {
                self.shared_toon_textures
                    .get(shared as usize)
                    .map_or(&self.default_toon_tex.view, |t| &t.view)
            } else {
                &self.default_toon_tex.view
            };
            let sphere_view = resolve_tex_view(textures, mat.sphere_texture, &self.black_tex);
            (toon_view, sphere_view, &self.black_tex.view)
        } else {
            let normal_view = resolve_tex_view(textures, mat.normal_texture, &self.flat_normal_tex);
            let mr_view =
                resolve_tex_view(textures, mat.metallic_roughness_texture, &self.white_tex);
            let emissive_view = resolve_tex_view(textures, mat.emissive_texture, &self.black_tex);
            (normal_view, mr_view, emissive_view)
        };

        let bind_group = device.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani-mat-bg"),
            layout: material_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(slot2_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(slot3_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(slot4_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });

        let _ = std::mem::size_of::<MaterialUniforms>();
        GpuMaterial {
            shading: mat.shading,
            alpha_mode: mat.alpha_mode,
            base_alpha_mode: mat.alpha_mode,
            double_sided: mat.double_sided,
            cast_shadow: mat.cast_shadow,
            draw_edge: mat.draw_edge,
            base_draw_edge: mat.draw_edge,
            custom_shader: None,
            uniform_buffer,
            bind_group,
        }
    }
}

fn resolve_tex_view<'a>(
    textures: &'a [Option<GpuTexture>],
    opt: Option<u32>,
    fallback: &'a GpuTexture,
) -> &'a wgpu::TextureView {
    opt.and_then(|idx| textures.get(idx as usize))
        .and_then(|t| t.as_ref())
        .map_or(&fallback.view, |t| &t.view)
}

fn create_buffer_with_data(
    dev: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    usage: wgpu::BufferUsages,
    bytes: &[u8],
) -> wgpu::Buffer {
    let size = (bytes.len().max(16) as u64).next_multiple_of(4);
    let buffer = dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buffer, 0, bytes);
    }
    buffer
}

struct ToonPreset {
    shadow_rgb: [f32; 3],
    edge_lo: f32,
    edge_hi: f32,
}

const SHARED_TOON_PRESETS: [ToonPreset; 10] = [
    ToonPreset { shadow_rgb: [0.72, 0.72, 0.72], edge_lo: 0.44, edge_hi: 0.56 },
    ToonPreset { shadow_rgb: [0.65, 0.55, 0.52], edge_lo: 0.42, edge_hi: 0.54 },
    ToonPreset { shadow_rgb: [0.56, 0.58, 0.68], edge_lo: 0.42, edge_hi: 0.54 },
    ToonPreset { shadow_rgb: [0.48, 0.48, 0.54], edge_lo: 0.46, edge_hi: 0.52 },
    ToonPreset { shadow_rgb: [0.68, 0.60, 0.58], edge_lo: 0.36, edge_hi: 0.58 },
    ToonPreset { shadow_rgb: [0.50, 0.52, 0.60], edge_lo: 0.34, edge_hi: 0.58 },
    ToonPreset { shadow_rgb: [0.42, 0.42, 0.46], edge_lo: 0.48, edge_hi: 0.52 },
    ToonPreset { shadow_rgb: [0.78, 0.76, 0.78], edge_lo: 0.30, edge_hi: 0.60 },
    ToonPreset { shadow_rgb: [0.60, 0.62, 0.72], edge_lo: 0.45, edge_hi: 0.55 },
    ToonPreset { shadow_rgb: [0.35, 0.35, 0.38], edge_lo: 0.47, edge_hi: 0.53 },
];

fn create_shared_toon_ramp(device: &Device, preset_idx: usize) -> GpuTexture {
    let p = &SHARED_TOON_PRESETS[preset_idx.min(9)];
    let mut pixels = [0u8; 64 * 4];
    let span = (p.edge_hi - p.edge_lo).max(1e-4);
    for y in 0..64usize {
        let t = 1.0 - (y as f32) / 63.0;
        let s = ((t - p.edge_lo) / span).clamp(0.0, 1.0);
        let smooth = s * s * (3.0 - 2.0 * s);
        let r = (p.shadow_rgb[0] + (1.0 - p.shadow_rgb[0]) * smooth).clamp(0.0, 1.0);
        let g = (p.shadow_rgb[1] + (1.0 - p.shadow_rgb[1]) * smooth).clamp(0.0, 1.0);
        let b = (p.shadow_rgb[2] + (1.0 - p.shadow_rgb[2]) * smooth).clamp(0.0, 1.0);
        pixels[y * 4] = (r * 255.0) as u8;
        pixels[y * 4 + 1] = (g * 255.0) as u8;
        pixels[y * 4 + 2] = (b * 255.0) as u8;
        pixels[y * 4 + 3] = 255;
    }
    GpuTexture::upload_rgba8(device, 1, 64, &pixels, TextureColorSpace::Srgb, false)
}

fn create_default_toon_ramp(device: &Device) -> GpuTexture {
    let mut pixels = [0u8; 64 * 4];
    for y in 0..64usize {
        let t = 1.0 - (y as f32) / 63.0;
        let s = ((t - 0.38) / 0.14).clamp(0.0, 1.0);
        let smooth = s * s * (3.0 - 2.0 * s);
        let v = ((0.55 + 0.45 * smooth) * 255.0) as u8;
        pixels[y * 4] = v;
        pixels[y * 4 + 1] = v;
        pixels[y * 4 + 2] = v;
        pixels[y * 4 + 3] = 255;
    }
    GpuTexture::upload_rgba8(device, 1, 64, &pixels, TextureColorSpace::Srgb, false)
}
