use std::num::NonZeroU64;
use std::sync::Arc;

use mani_core::{ColorSpace, Handle, LinearColor, Pool};
use mani_gpu::{BlendMode, GpuContext, GpuTexture, SamplerKey, TextureId};
use mani_shader::{BindingKind, DynamicMaterial, ShaderId, ShaderRegistry};
use rustc_hash::FxHashMap;

use crate::error::RenderError;
use crate::uniforms::PbrUniforms;

/// Built-in metallic-roughness PBR material parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct PbrMaterial {
    pub base_color: LinearColor,
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub alpha_cutoff: f32,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub blend_mode: BlendMode,
    pub double_sided: bool,
    pub albedo_texture: Option<TextureId>,
    pub normal_texture: Option<TextureId>,
    pub metallic_roughness_texture: Option<TextureId>,
    pub emissive_texture: Option<TextureId>,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self {
            base_color: LinearColor::WHITE,
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0, 0.0, 0.0],
            alpha_cutoff: 0.0,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            blend_mode: BlendMode::Opaque,
            double_sided: false,
            albedo_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            emissive_texture: None,
        }
    }
}

impl PbrMaterial {
    /// Packs material parameters into the GPU uniform layout.
    pub fn to_uniforms(&self) -> PbrUniforms {
        let mut flags = 0u32;
        if self.albedo_texture.is_some() {
            flags |= 1;
        }
        if self.normal_texture.is_some() {
            flags |= 2;
        }
        if self.metallic_roughness_texture.is_some() {
            flags |= 4;
        }
        if self.emissive_texture.is_some() {
            flags |= 8;
        }
        PbrUniforms {
            base_color: self.base_color.to_array(),
            emissive_alpha: [
                self.emissive[0],
                self.emissive[1],
                self.emissive[2],
                self.alpha_cutoff,
            ],
            mr_params: [
                self.metallic,
                self.roughness,
                self.normal_scale,
                self.occlusion_strength,
            ],
            texture_flags: [flags, 0, 0, 0],
        }
    }

    #[inline]
    pub const fn cull_mode(&self) -> Option<wgpu::Face> {
        if self.double_sided {
            None
        } else {
            Some(wgpu::Face::Back)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CustomMaterialSignature {
    shader_id: ShaderId,
    defines: Vec<String>,
    textures: Vec<(u32, TextureId, SamplerKey)>,
    uniform_capacity: u64,
    min_uniform_size: u64,
}

/// GPU-side representation of either a built-in PBR material or a custom `DynamicMaterial`.
#[derive(Debug)]
pub struct GpuMaterial {
    shader_id: ShaderId,
    blend_mode: BlendMode,
    cull_mode: Option<wgpu::Face>,
    alpha_tested: bool,
    uniform_buffer: wgpu::Buffer,
    bind_group_layout: Arc<wgpu::BindGroupLayout>,
    bind_group: wgpu::BindGroup,
    is_custom: bool,
    pbr_textures: [Option<TextureId>; 4],
    custom_sig: Option<CustomMaterialSignature>,
}

impl GpuMaterial {
    #[inline]
    pub const fn shader_id(&self) -> ShaderId {
        self.shader_id
    }

    #[inline]
    pub const fn blend_mode(&self) -> BlendMode {
        self.blend_mode
    }

    #[inline]
    pub const fn cull_mode(&self) -> Option<wgpu::Face> {
        self.cull_mode
    }

    #[inline]
    pub const fn is_alpha_tested(&self) -> bool {
        self.alpha_tested
    }

    #[inline]
    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    #[inline]
    pub fn bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }

    #[inline]
    pub fn uniform_buffer(&self) -> &wgpu::Buffer {
        &self.uniform_buffer
    }

    #[inline]
    pub const fn is_custom(&self) -> bool {
        self.is_custom
    }
}

/// Manages textures, built-in PBR materials, and custom `DynamicMaterial` bind groups.
#[derive(Debug)]
pub struct MaterialStore {
    pbr_shader_id: ShaderId,
    pbr_bgl: Arc<wgpu::BindGroupLayout>,
    white_srgb: Arc<GpuTexture>,
    white_linear: Arc<GpuTexture>,
    flat_normal: Arc<GpuTexture>,
    textures: FxHashMap<TextureId, Arc<GpuTexture>>,
    materials: Pool<GpuMaterial>,
}

impl MaterialStore {
    pub fn new(ctx: &GpuContext, pbr_shader_id: ShaderId) -> Result<Self, RenderError> {
        let pbr_bgl = Arc::new(create_pbr_bgl(ctx.device()));
        let white_srgb = Arc::new(GpuTexture::solid_1x1(
            ctx,
            [255, 255, 255, 255],
            ColorSpace::Srgb,
            Some("mani_fallback_white_srgb"),
        )?);
        let white_linear = Arc::new(GpuTexture::solid_1x1(
            ctx,
            [255, 255, 255, 255],
            ColorSpace::Linear,
            Some("mani_fallback_white_linear"),
        )?);
        let flat_normal = Arc::new(GpuTexture::solid_1x1(
            ctx,
            [128, 128, 255, 255],
            ColorSpace::Linear,
            Some("mani_fallback_flat_normal"),
        )?);

        Ok(Self {
            pbr_shader_id,
            pbr_bgl,
            white_srgb,
            white_linear,
            flat_normal,
            textures: FxHashMap::default(),
            materials: Pool::new(),
        })
    }

    /// Registers a texture so materials can reference it by [`TextureId`].
    pub fn register_texture(&mut self, texture: Arc<GpuTexture>) -> TextureId {
        let id = texture.id();
        self.textures.insert(id, texture);
        id
    }

    pub fn remove_texture(&mut self, id: TextureId) -> Option<Arc<GpuTexture>> {
        self.textures.remove(&id)
    }

    /// Inserts a built-in PBR material and returns its generational handle.
    pub fn insert_pbr(
        &mut self,
        ctx: &GpuContext,
        material: &PbrMaterial,
    ) -> Result<Handle<GpuMaterial>, RenderError> {
        let gpu_mat = self.build_pbr_gpu_material(ctx, material)?;
        Ok(self.materials.insert(gpu_mat)?)
    }

    /// Updates an existing built-in PBR material in place.
    pub fn update_pbr(
        &mut self,
        ctx: &GpuContext,
        handle: Handle<GpuMaterial>,
        material: &PbrMaterial,
    ) -> Result<(), RenderError> {
        let new_textures = [
            material.albedo_texture,
            material.normal_texture,
            material.metallic_roughness_texture,
            material.emissive_texture,
        ];
        if let Some(slot) = self.materials.get_mut(handle) {
            if !slot.is_custom && slot.pbr_textures == new_textures {
                let uniforms = material.to_uniforms();
                ctx.queue()
                    .write_buffer(&slot.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
                slot.blend_mode = material.blend_mode;
                slot.cull_mode = material.cull_mode();
                slot.alpha_tested = material.alpha_cutoff > 0.0;
                return Ok(());
            }
        } else {
            return Err(RenderError::InvalidMaterialHandle);
        }

        let gpu_mat = self.build_pbr_gpu_material(ctx, material)?;
        let slot = self
            .materials
            .get_mut(handle)
            .ok_or(RenderError::InvalidMaterialHandle)?;
        *slot = gpu_mat;
        Ok(())
    }

    /// Inserts a custom [`DynamicMaterial`], reflecting group 1 bindings via [`ShaderRegistry`].
    pub fn insert_custom(
        &mut self,
        ctx: &GpuContext,
        registry: &ShaderRegistry,
        material: &DynamicMaterial,
    ) -> Result<Handle<GpuMaterial>, RenderError> {
        let gpu_mat = self.build_custom_gpu_material(ctx, registry, material)?;
        Ok(self.materials.insert(gpu_mat)?)
    }

    /// Updates an existing custom [`DynamicMaterial`] in place.
    pub fn update_custom(
        &mut self,
        ctx: &GpuContext,
        registry: &ShaderRegistry,
        handle: Handle<GpuMaterial>,
        material: &DynamicMaterial,
    ) -> Result<(), RenderError> {
        if let Some(slot) = self.materials.get_mut(handle) {
            if slot.is_custom
                && let Some(sig) = &slot.custom_sig
                && sig.shader_id == material.shader_id()
                && sig.defines.as_slice() == material.defines()
                && sig.textures.len() == material.textures().len()
                && sig.textures.iter().zip(material.textures().iter()).all(
                    |(&(b, t, s), slot_tex)| {
                        b == slot_tex.binding && t == slot_tex.texture && s == slot_tex.sampler
                    },
                )
            {
                let uniform_bytes = material.uniform_bytes();
                let byte_len = u64::try_from(uniform_bytes.len()).unwrap_or(u64::MAX);
                if byte_len <= sig.uniform_capacity {
                    if !uniform_bytes.is_empty() && byte_len < sig.min_uniform_size {
                        return Err(RenderError::UniformSizeMismatch {
                            expected: sig.min_uniform_size,
                            actual: uniform_bytes.len(),
                        });
                    }
                    if !uniform_bytes.is_empty() {
                        ctx.queue()
                            .write_buffer(&slot.uniform_buffer, 0, uniform_bytes);
                    }
                    slot.blend_mode = material.blend_mode();
                    slot.cull_mode = material.cull_mode();
                    return Ok(());
                }
            }
        } else {
            return Err(RenderError::InvalidMaterialHandle);
        }

        let gpu_mat = self.build_custom_gpu_material(ctx, registry, material)?;
        let slot = self
            .materials
            .get_mut(handle)
            .ok_or(RenderError::InvalidMaterialHandle)?;
        *slot = gpu_mat;
        Ok(())
    }

    #[inline]
    pub fn get(&self, handle: Handle<GpuMaterial>) -> Option<&GpuMaterial> {
        self.materials.get(handle)
    }

    #[inline]
    pub fn remove(&mut self, handle: Handle<GpuMaterial>) -> Option<GpuMaterial> {
        self.materials.remove(handle)
    }

    #[inline]
    pub fn pbr_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.pbr_bgl
    }

    fn resolve_texture<'a>(
        &'a self,
        id: Option<TextureId>,
        fallback: &'a Arc<GpuTexture>,
    ) -> Result<&'a wgpu::TextureView, RenderError> {
        match id {
            Some(tex_id) => self
                .textures
                .get(&tex_id)
                .map(|t| t.view())
                .ok_or(RenderError::MissingTexture(tex_id)),
            None => Ok(fallback.view()),
        }
    }

    fn build_pbr_gpu_material(
        &self,
        ctx: &GpuContext,
        material: &PbrMaterial,
    ) -> Result<GpuMaterial, RenderError> {
        let uniforms = material.to_uniforms();
        let uniform_buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani_pbr_material_uniforms"),
            size: u64::try_from(size_of::<PbrUniforms>()).unwrap_or(64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue()
            .write_buffer(&uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let albedo_view = self.resolve_texture(material.albedo_texture, &self.white_srgb)?;
        let normal_view = self.resolve_texture(material.normal_texture, &self.flat_normal)?;
        let mr_view =
            self.resolve_texture(material.metallic_roughness_texture, &self.white_linear)?;
        let emissive_view = self.resolve_texture(material.emissive_texture, &self.white_srgb)?;
        let sampler = ctx.sampler(SamplerKey::LINEAR_REPEAT);

        let bind_group = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani_pbr_material_bg"),
            layout: &self.pbr_bgl,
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
                    resource: wgpu::BindingResource::TextureView(normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(mr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(emissive_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        Ok(GpuMaterial {
            shader_id: self.pbr_shader_id,
            blend_mode: material.blend_mode,
            cull_mode: material.cull_mode(),
            alpha_tested: material.alpha_cutoff > 0.0,
            uniform_buffer,
            bind_group_layout: Arc::clone(&self.pbr_bgl),
            bind_group,
            is_custom: false,
            pbr_textures: [
                material.albedo_texture,
                material.normal_texture,
                material.metallic_roughness_texture,
                material.emissive_texture,
            ],
            custom_sig: None,
        })
    }

    fn build_custom_gpu_material(
        &self,
        ctx: &GpuContext,
        registry: &ShaderRegistry,
        material: &DynamicMaterial,
    ) -> Result<GpuMaterial, RenderError> {
        let defines: Vec<&str> = material.defines().iter().map(String::as_str).collect();
        let compiled = registry.compile(material.shader_id(), &defines)?;
        let layout_entries = compiled
            .reflection
            .layout_entries_for_group(1, wgpu::ShaderStages::VERTEX_FRAGMENT);

        let bgl = Arc::new(ctx.device().create_bind_group_layout(
            &wgpu::BindGroupLayoutDescriptor {
                label: Some("mani_custom_material_bgl"),
                entries: &layout_entries,
            },
        ));

        let uniform_bytes = material.uniform_bytes();
        let min_buf_size = u64::try_from(uniform_bytes.len().max(16)).unwrap_or(16);
        let uniform_buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani_custom_material_uniforms"),
            size: min_buf_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !uniform_bytes.is_empty() {
            ctx.queue().write_buffer(&uniform_buffer, 0, uniform_bytes);
        }

        // Resolve samplers ahead of building BindGroupEntry slices so references stay valid.
        let mut resolved_samplers: Vec<(u32, Arc<wgpu::Sampler>)> = Vec::new();
        for info in compiled.reflection.bindings.iter().filter(|b| b.group == 1) {
            if let BindingKind::Sampler { comparison } = info.kind {
                let key = if comparison {
                    SamplerKey::SHADOW_COMPARE
                } else {
                    material
                        .textures()
                        .iter()
                        .find(|t| t.binding + 1 == info.binding)
                        .map_or(SamplerKey::LINEAR_REPEAT, |t| t.sampler)
                };
                resolved_samplers.push((info.binding, ctx.sampler(key)));
            }
        }

        let mut min_uniform_size = 0u64;
        let mut entries = Vec::with_capacity(layout_entries.len());
        for info in compiled.reflection.bindings.iter().filter(|b| b.group == 1) {
            match info.kind {
                BindingKind::UniformBuffer { min_size } => {
                    min_uniform_size = min_uniform_size.max(min_size);
                    if !uniform_bytes.is_empty() && (uniform_bytes.len() as u64) < min_size {
                        return Err(RenderError::UniformSizeMismatch {
                            expected: min_size,
                            actual: uniform_bytes.len(),
                        });
                    }
                    entries.push(wgpu::BindGroupEntry {
                        binding: info.binding,
                        resource: uniform_buffer.as_entire_binding(),
                    });
                }
                BindingKind::Texture2D { .. } => {
                    let view = match material
                        .textures()
                        .iter()
                        .find(|t| t.binding == info.binding)
                    {
                        Some(slot) => self.resolve_texture(Some(slot.texture), &self.white_srgb)?,
                        None => self.white_srgb.view(),
                    };
                    entries.push(wgpu::BindGroupEntry {
                        binding: info.binding,
                        resource: wgpu::BindingResource::TextureView(view),
                    });
                }
                BindingKind::Sampler { .. } => {
                    let sampler = resolved_samplers
                        .iter()
                        .find(|(b, _)| *b == info.binding)
                        .map(|(_, s)| s.as_ref())
                        .ok_or(RenderError::MissingShaderBinding {
                            group: 1,
                            binding: info.binding,
                        })?;
                    entries.push(wgpu::BindGroupEntry {
                        binding: info.binding,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    });
                }
                BindingKind::StorageBuffer { .. }
                | BindingKind::TextureCube
                | BindingKind::TextureDepth { .. } => {
                    return Err(RenderError::MissingShaderBinding {
                        group: 1,
                        binding: info.binding,
                    });
                }
            }
        }

        let bind_group = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani_custom_material_bg"),
            layout: &bgl,
            entries: &entries,
        });

        Ok(GpuMaterial {
            shader_id: material.shader_id(),
            blend_mode: material.blend_mode(),
            cull_mode: material.cull_mode(),
            alpha_tested: false,
            uniform_buffer,
            bind_group_layout: bgl,
            bind_group,
            is_custom: true,
            pbr_textures: [None; 4],
            custom_sig: Some(CustomMaterialSignature {
                shader_id: material.shader_id(),
                defines: material.defines().to_vec(),
                textures: material
                    .textures()
                    .iter()
                    .map(|t| (t.binding, t.texture, t.sampler))
                    .collect(),
                uniform_capacity: min_buf_size,
                min_uniform_size,
            }),
        })
    }
}

fn create_pbr_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let min_uniform = NonZeroU64::new(u64::try_from(size_of::<PbrUniforms>()).unwrap_or(64));
    let tex_2d = wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    };

    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani_pbr_material_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: min_uniform,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: tex_2d,
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: tex_2d,
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: tex_2d,
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: tex_2d,
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}
