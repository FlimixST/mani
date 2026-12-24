use std::path::Path;

use glam::{Mat4, Vec3, Vec4};

use crate::core::asset::{AlphaMode, AssetData, Material, ShadingModel};
use crate::core::surface::AlphaMode as SurfaceAlphaMode;
use crate::gpu::buffer::DynamicBuffer;
use crate::gpu::device::{Device, GpuError, RenderTarget, SurfaceTarget};
use crate::gpu::shader::ComposeError;
use crate::render3d::ibl::{IblBaker, IblEnv, IblError};
use crate::render3d::model_store::ModelStore;
use crate::render3d::pipelines::{
    BlendKind, CustomShaderOptions, PipelineLayouts, PipelineSet, create_custom_mesh_pipeline,
    create_custom_post_pipeline,
};
use crate::render3d::uniforms::{
    BlurUniforms, CLUSTER_COUNT, CLUSTER_X, CLUSTER_Y, CLUSTER_Z, ClusterCullUniforms,
    ClusterRange, FrameUniforms, GpuLight, MAX_LIGHTS_PER_CLUSTER, PostUniforms,
    SHADOW_CASCADE_COUNT, SHADOW_MAP_SIZE, ShadowCascadeUniforms, pack_light,
};
use crate::scene::camera::Projection;
use crate::scene::frustum::Frustum;
use crate::scene::particles::{GpuParticle, ParticlePool};
use crate::scene::world::{MAX_SCENE_LIGHTS, ModelId, SkySettings, World};

const BLUR_PASS_SLOTS: usize = 6;

struct OwnedCustomShader {
    wgsl_source: String,
    cull_mode: Option<wgpu::Face>,
    blend_kind: BlendKind,
    depth_write: bool,
    pipeline: wgpu::RenderPipeline,
}

struct OwnedPostShader {
    wgsl_source: String,
    pipeline: wgpu::RenderPipeline,
}

#[derive(Copy, Clone, Debug)]
pub struct TransparentDraw {
    pub model_id: ModelId,
    pub submesh_index: u32,
    pub first_instance: u32,
    pub instance_count: u32,
    pub sort_dist_sq: f32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuInstance {
    model: [f32; 16],
    color_tint: [f32; 4],
    emissive_add: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuInstance>() == 96);

#[derive(Copy, Clone)]
struct PendingInstance {
    model_id: ModelId,
    culled: bool,
    gpu: GpuInstance,
    world_center: Vec3,
}

struct OwnedIblEnv {
    env: IblEnv,
    frame_bg: wgpu::BindGroup,
}

#[derive(Copy, Clone)]
struct DrawItem {
    model_id: ModelId,
    first_instance: u32,
    visible_count: u32,
    total_count: u32,
}

struct BlurTarget {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    width_px: u32,
    height_px: u32,
}

impl BlurTarget {
    fn new(dev: &wgpu::Device, width_px: u32, height_px: u32) -> Self {
        let w = width_px.max(1);
        let h = height_px.max(1);
        let texture = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani-blur-target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: RenderTarget::HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            _texture: texture,
            view,
            width_px: w,
            height_px: h,
        }
    }
}

/// 3D scene renderer coordinating skinning, CSM shadows, clustered lighting, PBR/MMD shading,
/// sorted transparency, particles, Dual Kawase blur/bloom, and post-processing.
pub struct Renderer {
    msaa_samples: u8,
    sampler: wgpu::Sampler,
    clamp_sampler: wgpu::Sampler,
    _shadow_sampler: wgpu::Sampler,

    pub models: ModelStore,
    pub ibl: IblBaker,

    _shadow_tex: wgpu::Texture,
    _shadow_view: wgpu::TextureView,
    shadow_layer_views: Vec<wgpu::TextureView>,

    blur_half: BlurTarget,
    blur_quarter: BlurTarget,
    bloom_half: BlurTarget,
    bloom_quarter: BlurTarget,
    blur_generation: u64,

    frame_uniform_buf: wgpu::Buffer,
    shadow_uniform_bufs: [wgpu::Buffer; SHADOW_CASCADE_COUNT as usize],
    light_cull_uniform_buf: wgpu::Buffer,
    blur_uniform_bufs: [wgpu::Buffer; BLUR_PASS_SLOTS],
    post_uniform_buf: wgpu::Buffer,

    lights_buffer: wgpu::Buffer,
    _cluster_ranges_buffer: wgpu::Buffer,
    _cluster_indices_buffer: wgpu::Buffer,

    _frame_bgl: wgpu::BindGroupLayout,
    _shadow_frame_bgl: wgpu::BindGroupLayout,
    blur_bgl: wgpu::BindGroupLayout,
    post_bgl: wgpu::BindGroupLayout,
    material_bgl: wgpu::BindGroupLayout,
    skin_bgl: wgpu::BindGroupLayout,
    _light_cull_bgl: wgpu::BindGroupLayout,

    frame_bg: wgpu::BindGroup,
    shadow_frame_bgs: [wgpu::BindGroup; SHADOW_CASCADE_COUNT as usize],
    light_cull_bg: wgpu::BindGroup,
    post_bg: wgpu::BindGroup,
    post_bg_generation: u64,

    layouts: PipelineLayouts,
    pipelines: PipelineSet,

    instance_buffer: DynamicBuffer<GpuInstance>,
    particle_buffer: DynamicBuffer<GpuParticle>,

    pending_instances: Vec<PendingInstance>,
    instance_scratch: Vec<GpuInstance>,
    draw_items: Vec<DrawItem>,
    transparent_draws: Vec<TransparentDraw>,
    custom_shaders: Vec<Option<OwnedCustomShader>>,
    custom_post_shaders: Vec<Option<OwnedPostShader>>,
    ibl_envs: Vec<Option<OwnedIblEnv>>,
    active_ibl: Option<u32>,

    pub shadows_enabled: bool,
}

impl Renderer {
    pub fn new(device: &Device, render_target: &RenderTarget) -> Result<Self, ComposeError> {
        let dev = &device.device;
        let msaa_samples = render_target.msaa_samples;

        let sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mani-linear-repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let clamp_sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mani-linear-clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shadow_sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mani-shadow-cmp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let shadow_tex = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani-shadow-map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: SHADOW_CASCADE_COUNT,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: RenderTarget::DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(SHADOW_CASCADE_COUNT),
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        });
        let shadow_layer_views: Vec<wgpu::TextureView> = (0..SHADOW_CASCADE_COUNT)
            .map(|layer| {
                shadow_tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    aspect: wgpu::TextureAspect::DepthOnly,
                    ..Default::default()
                })
            })
            .collect();

        let models = ModelStore::new(device);
        let ibl = IblBaker::new(device);

        let make_uniform = |label: &str, size: usize| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let frame_uniform_buf = make_uniform("mani-frame-u", std::mem::size_of::<FrameUniforms>());
        let shadow_uniform_bufs: [wgpu::Buffer; SHADOW_CASCADE_COUNT as usize] =
            std::array::from_fn(|_| {
                make_uniform("mani-shadow-u", std::mem::size_of::<ShadowCascadeUniforms>())
            });
        let light_cull_uniform_buf =
            make_uniform("mani-lc-u", std::mem::size_of::<ClusterCullUniforms>());
        let blur_uniform_bufs: [wgpu::Buffer; BLUR_PASS_SLOTS] =
            std::array::from_fn(|_| make_uniform("mani-blur-u", std::mem::size_of::<BlurUniforms>()));
        let post_uniform_buf = make_uniform("mani-post-u", std::mem::size_of::<PostUniforms>());

        let lights_buffer = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani-lights"),
            size: (MAX_SCENE_LIGHTS * std::mem::size_of::<GpuLight>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cluster_ranges_buffer = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani-cluster-ranges"),
            size: (CLUSTER_COUNT as u64) * (std::mem::size_of::<ClusterRange>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cluster_indices_buffer = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani-cluster-indices"),
            size: (CLUSTER_COUNT as u64) * (MAX_LIGHTS_PER_CLUSTER as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let frame_bgl = create_frame_bgl(dev);
        let shadow_frame_bgl = create_shadow_frame_bgl(dev);
        let blur_bgl = create_blur_bgl(dev);
        let post_bgl = create_post_bgl(dev, msaa_samples > 1);
        let material_bgl = create_material_bgl(dev);
        let skin_bgl = create_skin_bgl(dev);
        let light_cull_bgl = create_light_cull_bgl(dev);

        let layouts = PipelineLayouts {
            mesh: dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mani-mesh-layout"),
                bind_group_layouts: &[&frame_bgl, &material_bgl],
                push_constant_ranges: &[],
            }),
            shadow_opaque: dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mani-shadow-opaque-layout"),
                bind_group_layouts: &[&shadow_frame_bgl],
                push_constant_ranges: &[],
            }),
            shadow_mask: dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mani-shadow-mask-layout"),
                bind_group_layouts: &[&shadow_frame_bgl, &material_bgl],
                push_constant_ranges: &[],
            }),
            frame_only: dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mani-frame-only-layout"),
                bind_group_layouts: &[&frame_bgl],
                push_constant_ranges: &[],
            }),
            blur: dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mani-blur-layout"),
                bind_group_layouts: &[&blur_bgl],
                push_constant_ranges: &[],
            }),
            post: dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mani-post-layout"),
                bind_group_layouts: &[&post_bgl],
                push_constant_ranges: &[],
            }),
            skin: dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mani-skin-layout"),
                bind_group_layouts: &[&skin_bgl],
                push_constant_ranges: &[],
            }),
            light_cull: dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mani-lc-layout"),
                bind_group_layouts: &[&light_cull_bgl],
                push_constant_ranges: &[],
            }),
        };

        let pipelines = PipelineSet::new(dev, &layouts, u32::from(msaa_samples))?;

        let frame_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani-frame-bg"),
            layout: &frame_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&ibl.irradiance_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&ibl.prefilter_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&ibl.brdf_lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&ibl.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: lights_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: cluster_ranges_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: cluster_indices_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&ibl.env_cube_view),
                },
            ],
        });

        let shadow_frame_bgs: [wgpu::BindGroup; SHADOW_CASCADE_COUNT as usize] =
            std::array::from_fn(|ci| {
                dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mani-shadow-frame-bg"),
                    layout: &shadow_frame_bgl,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: shadow_uniform_bufs[ci].as_entire_binding(),
                    }],
                })
            });

        let light_cull_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani-lc-bg"),
            layout: &light_cull_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: light_cull_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lights_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cluster_ranges_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cluster_indices_buffer.as_entire_binding(),
                },
            ],
        });

        let half_w = (render_target.width_px / 2).max(1);
        let half_h = (render_target.height_px / 2).max(1);
        let quarter_w = (half_w / 2).max(1);
        let quarter_h = (half_h / 2).max(1);
        let blur_half = BlurTarget::new(dev, half_w, half_h);
        let blur_quarter = BlurTarget::new(dev, quarter_w, quarter_h);
        let bloom_half = BlurTarget::new(dev, half_w, half_h);
        let bloom_quarter = BlurTarget::new(dev, quarter_w, quarter_h);

        let post_bg = create_post_bg(
            dev,
            &post_bgl,
            &post_uniform_buf,
            &render_target.color_view,
            &clamp_sampler,
            &blur_half.view,
            &render_target.depth_view,
            &bloom_half.view,
        );

        let mut instance_buffer =
            DynamicBuffer::new(wgpu::BufferUsages::VERTEX, Some("mani-instances"));
        instance_buffer.ensure_capacity(device, 64);

        let mut particle_buffer =
            DynamicBuffer::new(wgpu::BufferUsages::VERTEX, Some("mani-particles"));
        particle_buffer.ensure_capacity(device, 256);

        Ok(Self {
            msaa_samples,
            sampler,
            clamp_sampler,
            _shadow_sampler: shadow_sampler,
            models,
            ibl,
            _shadow_tex: shadow_tex,
            _shadow_view: shadow_view,
            shadow_layer_views,
            blur_half,
            blur_quarter,
            bloom_half,
            bloom_quarter,
            blur_generation: render_target.generation,
            frame_uniform_buf,
            shadow_uniform_bufs,
            light_cull_uniform_buf,
            blur_uniform_bufs,
            post_uniform_buf,
            lights_buffer,
            _cluster_ranges_buffer: cluster_ranges_buffer,
            _cluster_indices_buffer: cluster_indices_buffer,
            _frame_bgl: frame_bgl,
            _shadow_frame_bgl: shadow_frame_bgl,
            blur_bgl,
            post_bgl,
            material_bgl,
            skin_bgl,
            _light_cull_bgl: light_cull_bgl,
            frame_bg,
            shadow_frame_bgs,
            light_cull_bg,
            post_bg,
            post_bg_generation: render_target.generation,
            layouts,
            pipelines,
            instance_buffer,
            particle_buffer,
            pending_instances: Vec::new(),
            instance_scratch: Vec::new(),
            draw_items: Vec::new(),
            transparent_draws: Vec::new(),
            custom_shaders: Vec::new(),
            custom_post_shaders: Vec::new(),
            ibl_envs: Vec::new(),
            active_ibl: None,
            shadows_enabled: true,
        })
    }

    pub fn upload_model(&mut self, device: &Device, data: &AssetData) -> ModelId {
        self.models
            .upload(device, &self.sampler, &self.skin_bgl, &self.material_bgl, data)
    }

    pub fn unload_model(&mut self, id: ModelId) -> bool {
        self.models.unload(id)
    }

    pub fn update_bones(&mut self, device: &Device, id: ModelId, matrices: &[[f32; 16]]) {
        self.models.update_bones(device, id, matrices);
    }

    pub fn update_morph_weights(&mut self, device: &Device, id: ModelId, weights: &[f32]) {
        self.models.update_morph_weights(device, id, weights);
    }

    pub fn update_material(
        &mut self,
        device: &Device,
        id: ModelId,
        material_index: usize,
        mat: &Material,
    ) {
        self.models.update_material(device, id, material_index, mat);
    }

    pub fn update_materials(&mut self, device: &Device, id: ModelId, materials: &[Material]) {
        self.models.update_materials(device, id, materials);
    }

    pub fn update_model_texture(
        &mut self,
        device: &Device,
        id: ModelId,
        texture_index: usize,
        rgba: &[u8],
    ) -> bool {
        self.models
            .update_model_texture(device, id, texture_index, rgba)
    }

    pub fn set_material_blend(&mut self, id: ModelId, material_index: usize, blend: bool) {
        self.models.set_material_blend(id, material_index, blend);
    }

    pub fn set_material_custom_shader(
        &mut self,
        id: ModelId,
        material_index: usize,
        shader_id: Option<u32>,
    ) {
        self.models
            .set_material_custom_shader(id, material_index, shader_id);
    }

    pub fn set_environment_hdr(
        &mut self,
        device: &Device,
        path: impl AsRef<Path>,
    ) -> Result<(), IblError> {
        self.ibl.load_equirect_hdr(device, path)
    }

    pub fn bake_procedural_sky_ibl(&mut self, device: &Device, sky: &SkySettings) {
        self.ibl.bake_procedural_sky(device, sky);
    }

    /// Allocates a cached per-scene IBL environment and its frame bind group.
    pub fn create_ibl(&mut self, device: &Device) -> u32 {
        let env = self.ibl.create_env(device);
        let frame_bg = self.build_frame_bg(
            &device.device,
            &env.irradiance_view,
            &env.prefilter_view,
            &env.env_cube_view,
        );
        let owned = OwnedIblEnv { env, frame_bg };
        if let Some(slot) = self.ibl_envs.iter().position(Option::is_none) {
            self.ibl_envs[slot] = Some(owned);
            slot as u32
        } else {
            let id = self.ibl_envs.len() as u32;
            self.ibl_envs.push(Some(owned));
            id
        }
    }

    pub fn destroy_ibl(&mut self, id: u32) -> bool {
        let Some(slot) = self.ibl_envs.get_mut(id as usize) else {
            return false;
        };
        if self.active_ibl == Some(id) {
            self.active_ibl = None;
        }
        slot.take().is_some()
    }

    pub fn bake_sky_ibl(&mut self, device: &Device, id: u32, sky: &SkySettings) -> bool {
        let Some(Some(owned)) = self.ibl_envs.get_mut(id as usize) else {
            return false;
        };
        self.ibl.bake_procedural_sky_into(device, sky, &mut owned.env);
        true
    }

    pub fn load_hdr_ibl(
        &mut self,
        device: &Device,
        id: u32,
        path: impl AsRef<Path>,
    ) -> Result<(), IblError> {
        let Some(Some(owned)) = self.ibl_envs.get_mut(id as usize) else {
            return Ok(());
        };
        self.ibl.load_equirect_hdr_into(device, path, &mut owned.env)
    }

    pub fn set_active_ibl(&mut self, id: Option<u32>) {
        self.active_ibl = id;
    }

    fn build_frame_bg(
        &self,
        dev: &wgpu::Device,
        irradiance_view: &wgpu::TextureView,
        prefilter_view: &wgpu::TextureView,
        env_cube_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani-frame-bg"),
            layout: &self._frame_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.frame_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self._shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self._shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(irradiance_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(prefilter_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.ibl.brdf_lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&self.ibl.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.lights_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: self._cluster_ranges_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self._cluster_indices_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(env_cube_view),
                },
            ],
        })
    }

    fn active_frame_bg(&self) -> &wgpu::BindGroup {
        self.active_ibl
            .and_then(|id| self.ibl_envs.get(id as usize))
            .and_then(Option::as_ref)
            .map_or(&self.frame_bg, |owned| &owned.frame_bg)
    }

    fn active_has_hdr_env(&self) -> bool {
        self.active_ibl
            .and_then(|id| self.ibl_envs.get(id as usize))
            .and_then(Option::as_ref)
            .map_or(self.ibl.has_hdr_env, |owned| owned.env.has_hdr_env)
    }

    pub fn blurred_scene_view(&self) -> &wgpu::TextureView {
        &self.blur_half.view
    }

    /// Rebuilds MSAA-dependent pipelines, custom shaders, and post bind groups for the new sample count.
    pub fn set_msaa_samples(
        &mut self,
        device: &Device,
        render_target: &mut RenderTarget,
        msaa_samples: u8,
    ) -> Result<(), ComposeError> {
        let samples = if msaa_samples >= 4 { 4 } else { 1 };
        if samples == self.msaa_samples && render_target.msaa_samples == samples {
            return Ok(());
        }
        render_target.set_msaa_samples(device, samples);

        let dev = &device.device;
        let post_bgl = create_post_bgl(dev, samples > 1);
        let post_layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mani-post-layout"),
            bind_group_layouts: &[&post_bgl],
            push_constant_ranges: &[],
        });
        let new_layouts = PipelineLayouts {
            mesh: self.layouts.mesh.clone(),
            shadow_opaque: self.layouts.shadow_opaque.clone(),
            shadow_mask: self.layouts.shadow_mask.clone(),
            frame_only: self.layouts.frame_only.clone(),
            blur: self.layouts.blur.clone(),
            post: post_layout,
            skin: self.layouts.skin.clone(),
            light_cull: self.layouts.light_cull.clone(),
        };
        let pipelines = PipelineSet::new(dev, &new_layouts, u32::from(samples))?;

        let mut rebuilt_custom = Vec::with_capacity(self.custom_shaders.len());
        for slot in &self.custom_shaders {
            if let Some(cs) = slot {
                let opts = CustomShaderOptions {
                    wgsl_source: &cs.wgsl_source,
                    cull_mode: cs.cull_mode,
                    blend_kind: cs.blend_kind,
                    depth_write: cs.depth_write,
                };
                let pipeline = create_custom_mesh_pipeline(
                    dev,
                    &new_layouts.mesh,
                    &opts,
                    u32::from(samples),
                )?;
                rebuilt_custom.push(Some(OwnedCustomShader {
                    wgsl_source: cs.wgsl_source.clone(),
                    cull_mode: cs.cull_mode,
                    blend_kind: cs.blend_kind,
                    depth_write: cs.depth_write,
                    pipeline,
                }));
            } else {
                rebuilt_custom.push(None);
            }
        }

        let mut rebuilt_post = Vec::with_capacity(self.custom_post_shaders.len());
        for slot in &self.custom_post_shaders {
            if let Some(ps) = slot {
                let pipeline = create_custom_post_pipeline(
                    dev,
                    &new_layouts.post,
                    &ps.wgsl_source,
                    u32::from(samples),
                )?;
                rebuilt_post.push(Some(OwnedPostShader {
                    wgsl_source: ps.wgsl_source.clone(),
                    pipeline,
                }));
            } else {
                rebuilt_post.push(None);
            }
        }

        self.post_bgl = post_bgl;
        self.layouts = new_layouts;
        self.pipelines = pipelines;
        self.custom_shaders = rebuilt_custom;
        self.custom_post_shaders = rebuilt_post;
        self.msaa_samples = samples;
        self.post_bg_generation = 0;
        self.sync_render_target_bindings(device, render_target);
        Ok(())
    }

    pub fn register_custom_shader(
        &mut self,
        device: &Device,
        opts: &CustomShaderOptions<'_>,
    ) -> Result<u32, ComposeError> {
        let pipeline = create_custom_mesh_pipeline(
            &device.device,
            &self.layouts.mesh,
            opts,
            u32::from(self.msaa_samples),
        )?;
        let entry = OwnedCustomShader {
            wgsl_source: opts.wgsl_source.to_owned(),
            cull_mode: opts.cull_mode,
            blend_kind: opts.blend_kind,
            depth_write: opts.depth_write,
            pipeline,
        };
        if let Some(idx) = self.custom_shaders.iter().position(Option::is_none) {
            self.custom_shaders[idx] = Some(entry);
            return Ok(idx as u32);
        }
        let idx = self.custom_shaders.len() as u32;
        self.custom_shaders.push(Some(entry));
        Ok(idx)
    }

    pub fn unregister_custom_shader(&mut self, id: u32) -> bool {
        let Some(slot) = self.custom_shaders.get_mut(id as usize) else {
            return false;
        };
        slot.take().is_some()
    }

    pub fn register_post_shader(
        &mut self,
        device: &Device,
        wgsl_source: &str,
    ) -> Result<u32, ComposeError> {
        let pipeline = create_custom_post_pipeline(
            &device.device,
            &self.layouts.post,
            wgsl_source,
            u32::from(self.msaa_samples),
        )?;
        let entry = OwnedPostShader {
            wgsl_source: wgsl_source.to_owned(),
            pipeline,
        };
        if let Some(idx) = self.custom_post_shaders.iter().position(Option::is_none) {
            self.custom_post_shaders[idx] = Some(entry);
            return Ok(idx as u32);
        }
        let idx = self.custom_post_shaders.len() as u32;
        self.custom_post_shaders.push(Some(entry));
        Ok(idx)
    }

    pub fn unregister_post_shader(&mut self, id: u32) -> bool {
        let Some(slot) = self.custom_post_shaders.get_mut(id as usize) else {
            return false;
        };
        slot.take().is_some()
    }

    pub fn render_to_surface(
        &mut self,
        device: &Device,
        render_target: &RenderTarget,
        surface_target: &mut SurfaceTarget,
        world: &mut World,
        particles: Option<&ParticlePool>,
    ) -> Result<(), GpuError> {
        let frame = surface_target.acquire_frame(device)?;
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.render_to_view(
            device,
            render_target,
            &view,
            world,
            particles,
            surface_target.alpha_mode,
        );
        frame.present();
        Ok(())
    }

    /// Runs the 3D scene and blur/bloom passes into `render_target` without the final post pass.
    pub fn render_offscreen(
        &mut self,
        device: &Device,
        render_target: &RenderTarget,
        world: &mut World,
        particles: Option<&ParticlePool>,
        alpha_mode: SurfaceAlphaMode,
    ) {
        let mut encoder = device
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mani-offscreen-encoder"),
            });
        self.encode_scene_passes(device, render_target, &mut encoder, world, particles, alpha_mode);
        device.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Runs only the post-processing pass from `render_target` to the surface swapchain.
    pub fn present_to_surface(
        &mut self,
        device: &Device,
        render_target: &RenderTarget,
        surface_target: &mut SurfaceTarget,
        world: &World,
    ) -> Result<(), GpuError> {
        self.sync_render_target_bindings(device, render_target);
        let frame = surface_target.acquire_frame(device)?;
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mani-present-encoder"),
            });
        self.encode_post_pass(
            device,
            render_target,
            &mut encoder,
            &view,
            world,
            surface_target.alpha_mode,
        );
        device.queue.submit(std::iter::once(encoder.finish()));
        frame.present();
        Ok(())
    }

    pub fn render_to_view(
        &mut self,
        device: &Device,
        render_target: &RenderTarget,
        output_view: &wgpu::TextureView,
        world: &mut World,
        particles: Option<&ParticlePool>,
        alpha_mode: SurfaceAlphaMode,
    ) {
        let mut encoder = device
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mani-frame-encoder"),
            });
        self.encode_to_view(
            device,
            render_target,
            &mut encoder,
            output_view,
            world,
            particles,
            alpha_mode,
        );
        device.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Encodes only the post-processing pass from `render_target` into a caller-owned command encoder.
    pub fn encode_post_to_view(
        &mut self,
        device: &Device,
        render_target: &RenderTarget,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
        world: &World,
        alpha_mode: SurfaceAlphaMode,
    ) {
        self.sync_render_target_bindings(device, render_target);
        self.encode_post_pass(device, render_target, encoder, output_view, world, alpha_mode);
    }

    /// Encodes the full 3D frame and post-processing into a caller-owned command encoder.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_to_view(
        &mut self,
        device: &Device,
        render_target: &RenderTarget,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
        world: &mut World,
        particles: Option<&ParticlePool>,
        alpha_mode: SurfaceAlphaMode,
    ) {
        self.encode_scene_passes(device, render_target, encoder, world, particles, alpha_mode);
        self.encode_post_pass(device, render_target, encoder, output_view, world, alpha_mode);
    }

    fn encode_scene_passes(
        &mut self,
        device: &Device,
        render_target: &RenderTarget,
        encoder: &mut wgpu::CommandEncoder,
        world: &mut World,
        particles: Option<&ParticlePool>,
        alpha_mode: SurfaceAlphaMode,
    ) {
        world.update_transforms();
        self.sync_render_target_bindings(device, render_target);

        let w = render_target.width_px.max(1);
        let h = render_target.height_px.max(1);
        let aspect = (w as f32) / (h as f32);
        let view_mat = world.camera.view_matrix();
        let proj_mat = world.camera.proj_matrix(aspect);
        let vp_mat = proj_mat * view_mat;
        let inv_vp = vp_mat.inverse();
        let frustum = Frustum::from_view_proj(vp_mat);

        let (near_z, far_z) = camera_near_far(&world.camera.projection);

        let light_dir = Vec3::from_array(world.sun.direction).normalize_or(Vec3::NEG_Y);
        let cascade_vps = compute_cascades(world, aspect);

        let mut packed_lights = Vec::new();
        for (_, lt) in world.lights.iter() {
            if lt.visible && packed_lights.len() < MAX_SCENE_LIGHTS {
                packed_lights.push(pack_light(lt));
            }
        }
        let light_count = packed_lights.len() as u32;
        if !packed_lights.is_empty() {
            device
                .queue
                .write_buffer(&self.lights_buffer, 0, bytemuck::cast_slice(&packed_lights));
        }

        let premul = if alpha_mode == SurfaceAlphaMode::Premultiplied {
            1.0
        } else {
            0.0
        };
        let sky_mode = if !world.sky.enabled {
            0.0
        } else if self.active_has_hdr_env() {
            2.0
        } else {
            1.0
        };
        let frame_u = FrameUniforms {
            view_proj: vp_mat.to_cols_array(),
            inv_view_proj: inv_vp.to_cols_array(),
            view: view_mat.to_cols_array(),
            light_view_proj: cascade_vps,
            cascade_splits: [
                world.shadow_splits[0],
                world.shadow_splits[1],
                world.shadow_splits[2],
                0.0,
            ],
            camera_pos: [world.camera.position.x, world.camera.position.y, world.camera.position.z, 1.0],
            light_dir: [light_dir.x, light_dir.y, light_dir.z, 0.0],
            light_color: [
                world.sun.color[0],
                world.sun.color[1],
                world.sun.color[2],
                world.sun.intensity,
            ],
            ambient_color: [
                world.sun.ambient_color[0],
                world.sun.ambient_color[1],
                world.sun.ambient_color[2],
                1.0,
            ],
            sky_zenith: [
                world.sky.zenith_color[0],
                world.sky.zenith_color[1],
                world.sky.zenith_color[2],
                world.sky.ibl_intensity,
            ],
            sky_horizon: [
                world.sky.horizon_color[0],
                world.sky.horizon_color[1],
                world.sky.horizon_color[2],
                world.sky.sun_disk_size,
            ],
            sky_ground: [
                world.sky.ground_color[0],
                world.sky.ground_color[1],
                world.sky.ground_color[2],
                sky_mode,
            ],
            flags: [
                premul,
                if self.shadows_enabled { 1.0 } else { 0.0 },
                light_count as f32,
                world.post.time_seconds,
            ],
            inv_viewport: [1.0 / (w as f32), 1.0 / (h as f32), w as f32, h as f32],
            cluster_params: [near_z, far_z, (far_z / near_z).ln(), 0.0],
            fog_color: [
                world.fog.color[0],
                world.fog.color[1],
                world.fog.color[2],
                world.fog.density.max(0.0),
            ],
            fog_params: [
                world.fog.start,
                world.fog.end,
                if !world.fog.enabled {
                    0.0
                } else if world.fog.exponential {
                    2.0
                } else {
                    1.0
                },
                0.0,
            ],
        };
        device
            .queue
            .write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&frame_u));

        let cull_u = ClusterCullUniforms {
            view: view_mat.to_cols_array(),
            inv_proj: proj_mat.inverse().to_cols_array(),
            params: [near_z, far_z, light_count as f32, (far_z / near_z).ln()],
            grid: [CLUSTER_X, CLUSTER_Y, CLUSTER_Z, MAX_LIGHTS_PER_CLUSTER],
        };
        device
            .queue
            .write_buffer(&self.light_cull_uniform_buf, 0, bytemuck::bytes_of(&cull_u));

        self.collect_instances(device, world, &frustum);

        // 1. Compute skinning + morph targets
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mani-skin-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.pipe_skin_morph);
            for (_, model) in self.models.iter_mut() {
                if !model.skin_dirty || model.vertex_count == 0 {
                    continue;
                }
                cpass.set_bind_group(0, &model.skin_bg, &[]);
                cpass.dispatch_workgroups(model.vertex_count.div_ceil(64), 1, 1);
                model.skin_dirty = false;
            }
        }

        // 2. Clustered light culling
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mani-light-cull-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.pipe_light_cull);
            cpass.set_bind_group(0, &self.light_cull_bg, &[]);
            cpass.dispatch_workgroups(
                CLUSTER_X.div_ceil(4),
                CLUSTER_Y.div_ceil(4),
                CLUSTER_Z.div_ceil(4),
            );
        }

        // 3. Cascaded shadow map passes
        if self.shadows_enabled
            && let Some(inst_buf) = self.instance_buffer.buffer()
        {
            for ci in 0..(SHADOW_CASCADE_COUNT as usize) {
                let su = ShadowCascadeUniforms {
                    light_view_proj: cascade_vps[ci],
                };
                device.queue.write_buffer(
                    &self.shadow_uniform_bufs[ci],
                    0,
                    bytemuck::bytes_of(&su),
                );
                let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("mani-shadow-pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.shadow_layer_views[ci],
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                spass.set_vertex_buffer(1, inst_buf.slice(..));
                for item in &self.draw_items {
                    let Some(model) = self.models.get(item.model_id) else {
                        continue;
                    };
                    if model.index_count == 0 || item.total_count == 0 {
                        continue;
                    }
                    spass.set_vertex_buffer(0, model.skinned_vertex_buffer.slice(..));
                    spass.set_index_buffer(model.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    for sm in &model.submeshes {
                        let Some(mat) = model.materials.get(sm.material_index as usize) else {
                            continue;
                        };
                        if !mat.cast_shadow || sm.index_count == 0 {
                            continue;
                        }
                        if mat.alpha_mode == AlphaMode::Mask {
                            spass.set_pipeline(&self.pipelines.pipe_shadow_mask);
                            spass.set_bind_group(0, &self.shadow_frame_bgs[ci], &[]);
                            spass.set_bind_group(1, &mat.bind_group, &[]);
                        } else {
                            spass.set_pipeline(&self.pipelines.pipe_shadow_opaque);
                            spass.set_bind_group(0, &self.shadow_frame_bgs[ci], &[]);
                        }
                        spass.draw_indexed(
                            sm.first_index..sm.first_index + sm.index_count,
                            0,
                            item.first_instance..item.first_instance + item.total_count,
                        );
                    }
                }
            }
        }

        // 4. Main HDR scene pass
        let (color_view, resolve_target) = if let Some(msaa_view) = &render_target.msaa_view {
            (msaa_view, Some(&render_target.color_view))
        } else {
            (&render_target.color_view, None)
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mani-main-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: f64::from(world.clear_color[0]),
                            g: f64::from(world.clear_color[1]),
                            b: f64::from(world.clear_color[2]),
                            a: f64::from(world.clear_color[3]),
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &render_target.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            if world.sky.enabled {
                pass.set_pipeline(&self.pipelines.pipe_skybox);
                pass.set_bind_group(0, self.active_frame_bg(), &[]);
                pass.draw(0..3, 0..1);
            }

            if let Some(inst_buf) = self.instance_buffer.buffer() {
                pass.set_vertex_buffer(1, inst_buf.slice(..));

                // Opaque and alpha-mask submeshes + MMD edges
                for item in &self.draw_items {
                    if item.visible_count == 0 {
                        continue;
                    }
                    let Some(model) = self.models.get(item.model_id) else {
                        continue;
                    };
                    if model.index_count == 0 {
                        continue;
                    }
                    pass.set_vertex_buffer(0, model.skinned_vertex_buffer.slice(..));
                    pass.set_index_buffer(model.index_buffer.slice(..), wgpu::IndexFormat::Uint32);

                    for sm in &model.submeshes {
                        if sm.index_count == 0 {
                            continue;
                        }
                        let Some(mat) = model.materials.get(sm.material_index as usize) else {
                            continue;
                        };
                        if mat.alpha_mode == AlphaMode::Blend {
                            continue;
                        }
                        let pipe = if let Some(cs) = mat.custom_shader {
                            self.custom_shaders
                                .get(cs as usize)
                                .and_then(Option::as_ref)
                                .map_or(&self.pipelines.pipe_pbr_opaque_cull, |s| &s.pipeline)
                        } else if mat.shading == ShadingModel::MmdToon {
                            if mat.double_sided {
                                &self.pipelines.pipe_mmd_opaque_double
                            } else {
                                &self.pipelines.pipe_mmd_opaque_cull
                            }
                        } else if mat.double_sided {
                            &self.pipelines.pipe_pbr_opaque_double
                        } else {
                            &self.pipelines.pipe_pbr_opaque_cull
                        };

                        pass.set_pipeline(pipe);
                        pass.set_bind_group(0, self.active_frame_bg(), &[]);
                        pass.set_bind_group(1, &mat.bind_group, &[]);
                        pass.draw_indexed(
                            sm.first_index..sm.first_index + sm.index_count,
                            0,
                            item.first_instance..item.first_instance + item.visible_count,
                        );

                        if mat.draw_edge {
                            let edge_pipe = if alpha_mode == SurfaceAlphaMode::Premultiplied {
                                &self.pipelines.pipe_mmd_edge_premul
                            } else {
                                &self.pipelines.pipe_mmd_edge_straight
                            };
                            pass.set_pipeline(edge_pipe);
                            pass.set_bind_group(0, self.active_frame_bg(), &[]);
                            pass.set_bind_group(1, &mat.bind_group, &[]);
                            pass.draw_indexed(
                                sm.first_index..sm.first_index + sm.index_count,
                                0,
                                item.first_instance..item.first_instance + item.visible_count,
                            );
                        }
                    }
                }

                // Back-to-front sorted transparent draws
                for td in &self.transparent_draws {
                    let Some(model) = self.models.get(td.model_id) else {
                        continue;
                    };
                    let Some(sm) = model.submeshes.get(td.submesh_index as usize) else {
                        continue;
                    };
                    let Some(mat) = model.materials.get(sm.material_index as usize) else {
                        continue;
                    };
                    let pipe = if let Some(cs) = mat.custom_shader {
                        self.custom_shaders
                            .get(cs as usize)
                            .and_then(Option::as_ref)
                            .map_or(&self.pipelines.pipe_pbr_blend_straight, |s| &s.pipeline)
                    } else if mat.shading == ShadingModel::MmdToon {
                        if alpha_mode == SurfaceAlphaMode::Premultiplied {
                            &self.pipelines.pipe_mmd_blend_premul
                        } else {
                            &self.pipelines.pipe_mmd_blend_straight
                        }
                    } else if alpha_mode == SurfaceAlphaMode::Premultiplied {
                        &self.pipelines.pipe_pbr_blend_premul
                    } else {
                        &self.pipelines.pipe_pbr_blend_straight
                    };
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, self.active_frame_bg(), &[]);
                    pass.set_bind_group(1, &mat.bind_group, &[]);
                    pass.set_vertex_buffer(0, model.skinned_vertex_buffer.slice(..));
                    pass.set_index_buffer(model.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(
                        sm.first_index..sm.first_index + sm.index_count,
                        0,
                        td.first_instance..td.first_instance + td.instance_count,
                    );
                }
            }

            // Particles
            if let Some(pool) = particles {
                let mut all_particles = Vec::new();
                let mut ranges = Vec::new();
                for (_, sys) in pool.iter() {
                    if !sys.visible || sys.count() == 0 {
                        continue;
                    }
                    let start = all_particles.len() as u32;
                    all_particles.extend_from_slice(sys.slice());
                    ranges.push((start, sys.count(), sys.additive));
                }
                if !all_particles.is_empty() {
                    self.particle_buffer.upload(device, &all_particles);
                    if let Some(pbuf) = self.particle_buffer.buffer() {
                        pass.set_bind_group(0, self.active_frame_bg(), &[]);
                        pass.set_vertex_buffer(0, pbuf.slice(..));
                        for (start, count, additive) in ranges {
                            let pipe = if additive {
                                &self.pipelines.pipe_particle_additive
                            } else {
                                &self.pipelines.pipe_particle_alpha
                            };
                            pass.set_pipeline(pipe);
                            pass.draw(0..6, start..start + count);
                        }
                    }
                }
            }
        }

        // 5. Dual Kawase blur / bloom passes
        let has_bloom = world.post.bloom_intensity > 1e-4;
        let has_blur = world.post.dof_strength > 1e-4;
        if has_bloom {
            self.run_blur_pass(
                device,
                encoder,
                0,
                &render_target.color_view,
                &self.bloom_half.view,
                w,
                h,
                2.0,
                world.post.bloom_threshold,
                premul,
            );
            self.run_blur_pass(
                device,
                encoder,
                1,
                &self.bloom_half.view,
                &self.bloom_quarter.view,
                self.bloom_half.width_px,
                self.bloom_half.height_px,
                0.0,
                0.0,
                premul,
            );
            self.run_blur_pass(
                device,
                encoder,
                2,
                &self.bloom_quarter.view,
                &self.bloom_half.view,
                self.bloom_quarter.width_px,
                self.bloom_quarter.height_px,
                1.0,
                0.0,
                premul,
            );
        }
        if has_blur {
            self.run_blur_pass(
                device,
                encoder,
                3,
                &render_target.color_view,
                &self.blur_half.view,
                w,
                h,
                0.0,
                0.0,
                premul,
            );
            self.run_blur_pass(
                device,
                encoder,
                4,
                &self.blur_half.view,
                &self.blur_quarter.view,
                self.blur_half.width_px,
                self.blur_half.height_px,
                0.0,
                0.0,
                premul,
            );
            self.run_blur_pass(
                device,
                encoder,
                5,
                &self.blur_quarter.view,
                &self.blur_half.view,
                self.blur_quarter.width_px,
                self.blur_quarter.height_px,
                1.0,
                0.0,
                premul,
            );
        }
    }

    fn encode_post_pass(
        &self,
        device: &Device,
        render_target: &RenderTarget,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
        world: &World,
        alpha_mode: SurfaceAlphaMode,
    ) {
        let w = render_target.width_px.max(1);
        let h = render_target.height_px.max(1);
        let (near_z, far_z) = camera_near_far(&world.camera.projection);
        let premul = if alpha_mode == SurfaceAlphaMode::Premultiplied {
            1.0
        } else {
            0.0
        };
        let has_bloom = world.post.bloom_intensity > 1e-4;
        let has_blur = world.post.dof_strength > 1e-4;

        let post_u = PostUniforms {
            params: [
                world.post.bloom_threshold,
                world.post.bloom_intensity,
                world.post.exposure,
                premul,
            ],
            texel_size: [1.0 / (w as f32), 1.0 / (h as f32), near_z, far_z],
            tint_sat: [
                world.post.tint[0],
                world.post.tint[1],
                world.post.tint[2],
                world.post.saturation,
            ],
            grade_vig: [
                world.post.contrast,
                world.post.vignette_strength,
                world.post.vignette_softness,
                if has_blur { 1.0 } else { 0.0 },
            ],
            dof_params: [
                world.post.dof_focus,
                world.post.dof_range,
                world.post.dof_strength,
                world.post.time_seconds,
            ],
            mme_params: [
                world.post.ssao_strength,
                world.post.ssao_radius,
                world.post.chromatic_aberration,
                world.post.glitch,
            ],
            extra_params: [
                world.post.grain,
                f32::from(world.post.tone_mapper as u8),
                if has_bloom { 1.0 } else { 0.0 },
                0.0,
            ],
            custom_params: world.post.custom_params,
        };
        device
            .queue
            .write_buffer(&self.post_uniform_buf, 0, bytemuck::bytes_of(&post_u));

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mani-post-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        let post_pipe = world
            .post
            .custom_shader
            .and_then(|id| self.custom_post_shaders.get(id as usize).and_then(Option::as_ref))
            .map_or(&self.pipelines.pipe_post, |s| &s.pipeline);
        pass.set_pipeline(post_pipe);
        pass.set_bind_group(0, &self.post_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_blur_pass(
        &self,
        device: &Device,
        encoder: &mut wgpu::CommandEncoder,
        slot: usize,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        src_w: u32,
        src_h: u32,
        mode: f32,
        threshold: f32,
        premul: f32,
    ) {
        let u = BlurUniforms {
            texel_size: [1.0 / (src_w.max(1) as f32), 1.0 / (src_h.max(1) as f32), 1.5, mode],
            bloom_params: [threshold, premul, 0.0, 0.0],
        };
        device
            .queue
            .write_buffer(&self.blur_uniform_bufs[slot], 0, bytemuck::bytes_of(&u));

        let bg = device.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani-blur-bg"),
            layout: &self.blur_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.blur_uniform_bufs[slot].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.clamp_sampler),
                },
            ],
        });

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mani-blur-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(&self.pipelines.pipe_blur);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }

    fn sync_render_target_bindings(&mut self, device: &Device, rt: &RenderTarget) {
        if self.blur_generation != rt.generation {
            let half_w = (rt.width_px / 2).max(1);
            let half_h = (rt.height_px / 2).max(1);
            let quarter_w = (half_w / 2).max(1);
            let quarter_h = (half_h / 2).max(1);
            self.blur_half = BlurTarget::new(&device.device, half_w, half_h);
            self.blur_quarter = BlurTarget::new(&device.device, quarter_w, quarter_h);
            self.bloom_half = BlurTarget::new(&device.device, half_w, half_h);
            self.bloom_quarter = BlurTarget::new(&device.device, quarter_w, quarter_h);
            self.blur_generation = rt.generation;
        }
        if self.post_bg_generation != rt.generation {
            self.post_bg = create_post_bg(
                &device.device,
                &self.post_bgl,
                &self.post_uniform_buf,
                &rt.color_view,
                &self.clamp_sampler,
                &self.blur_half.view,
                &rt.depth_view,
                &self.bloom_half.view,
            );
            self.post_bg_generation = rt.generation;
        }
    }

    fn collect_instances(&mut self, device: &Device, world: &World, frustum: &Frustum) {
        self.pending_instances.clear();
        self.instance_scratch.clear();
        self.draw_items.clear();
        self.transparent_draws.clear();

        for (_, node) in world.nodes.iter() {
            if !node.world_visible || !node.model.is_valid() {
                continue;
            }
            let Some(model) = self.models.get(node.model) else {
                continue;
            };
            let center = node
                .world_matrix
                .transform_point3(Vec3::from_array(model.bounds.center()));
            let max_scale = node
                .transform
                .scale
                .x
                .abs()
                .max(node.transform.scale.y.abs())
                .max(node.transform.scale.z.abs());
            let radius = model.bounds.radius() * max_scale;
            let culled = world.frustum_culling
                && node.cull_enabled
                && radius > 0.0
                && !frustum.intersects_sphere(center, radius);

            self.pending_instances.push(PendingInstance {
                model_id: node.model,
                culled,
                gpu: GpuInstance {
                    model: node.world_matrix.to_cols_array(),
                    color_tint: node.color_tint,
                    emissive_add: node.emissive_add,
                },
                world_center: center,
            });
        }

        self.pending_instances.sort_by_key(|p| {
            (p.model_id.index(), p.model_id.generation(), p.culled)
        });

        let cam_pos = world.camera.position;
        let mut i = 0;
        while i < self.pending_instances.len() {
            let model_id = self.pending_instances[i].model_id;
            let group_start = i;
            let first_instance = self.instance_scratch.len() as u32;
            let mut visible_count = 0u32;
            let mut total_count = 0u32;

            while i < self.pending_instances.len() && self.pending_instances[i].model_id == model_id
            {
                let inst = self.pending_instances[i];
                self.instance_scratch.push(inst.gpu);
                if !inst.culled {
                    visible_count += 1;
                }
                total_count += 1;
                i += 1;
            }

            self.draw_items.push(DrawItem {
                model_id,
                first_instance,
                visible_count,
                total_count,
            });

            if visible_count > 0
                && let Some(model) = self.models.get(model_id)
            {
                for (si, sm) in model.submeshes.iter().enumerate() {
                    if let Some(mat) = model.materials.get(sm.material_index as usize)
                        && mat.alpha_mode == AlphaMode::Blend
                        && sm.index_count > 0
                    {
                        for vi in 0..visible_count {
                            let inst = self.pending_instances[group_start + (vi as usize)];
                            self.transparent_draws.push(TransparentDraw {
                                model_id,
                                submesh_index: si as u32,
                                first_instance: first_instance + vi,
                                instance_count: 1,
                                sort_dist_sq: inst.world_center.distance_squared(cam_pos),
                            });
                        }
                    }
                }
            }
        }

        self.transparent_draws.sort_by(|a, b| {
            b.sort_dist_sq
                .partial_cmp(&a.sort_dist_sq)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        if !self.instance_scratch.is_empty() {
            self.instance_buffer.upload(device, &self.instance_scratch);
        }
    }
}

fn create_frame_bgl(dev: &wgpu::Device) -> wgpu::BindGroupLayout {
    dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani-frame-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::Cube,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::Cube,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::Cube,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

fn create_shadow_frame_bgl(dev: &wgpu::Device) -> wgpu::BindGroupLayout {
    dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani-shadow-frame-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    })
}

fn create_blur_bgl(dev: &wgpu::Device) -> wgpu::BindGroupLayout {
    dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani-blur-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

fn create_post_bgl(dev: &wgpu::Device, multisampled_depth: bool) -> wgpu::BindGroupLayout {
    dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani-post-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: multisampled_depth,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn create_post_bg(
    dev: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    scene_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    blur_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    bloom_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani-post-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(scene_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(blur_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(bloom_view),
            },
        ],
    })
}

fn create_material_bgl(dev: &wgpu::Device) -> wgpu::BindGroupLayout {
    let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani-mat-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            tex_entry(1),
            tex_entry(2),
            tex_entry(3),
            tex_entry(4),
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

fn create_skin_bgl(dev: &wgpu::Device) -> wgpu::BindGroupLayout {
    let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani-skin-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            storage(1, true),
            storage(2, true),
            storage(3, true),
            storage(4, true),
            storage(5, true),
            storage(6, false),
            storage(7, true),
        ],
    })
}

fn create_light_cull_bgl(dev: &wgpu::Device) -> wgpu::BindGroupLayout {
    let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani-lc-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            storage(1, true),
            storage(2, false),
            storage(3, false),
        ],
    })
}

fn camera_near_far(projection: &Projection) -> (f32, f32) {
    match *projection {
        Projection::Perspective { near, far, .. } => (near.max(0.001), far.max(near + 0.1)),
        Projection::Orthographic { near, far, .. } => (near.abs().max(0.001), far.abs().max(1.0)),
    }
}

/// Computes texel-snapped directional shadow cascade view-projection matrices from camera frustum sub-slices.
pub fn compute_cascades(world: &World, aspect: f32) -> [[f32; 16]; SHADOW_CASCADE_COUNT as usize] {
    let dir = Vec3::from_array(world.sun.direction).normalize_or(Vec3::NEG_Y);
    let up = if dir.y.abs() > 0.95 { Vec3::Z } else { Vec3::Y };

    let view_mat = world.camera.view_matrix();
    let safe_aspect = aspect.max(0.01);
    const NDC_CORNERS: [Vec4; 8] = [
        Vec4::new(-1.0, -1.0, 0.0, 1.0),
        Vec4::new(1.0, -1.0, 0.0, 1.0),
        Vec4::new(1.0, 1.0, 0.0, 1.0),
        Vec4::new(-1.0, 1.0, 0.0, 1.0),
        Vec4::new(-1.0, -1.0, 1.0, 1.0),
        Vec4::new(1.0, -1.0, 1.0, 1.0),
        Vec4::new(1.0, 1.0, 1.0, 1.0),
        Vec4::new(-1.0, 1.0, 1.0, 1.0),
    ];

    let (near_z, _) = camera_near_far(&world.camera.projection);
    let mut out = [Mat4::IDENTITY.to_cols_array(); SHADOW_CASCADE_COUNT as usize];
    let mut split_near = near_z.max(0.05);

    for (ci, slot) in out.iter_mut().enumerate() {
        let split_far = world.shadow_splits[ci].max(split_near + 0.5);
        let sub_proj = match world.camera.projection {
            Projection::Perspective { fov_y_rad, .. } => {
                Mat4::perspective_rh(fov_y_rad, safe_aspect, split_near, split_far)
            }
            Projection::Orthographic { half_height, .. } => {
                let hw = half_height * safe_aspect;
                Mat4::orthographic_rh(-hw, hw, -half_height, half_height, split_near, split_far)
            }
        };
        let inv_vp = (sub_proj * view_mat).inverse();

        let mut corners = [Vec3::ZERO; 8];
        let mut center = Vec3::ZERO;
        for (i, nc) in NDC_CORNERS.iter().enumerate() {
            let h = inv_vp * *nc;
            let p = h.truncate() / h.w;
            corners[i] = p;
            center += p;
        }
        center *= 1.0 / 8.0;

        let mut radius = 1.0f32;
        for p in &corners {
            radius = radius.max(p.distance(center));
        }
        radius = (radius * 4.0).ceil() * 0.25;

        let pull_back = radius * 2.0 + 20.0;
        let eye = center - dir * pull_back;
        let light_view = Mat4::look_at_rh(eye, center, up);

        // Snap cascade origin to the shadow texel grid to prevent shimmering on camera movement.
        let texel_world = (radius * 2.0) / (SHADOW_MAP_SIZE as f32);
        let origin_ls = light_view.transform_point3(Vec3::ZERO);
        let snap_x = (origin_ls.x / texel_world).round() * texel_world - origin_ls.x;
        let snap_y = (origin_ls.y / texel_world).round() * texel_world - origin_ls.y;
        let snap_mat = Mat4::from_translation(Vec3::new(snap_x, snap_y, 0.0));

        let light_proj =
            Mat4::orthographic_rh(-radius, radius, -radius, radius, 0.5, pull_back + radius * 2.0);
        *slot = (light_proj * snap_mat * light_view).to_cols_array();
        split_near = split_far;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_cascades_produces_finite_matrices_for_persp_ortho_and_vertical_sun() {
        let mut world = World::new();
        world.camera.set_orbit(Vec3::new(0.0, 1.0, 0.0), 5.0, 0.4, 0.3);

        for mat in compute_cascades(&world, 16.0 / 9.0) {
            assert!(mat.iter().all(|v| v.is_finite()));
        }

        world.sun.direction = [0.0, -1.0, 0.0];
        for mat in compute_cascades(&world, 16.0 / 9.0) {
            assert!(mat.iter().all(|v| v.is_finite()));
        }

        world.camera.projection = Projection::Orthographic {
            half_height: 8.0,
            near: 0.1,
            far: 200.0,
        };
        for mat in compute_cascades(&world, 16.0 / 9.0) {
            assert!(mat.iter().all(|v| v.is_finite()));
        }
    }
}
