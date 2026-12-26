use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use mani_core::LinearColor;
use mani_gpu::{GpuContext, SamplerKey, align_up};
use mani_shader::ShaderRegistry;

use crate::error::RenderError;
use crate::shaders::BuiltinShaders;

const CUBEMAP_FACES: u32 = 6;
const IBL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Parameters for baking a procedural sky into an [`IblEnv`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyBakeParams {
    pub zenith_color: LinearColor,
    pub horizon_color: LinearColor,
    pub ground_color: LinearColor,
    pub sun_direction: Vec3,
    pub sun_color: LinearColor,
    pub env_size: u32,
    pub irradiance_size: u32,
    pub prefilter_size: u32,
    pub brdf_lut_size: u32,
}

impl Default for SkyBakeParams {
    fn default() -> Self {
        Self {
            zenith_color: LinearColor::rgb(0.12, 0.30, 0.65),
            horizon_color: LinearColor::rgb(0.55, 0.72, 0.88),
            ground_color: LinearColor::rgb(0.14, 0.12, 0.10),
            sun_direction: Vec3::new(0.4, 0.85, 0.35).normalize(),
            sun_color: LinearColor::rgb(1.0, 0.95, 0.86),
            env_size: 256,
            irradiance_size: 32,
            prefilter_size: 128,
            brdf_lut_size: 128,
        }
    }
}

/// Baked image-based lighting textures ready to bind in PBR and skybox passes.
#[derive(Debug)]
pub struct IblEnv {
    _env_tex: wgpu::Texture,
    env_view: wgpu::TextureView,
    _irradiance_tex: wgpu::Texture,
    irradiance_view: wgpu::TextureView,
    _prefilter_tex: wgpu::Texture,
    prefilter_view: wgpu::TextureView,
    _brdf_lut_tex: wgpu::Texture,
    brdf_lut_view: wgpu::TextureView,
    prefilter_mip_count: u32,
}

impl IblEnv {
    #[inline]
    pub fn env_view(&self) -> &wgpu::TextureView {
        &self.env_view
    }

    #[inline]
    pub fn irradiance_view(&self) -> &wgpu::TextureView {
        &self.irradiance_view
    }

    #[inline]
    pub fn prefilter_view(&self) -> &wgpu::TextureView {
        &self.prefilter_view
    }

    #[inline]
    pub fn brdf_lut_view(&self) -> &wgpu::TextureView {
        &self.brdf_lut_view
    }

    #[inline]
    pub const fn prefilter_mip_count(&self) -> u32 {
        self.prefilter_mip_count
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SkyBakeUniforms {
    zenith_color: [f32; 4],
    horizon_color: [f32; 4],
    ground_color: [f32; 4],
    sun_dir_face: [f32; 4],
    sun_color_roughness: [f32; 4],
}

const _: () = assert!(size_of::<SkyBakeUniforms>() == 80);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FaceUniforms {
    face: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    roughness: f32,
    _pad3: f32,
    _pad4: f32,
    _pad5: f32,
}

const _: () = assert!(size_of::<FaceUniforms>() == 32);

/// Reusable IBL baker that holds only baking pipelines and layouts (zero duplicated textures).
///
/// Bakes environment cubemap, diffuse irradiance, specular prefilter mips, and BRDF LUT
/// in a single `CommandEncoder` and a single `queue.submit()`.
#[derive(Debug)]
pub struct IblBaker {
    sky_bgl: wgpu::BindGroupLayout,
    convolve_bgl: wgpu::BindGroupLayout,
    sky_pipeline: wgpu::RenderPipeline,
    irradiance_pipeline: wgpu::RenderPipeline,
    prefilter_pipeline: wgpu::RenderPipeline,
    brdf_lut_pipeline: wgpu::RenderPipeline,
}

impl IblBaker {
    pub fn new(
        ctx: &GpuContext,
        registry: &ShaderRegistry,
        shaders: &BuiltinShaders,
    ) -> Result<Self, RenderError> {
        let device = ctx.device();
        let sky_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_ibl_sky_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(
                        u64::try_from(size_of::<SkyBakeUniforms>()).unwrap_or(80),
                    ),
                },
                count: None,
            }],
        });

        let convolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_ibl_convolve_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(
                            u64::try_from(size_of::<FaceUniforms>()).unwrap_or(32),
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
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
        });

        let (sky_mod, _) = registry.create_wgpu_module(device, shaders.ibl_sky, &[])?;
        let (irr_mod, _) = registry.create_wgpu_module(device, shaders.ibl_irradiance, &[])?;
        let (pre_mod, _) = registry.create_wgpu_module(device, shaders.ibl_prefilter, &[])?;
        let (lut_mod, _) = registry.create_wgpu_module(device, shaders.ibl_brdf_lut, &[])?;

        let sky_pipeline = build_fullscreen_bake_pipeline(
            device,
            "mani_ibl_sky_pipeline",
            &[&sky_bgl],
            &sky_mod,
            "fs_sky_face",
            IBL_FORMAT,
        );
        let irradiance_pipeline = build_fullscreen_bake_pipeline(
            device,
            "mani_ibl_irradiance_pipeline",
            &[&convolve_bgl],
            &irr_mod,
            "fs_irradiance_face",
            IBL_FORMAT,
        );
        let prefilter_pipeline = build_fullscreen_bake_pipeline(
            device,
            "mani_ibl_prefilter_pipeline",
            &[&convolve_bgl],
            &pre_mod,
            "fs_prefilter_face",
            IBL_FORMAT,
        );
        let brdf_lut_pipeline = build_fullscreen_bake_pipeline(
            device,
            "mani_ibl_brdf_lut_pipeline",
            &[],
            &lut_mod,
            "fs_brdf_lut",
            wgpu::TextureFormat::Rg16Float,
        );

        Ok(Self {
            sky_bgl,
            convolve_bgl,
            sky_pipeline,
            irradiance_pipeline,
            prefilter_pipeline,
            brdf_lut_pipeline,
        })
    }

    /// Bakes environment, irradiance, prefilter mips, and BRDF LUT in one command submission.
    pub fn bake_procedural_sky(
        &self,
        ctx: &GpuContext,
        params: &SkyBakeParams,
    ) -> Result<IblEnv, RenderError> {
        if params.env_size == 0
            || params.irradiance_size == 0
            || params.prefilter_size == 0
            || params.brdf_lut_size == 0
        {
            return Err(RenderError::IblBake("IBL texture sizes must be non-zero"));
        }

        let device = ctx.device();
        let align = u64::from(ctx.limits().min_uniform_buffer_offset_alignment).max(256);
        let prefilter_mip_count = (params.prefilter_size.ilog2() + 1).min(5);

        let env_tex = create_cube_texture(device, "mani_ibl_env", params.env_size, 1);
        let env_view = env_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let irradiance_tex =
            create_cube_texture(device, "mani_ibl_irradiance", params.irradiance_size, 1);
        let irradiance_view = irradiance_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let prefilter_tex = create_cube_texture(
            device,
            "mani_ibl_prefilter",
            params.prefilter_size,
            prefilter_mip_count,
        );
        let prefilter_view = prefilter_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let brdf_lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani_ibl_brdf_lut"),
            size: wgpu::Extent3d {
                width: params.brdf_lut_size,
                height: params.brdf_lut_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let brdf_lut_view = brdf_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let sky_stride = align_up(
            u64::try_from(size_of::<SkyBakeUniforms>()).unwrap_or(80),
            align,
        );
        let sky_buf = upload_sky_uniforms(ctx, params, sky_stride);
        let sky_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani_ibl_sky_bg"),
            layout: &self.sky_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &sky_buf,
                    offset: 0,
                    size: std::num::NonZeroU64::new(
                        u64::try_from(size_of::<SkyBakeUniforms>()).unwrap_or(80),
                    ),
                }),
            }],
        });

        let face_stride = align_up(
            u64::try_from(size_of::<FaceUniforms>()).unwrap_or(32),
            align,
        );
        let face_buf = upload_convolve_uniforms(ctx, prefilter_mip_count, face_stride);
        let sampler = ctx.sampler(SamplerKey::LINEAR_CLAMP);
        let convolve_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani_ibl_convolve_bg"),
            layout: &self.convolve_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &face_buf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(
                            u64::try_from(size_of::<FaceUniforms>()).unwrap_or(32),
                        ),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&env_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mani_ibl_bake_encoder"),
        });

        for face in 0..CUBEMAP_FACES {
            let face_view = create_face_view(&env_tex, face, 0);
            let offset = u32::try_from(u64::from(face) * sky_stride).unwrap_or(0);
            encode_fullscreen_pass(
                &mut encoder,
                &face_view,
                &self.sky_pipeline,
                Some((&sky_bg, offset)),
            );
        }

        for face in 0..CUBEMAP_FACES {
            let face_view = create_face_view(&irradiance_tex, face, 0);
            let offset = u32::try_from(u64::from(face) * face_stride).unwrap_or(0);
            encode_fullscreen_pass(
                &mut encoder,
                &face_view,
                &self.irradiance_pipeline,
                Some((&convolve_bg, offset)),
            );
        }

        for mip in 0..prefilter_mip_count {
            for face in 0..CUBEMAP_FACES {
                let face_view = create_face_view(&prefilter_tex, face, mip);
                let slot = u64::from(CUBEMAP_FACES + mip * CUBEMAP_FACES + face);
                let offset = u32::try_from(slot * face_stride).unwrap_or(0);
                encode_fullscreen_pass(
                    &mut encoder,
                    &face_view,
                    &self.prefilter_pipeline,
                    Some((&convolve_bg, offset)),
                );
            }
        }

        encode_fullscreen_pass(&mut encoder, &brdf_lut_view, &self.brdf_lut_pipeline, None);
        ctx.queue().submit(std::iter::once(encoder.finish()));

        Ok(IblEnv {
            _env_tex: env_tex,
            env_view,
            _irradiance_tex: irradiance_tex,
            irradiance_view,
            _prefilter_tex: prefilter_tex,
            prefilter_view,
            _brdf_lut_tex: brdf_lut_tex,
            brdf_lut_view,
            prefilter_mip_count,
        })
    }
}

fn create_cube_texture(
    device: &wgpu::Device,
    label: &'static str,
    size: u32,
    mip_level_count: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: CUBEMAP_FACES,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: IBL_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn create_face_view(texture: &wgpu::Texture, face: u32, mip: u32) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_mip_level: mip,
        mip_level_count: Some(1),
        base_array_layer: face,
        array_layer_count: Some(1),
        ..Default::default()
    })
}

fn upload_sky_uniforms(ctx: &GpuContext, params: &SkyBakeParams, stride: u64) -> wgpu::Buffer {
    let total_bytes = stride * u64::from(CUBEMAP_FACES);
    let mut staging = vec![0u8; usize::try_from(total_bytes).unwrap_or(2048)];
    let sun_dir = if params.sun_direction.length_squared() > 1e-8 {
        params.sun_direction.normalize()
    } else {
        Vec3::Y
    };

    for face in 0..CUBEMAP_FACES {
        let u = SkyBakeUniforms {
            zenith_color: params.zenith_color.to_array(),
            horizon_color: params.horizon_color.to_array(),
            ground_color: params.ground_color.to_array(),
            sun_dir_face: [sun_dir.x, sun_dir.y, sun_dir.z, face as f32],
            sun_color_roughness: params.sun_color.to_array(),
        };
        let start = usize::try_from(u64::from(face) * stride).unwrap_or(0);
        let bytes = bytemuck::bytes_of(&u);
        staging[start..start + bytes.len()].copy_from_slice(bytes);
    }

    let buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("mani_ibl_sky_uniforms"),
        size: total_bytes,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue().write_buffer(&buffer, 0, &staging);
    buffer
}

fn upload_convolve_uniforms(
    ctx: &GpuContext,
    prefilter_mip_count: u32,
    stride: u64,
) -> wgpu::Buffer {
    let total_slots = u64::from(CUBEMAP_FACES * (1 + prefilter_mip_count));
    let total_bytes = stride * total_slots;
    let mut staging = vec![0u8; usize::try_from(total_bytes).unwrap_or(8192)];

    for face in 0..CUBEMAP_FACES {
        let u = FaceUniforms {
            face,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            roughness: 0.0,
            _pad3: 0.0,
            _pad4: 0.0,
            _pad5: 0.0,
        };
        let start = usize::try_from(u64::from(face) * stride).unwrap_or(0);
        let bytes = bytemuck::bytes_of(&u);
        staging[start..start + bytes.len()].copy_from_slice(bytes);
    }

    let denom = prefilter_mip_count.saturating_sub(1).max(1) as f32;
    for mip in 0..prefilter_mip_count {
        let roughness = (mip as f32) / denom;
        for face in 0..CUBEMAP_FACES {
            let u = FaceUniforms {
                face,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
                roughness,
                _pad3: 0.0,
                _pad4: 0.0,
                _pad5: 0.0,
            };
            let slot = u64::from(CUBEMAP_FACES + mip * CUBEMAP_FACES + face);
            let start = usize::try_from(slot * stride).unwrap_or(0);
            let bytes = bytemuck::bytes_of(&u);
            staging[start..start + bytes.len()].copy_from_slice(bytes);
        }
    }

    let buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("mani_ibl_convolve_uniforms"),
        size: total_bytes,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue().write_buffer(&buffer, 0, &staging);
    buffer
}

fn build_fullscreen_bake_pipeline(
    device: &wgpu::Device,
    label: &'static str,
    layouts: &[&wgpu::BindGroupLayout],
    module: &wgpu::ShaderModule,
    fs_entry: &'static str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: layouts,
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_fullscreen"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn encode_fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: Option<(&wgpu::BindGroup, u32)>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("mani_ibl_bake_pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    pass.set_pipeline(pipeline);
    if let Some((bg, offset)) = bind_group {
        pass.set_bind_group(0, bg, &[offset]);
    }
    pass.draw(0..3, 0..1);
}
