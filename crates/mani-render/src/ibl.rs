use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use image::ImageDecoder as _;
use mani_core::LinearColor;
use mani_gpu::{GpuContext, SamplerKey, align_up};
use mani_shader::ShaderRegistry;

use crate::error::RenderError;
use crate::shaders::BuiltinShaders;

const CUBEMAP_FACES: u32 = 6;
const IBL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEFAULT_EQUIRECT_ENV_SIZE: u32 = 256;
const DEFAULT_EQUIRECT_IRRADIANCE_SIZE: u32 = 32;
const DEFAULT_EQUIRECT_PREFILTER_SIZE: u32 = 128;
const DEFAULT_EQUIRECT_BRDF_LUT_SIZE: u32 = 128;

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

#[derive(Debug)]
struct SharedBrdfLut {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    size: u32,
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
    brdf_lut: Arc<SharedBrdfLut>,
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
        &self.brdf_lut.view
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

const DEFAULT_PREFILTER_MIP_COUNT: u32 = 5;

/// Reusable IBL baker that caches baking pipelines, constant convolution uniforms,
/// and a shared BRDF LUT across all baked environments.
#[derive(Debug)]
pub struct IblBaker {
    sky_bgl: wgpu::BindGroupLayout,
    equirect_bgl: wgpu::BindGroupLayout,
    convolve_bgl: wgpu::BindGroupLayout,
    sky_pipeline: wgpu::RenderPipeline,
    equirect_pipeline: wgpu::RenderPipeline,
    irradiance_pipeline: wgpu::RenderPipeline,
    prefilter_pipeline: wgpu::RenderPipeline,
    brdf_lut_pipeline: wgpu::RenderPipeline,
    cached_face_buf: wgpu::Buffer,
    cached_face_stride: u64,
    cached_brdf_lut: Arc<SharedBrdfLut>,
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

        let equirect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_ibl_equirect_bgl"),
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

        let sky_mod = registry.get_or_create_wgpu_module(device, shaders.ibl_sky, &[])?;
        let equirect_mod = registry.get_or_create_wgpu_module(device, shaders.ibl_equirect, &[])?;
        let irr_mod = registry.get_or_create_wgpu_module(device, shaders.ibl_irradiance, &[])?;
        let pre_mod = registry.get_or_create_wgpu_module(device, shaders.ibl_prefilter, &[])?;
        let lut_mod = registry.get_or_create_wgpu_module(device, shaders.ibl_brdf_lut, &[])?;

        let sky_pipeline = build_fullscreen_bake_pipeline(
            device,
            "mani_ibl_sky_pipeline",
            &[&sky_bgl],
            &sky_mod,
            "fs_sky_face",
            IBL_FORMAT,
        );
        let equirect_pipeline = build_fullscreen_bake_pipeline(
            device,
            "mani_ibl_equirect_pipeline",
            &[&equirect_bgl],
            &equirect_mod,
            "fs_equirect_face",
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

        let align = u64::from(ctx.limits().min_uniform_buffer_offset_alignment).max(256);
        let cached_face_stride = align_up(
            u64::try_from(size_of::<FaceUniforms>()).unwrap_or(32),
            align,
        );
        let cached_face_buf =
            upload_convolve_uniforms(ctx, DEFAULT_PREFILTER_MIP_COUNT, cached_face_stride);
        let cached_brdf_lut = Arc::new(bake_brdf_lut(
            ctx,
            &brdf_lut_pipeline,
            DEFAULT_EQUIRECT_BRDF_LUT_SIZE,
        ));

        Ok(Self {
            sky_bgl,
            equirect_bgl,
            convolve_bgl,
            sky_pipeline,
            equirect_pipeline,
            irradiance_pipeline,
            prefilter_pipeline,
            brdf_lut_pipeline,
            cached_face_buf,
            cached_face_stride,
            cached_brdf_lut,
        })
    }

    /// Loads a Radiance `.hdr` equirectangular file and bakes a full [`IblEnv`] in one submission.
    pub fn load_equirect_hdr(
        &self,
        ctx: &GpuContext,
        path: impl AsRef<Path>,
    ) -> Result<IblEnv, RenderError> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|err| RenderError::IblLoad(format!("failed to read HDR file: {err}")))?;
        self.load_equirect_bytes(ctx, &bytes)
    }

    /// Decodes Radiance `.hdr` bytes, uploads an equirectangular `Rgba16Float` texture,
    /// and bakes cubemap, irradiance, prefilter mips, and BRDF LUT in one command submission.
    pub fn load_equirect_bytes(
        &self,
        ctx: &GpuContext,
        bytes: &[u8],
    ) -> Result<IblEnv, RenderError> {
        let (width, height, rgba16f) = decode_hdr_to_rgba16f(bytes)?;

        let device = ctx.device();
        let equirect_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani_ibl_equirect_src"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IBL_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let bytes_per_row = width
            .checked_mul(8)
            .ok_or(RenderError::IblBake("equirectangular row size overflow"))?;
        ctx.queue().write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &equirect_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&rgba16f),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let equirect_view = equirect_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let face_stride = self.cached_face_stride;
        let face_buf = &self.cached_face_buf;
        let sampler = ctx.sampler(SamplerKey::LINEAR_CLAMP);
        let equirect_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani_ibl_equirect_bg"),
            layout: &self.equirect_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: face_buf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(
                            u64::try_from(size_of::<FaceUniforms>()).unwrap_or(32),
                        ),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&equirect_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        self.bake_ibl_from_env_pass(
            ctx,
            DEFAULT_EQUIRECT_ENV_SIZE,
            DEFAULT_EQUIRECT_IRRADIANCE_SIZE,
            DEFAULT_EQUIRECT_PREFILTER_SIZE,
            DEFAULT_EQUIRECT_BRDF_LUT_SIZE,
            face_buf,
            face_stride,
            |encoder, env_tex| {
                for face in 0..CUBEMAP_FACES {
                    let face_view = create_face_view(env_tex, face, 0);
                    let offset = u32::try_from(u64::from(face) * face_stride).unwrap_or(0);
                    encode_fullscreen_pass(
                        encoder,
                        &face_view,
                        &self.equirect_pipeline,
                        Some((&equirect_bg, offset)),
                    );
                }
            },
        )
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

        let face_stride = self.cached_face_stride;
        let custom_face_buf = (prefilter_mip_count != DEFAULT_PREFILTER_MIP_COUNT)
            .then(|| upload_convolve_uniforms(ctx, prefilter_mip_count, face_stride));
        let face_buf = custom_face_buf.as_ref().unwrap_or(&self.cached_face_buf);

        self.bake_ibl_from_env_pass(
            ctx,
            params.env_size,
            params.irradiance_size,
            params.prefilter_size,
            params.brdf_lut_size,
            face_buf,
            face_stride,
            |encoder, env_tex| {
                for face in 0..CUBEMAP_FACES {
                    let face_view = create_face_view(env_tex, face, 0);
                    let offset = u32::try_from(u64::from(face) * sky_stride).unwrap_or(0);
                    encode_fullscreen_pass(
                        encoder,
                        &face_view,
                        &self.sky_pipeline,
                        Some((&sky_bg, offset)),
                    );
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn bake_ibl_from_env_pass(
        &self,
        ctx: &GpuContext,
        env_size: u32,
        irradiance_size: u32,
        prefilter_size: u32,
        brdf_lut_size: u32,
        face_buf: &wgpu::Buffer,
        face_stride: u64,
        encode_env_faces: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Texture),
    ) -> Result<IblEnv, RenderError> {
        let device = ctx.device();
        let prefilter_mip_count = (prefilter_size.ilog2() + 1).min(5);

        let env_tex = create_cube_texture(device, "mani_ibl_env", env_size, 1);
        let env_view = env_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let irradiance_tex = create_cube_texture(device, "mani_ibl_irradiance", irradiance_size, 1);
        let irradiance_view = irradiance_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let prefilter_tex = create_cube_texture(
            device,
            "mani_ibl_prefilter",
            prefilter_size,
            prefilter_mip_count,
        );
        let prefilter_view = prefilter_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let custom_brdf = (brdf_lut_size != self.cached_brdf_lut.size).then(|| {
            let tex = create_brdf_lut_texture(device, brdf_lut_size);
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            Arc::new(SharedBrdfLut {
                _tex: tex,
                view,
                size: brdf_lut_size,
            })
        });

        let sampler = ctx.sampler(SamplerKey::LINEAR_CLAMP);
        let convolve_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani_ibl_convolve_bg"),
            layout: &self.convolve_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: face_buf,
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

        encode_env_faces(&mut encoder, &env_tex);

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

        let brdf_lut = match custom_brdf {
            Some(lut) => {
                encode_fullscreen_pass(&mut encoder, &lut.view, &self.brdf_lut_pipeline, None);
                lut
            }
            None => Arc::clone(&self.cached_brdf_lut),
        };
        ctx.queue().submit(std::iter::once(encoder.finish()));

        Ok(IblEnv {
            _env_tex: env_tex,
            env_view,
            _irradiance_tex: irradiance_tex,
            irradiance_view,
            _prefilter_tex: prefilter_tex,
            prefilter_view,
            brdf_lut,
            prefilter_mip_count,
        })
    }
}

fn create_brdf_lut_texture(device: &wgpu::Device, size: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mani_ibl_brdf_lut"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn bake_brdf_lut(ctx: &GpuContext, pipeline: &wgpu::RenderPipeline, size: u32) -> SharedBrdfLut {
    let device = ctx.device();
    let tex = create_brdf_lut_texture(device, size);
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mani_ibl_brdf_lut_encoder"),
    });
    encode_fullscreen_pass(&mut encoder, &view, pipeline, None);
    ctx.queue().submit(std::iter::once(encoder.finish()));
    SharedBrdfLut {
        _tex: tex,
        view,
        size,
    }
}

fn decode_hdr_to_rgba16f(bytes: &[u8]) -> Result<(u32, u32, Vec<u16>), RenderError> {
    let decoder = image::codecs::hdr::HdrDecoder::new(Cursor::new(bytes))
        .map_err(|err| RenderError::IblLoad(err.to_string()))?;
    let (width, height) = decoder.dimensions();
    if width == 0 || height == 0 {
        return Err(RenderError::IblLoad(
            "HDR image dimensions must be non-zero".to_owned(),
        ));
    }

    let total_bytes = usize::try_from(decoder.total_bytes())
        .map_err(|_| RenderError::IblLoad("HDR image exceeds addressable memory".to_owned()))?;
    let mut raw_rgb32f = vec![0u8; total_bytes];
    decoder
        .read_image(&mut raw_rgb32f)
        .map_err(|err| RenderError::IblLoad(err.to_string()))?;

    let pixel_count = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or_else(|| RenderError::IblLoad("HDR pixel count overflow".to_owned()))?;
    if raw_rgb32f.len() < pixel_count.saturating_mul(12) {
        return Err(RenderError::IblLoad(
            "decoded HDR buffer smaller than expected RGB32F payload".to_owned(),
        ));
    }

    let one_f16 = f32_to_f16(1.0);
    let mut rgba16f = Vec::with_capacity(pixel_count.saturating_mul(4));
    for chunk in raw_rgb32f.chunks_exact(12).take(pixel_count) {
        let r = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let g = f32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let b = f32::from_ne_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        rgba16f.push(f32_to_f16(r));
        rgba16f.push(f32_to_f16(g));
        rgba16f.push(f32_to_f16(b));
        rgba16f.push(one_f16);
    }

    Ok((width, height, rgba16f))
}

// Converts IEEE-754 f32 to binary16 while clamping non-finite values to zero so
// corrupted HDR pixels cannot poison IBL irradiance or prefilter convolutions.
fn f32_to_f16(value: f32) -> u16 {
    if !value.is_finite() {
        return 0;
    }
    let clamped = value.clamp(-65_504.0, 65_504.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x007F_FFFF;

    if exp == 0 {
        return sign;
    }
    let half_exp = exp - 127 + 15;
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let shifted = (mantissa | 0x0080_0000) >> (14 - half_exp);
        let sub = u16::try_from((shifted + 1) >> 1).unwrap_or(0);
        return sign | sub;
    }
    if half_exp >= 31 {
        return sign | 0x7BFF;
    }
    let exp_bits = u16::try_from(half_exp).unwrap_or(0) << 10;
    let mant_bits = u16::try_from((mantissa + 0x0000_1000) >> 13).unwrap_or(0);
    sign | exp_bits | mant_bits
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

#[cfg(test)]
mod tests {
    use mani_gpu::GpuConfig;

    use super::*;
    use crate::shaders::register_builtin_3d_shaders;

    #[test]
    fn load_equirect_bytes_rejects_invalid_hdr_payload() {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            assert!(matches!(
                decode_hdr_to_rgba16f(b"not a valid radiance hdr"),
                Err(RenderError::IblLoad(_))
            ));
            return;
        };

        let mut registry = ShaderRegistry::new();
        let shaders = register_builtin_3d_shaders(&mut registry);
        let baker = IblBaker::new(&ctx, &registry, &shaders).unwrap();

        let err = baker
            .load_equirect_bytes(&ctx, b"not a valid radiance hdr")
            .unwrap_err();
        assert!(matches!(err, RenderError::IblLoad(_)));
    }

    #[test]
    fn load_equirect_bytes_bakes_valid_hdr_image_on_headless_gpu() {
        let pixels = vec![image::Rgb([0.8_f32, 0.5_f32, 0.2_f32]); 8];
        let mut hdr_bytes = Vec::new();
        image::codecs::hdr::HdrEncoder::new(&mut hdr_bytes)
            .encode(&pixels, 4, 2)
            .unwrap();

        let (w, h, rgba16f) = decode_hdr_to_rgba16f(&hdr_bytes).unwrap();
        assert_eq!((w, h), (4, 2));
        assert_eq!(rgba16f.len(), 4 * 2 * 4);

        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };
        let mut registry = ShaderRegistry::new();
        let shaders = register_builtin_3d_shaders(&mut registry);
        let baker = IblBaker::new(&ctx, &registry, &shaders).unwrap();
        let env = baker.load_equirect_bytes(&ctx, &hdr_bytes).unwrap();
        assert_eq!(env.prefilter_mip_count(), 5);
    }

    #[test]
    fn f32_to_f16_sanitizes_non_finite_and_encodes_unit_values() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-1.0), 0xBC00);
        assert_eq!(f32_to_f16(f32::NAN), 0x0000);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x0000);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0x0000);
    }
}
