use std::path::Path;

use bytemuck::{Pod, Zeroable};
use thiserror::Error;

use crate::gpu::device::Device;
use crate::scene::world::SkySettings;

#[derive(Debug, Error)]
pub enum IblError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("image decode error: {0}")]
    Image(#[from] image::ImageError),
    #[error("invalid equirectangular image dimensions")]
    InvalidDimensions,
}

const WGSL_BRDF_LUT: &str = include_str!("../shaders/brdf_lut.wgsl");
const WGSL_IBL_BAKE: &str = include_str!("../shaders/ibl_bake.wgsl");

pub const ENV_SIZE: u32 = 128;
pub const IRRADIANCE_SIZE: u32 = 32;
pub const PREFILTER_SIZE: u32 = 128;
pub const PREFILTER_MIPS: u32 = 5;
pub const BRDF_LUT_SIZE: u32 = 256;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct BakeParams {
    zenith: [f32; 4],
    horizon: [f32; 4],
    ground: [f32; 4],
    extra: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<BakeParams>() == 64);

/// Per-scene IBL cubemap textures (environment, diffuse irradiance, GGX specular prefilter).
pub struct IblEnv {
    _env_cube_tex: wgpu::Texture,
    pub env_cube_view: wgpu::TextureView,
    env_storage_view: wgpu::TextureView,
    _irradiance_tex: wgpu::Texture,
    pub irradiance_view: wgpu::TextureView,
    irradiance_storage_view: wgpu::TextureView,
    _prefilter_tex: wgpu::Texture,
    pub prefilter_view: wgpu::TextureView,
    prefilter_mip_views: Vec<wgpu::TextureView>,
    pub has_hdr_env: bool,
}

impl IblEnv {
    pub fn new(dev: &wgpu::Device) -> Self {
        let env_cube_tex = create_cube_tex(dev, "mani-env-cube", ENV_SIZE, 1);
        let env_cube_view = env_cube_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            array_layer_count: Some(6),
            ..Default::default()
        });
        let env_storage_view = env_cube_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(6),
            ..Default::default()
        });

        let irradiance_tex = create_cube_tex(dev, "mani-irradiance", IRRADIANCE_SIZE, 1);
        let irradiance_view = irradiance_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            array_layer_count: Some(6),
            ..Default::default()
        });
        let irradiance_storage_view = irradiance_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(6),
            ..Default::default()
        });

        let prefilter_tex = create_cube_tex(dev, "mani-prefilter", PREFILTER_SIZE, PREFILTER_MIPS);
        let prefilter_view = prefilter_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            mip_level_count: Some(PREFILTER_MIPS),
            array_layer_count: Some(6),
            ..Default::default()
        });
        let prefilter_mip_views: Vec<wgpu::TextureView> = (0..PREFILTER_MIPS)
            .map(|mip| {
                prefilter_tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    array_layer_count: Some(6),
                    ..Default::default()
                })
            })
            .collect();

        Self {
            _env_cube_tex: env_cube_tex,
            env_cube_view,
            env_storage_view,
            _irradiance_tex: irradiance_tex,
            irradiance_view,
            irradiance_storage_view,
            _prefilter_tex: prefilter_tex,
            prefilter_view,
            prefilter_mip_views,
            has_hdr_env: false,
        }
    }
}

/// GPU baker for split-sum IBL: BRDF LUT, diffuse irradiance, and GGX specular prefilter.
pub struct IblBaker {
    pub sampler: wgpu::Sampler,
    _brdf_lut_tex: wgpu::Texture,
    pub brdf_lut_view: wgpu::TextureView,
    _env_cube_tex: wgpu::Texture,
    pub env_cube_view: wgpu::TextureView,
    env_storage_view: wgpu::TextureView,
    _irradiance_tex: wgpu::Texture,
    pub irradiance_view: wgpu::TextureView,
    irradiance_storage_view: wgpu::TextureView,
    _prefilter_tex: wgpu::Texture,
    pub prefilter_view: wgpu::TextureView,
    prefilter_mip_views: Vec<wgpu::TextureView>,
    _dummy_equirect_tex: wgpu::Texture,
    dummy_equirect_view: wgpu::TextureView,
    _dummy_cube_tex: wgpu::Texture,
    dummy_cube_view: wgpu::TextureView,
    bake_params_buffer: wgpu::Buffer,
    bake_bgl: wgpu::BindGroupLayout,
    pipe_env_cube: wgpu::ComputePipeline,
    pipe_irradiance: wgpu::ComputePipeline,
    pipe_prefilter: wgpu::ComputePipeline,
    pub has_hdr_env: bool,
}

impl IblBaker {
    pub fn new(device: &Device) -> Self {
        let dev = &device.device;
        let sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mani-ibl-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let brdf_lut_tex = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani-brdf-lut"),
            size: wgpu::Extent3d {
                width: BRDF_LUT_SIZE,
                height: BRDF_LUT_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let brdf_lut_view = brdf_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let env_cube_tex = create_cube_tex(dev, "mani-env-cube", ENV_SIZE, 1);
        let env_cube_view = env_cube_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            array_layer_count: Some(6),
            ..Default::default()
        });
        let env_storage_view = env_cube_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(6),
            ..Default::default()
        });

        let irradiance_tex = create_cube_tex(dev, "mani-irradiance", IRRADIANCE_SIZE, 1);
        let irradiance_view = irradiance_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            array_layer_count: Some(6),
            ..Default::default()
        });
        let irradiance_storage_view = irradiance_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(6),
            ..Default::default()
        });

        let prefilter_tex = create_cube_tex(dev, "mani-prefilter", PREFILTER_SIZE, PREFILTER_MIPS);
        let prefilter_view = prefilter_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            mip_level_count: Some(PREFILTER_MIPS),
            array_layer_count: Some(6),
            ..Default::default()
        });
        let prefilter_mip_views: Vec<wgpu::TextureView> = (0..PREFILTER_MIPS)
            .map(|mip| {
                prefilter_tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    array_layer_count: Some(6),
                    ..Default::default()
                })
            })
            .collect();

        let dummy_equirect_tex = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani-dummy-equirect"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let dummy_equirect_view =
            dummy_equirect_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let dummy_cube_tex = create_cube_tex(dev, "mani-dummy-cube", 1, 1);
        let dummy_cube_view = dummy_cube_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            array_layer_count: Some(6),
            ..Default::default()
        });

        let bake_params_buffer = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani-ibl-params"),
            size: std::mem::size_of::<BakeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bake_bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani-ibl-bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
            ],
        });

        let bake_layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mani-ibl-layout"),
            bind_group_layouts: &[&bake_bgl],
            push_constant_ranges: &[],
        });
        let bake_shader = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mani-ibl-bake"),
            source: wgpu::ShaderSource::Wgsl(WGSL_IBL_BAKE.into()),
        });
        let make_pipe = |entry: &str| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&bake_layout),
                module: &bake_shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let pipe_env_cube = make_pipe("cs_env_cube");
        let pipe_irradiance = make_pipe("cs_irradiance");
        let pipe_prefilter = make_pipe("cs_prefilter");

        bake_brdf_lut(device, &brdf_lut_view);

        let mut baker = Self {
            sampler,
            _brdf_lut_tex: brdf_lut_tex,
            brdf_lut_view,
            _env_cube_tex: env_cube_tex,
            env_cube_view,
            env_storage_view,
            _irradiance_tex: irradiance_tex,
            irradiance_view,
            irradiance_storage_view,
            _prefilter_tex: prefilter_tex,
            prefilter_view,
            prefilter_mip_views,
            _dummy_equirect_tex: dummy_equirect_tex,
            dummy_equirect_view,
            _dummy_cube_tex: dummy_cube_tex,
            dummy_cube_view,
            bake_params_buffer,
            bake_bgl,
            pipe_env_cube,
            pipe_irradiance,
            pipe_prefilter,
            has_hdr_env: false,
        };
        baker.bake_procedural_sky(device, &SkySettings::default());
        baker
    }

    pub fn create_env(&self, device: &Device) -> IblEnv {
        let mut env = IblEnv::new(&device.device);
        self.bake_procedural_sky_into(device, &SkySettings::default(), &mut env);
        env
    }

    pub fn bake_procedural_sky(&mut self, device: &Device, sky: &SkySettings) {
        self.has_hdr_env = false;
        let params = BakeParams {
            zenith: [sky.zenith_color[0], sky.zenith_color[1], sky.zenith_color[2], 0.0],
            horizon: [sky.horizon_color[0], sky.horizon_color[1], sky.horizon_color[2], 0.0],
            ground: [sky.ground_color[0], sky.ground_color[1], sky.ground_color[2], 0.0],
            extra: [0.0, ENV_SIZE as f32, 0.0, 0.0],
        };
        self.dispatch_env_and_convolve(
            device,
            &self.dummy_equirect_view,
            params,
            &self.env_cube_view,
            &self.env_storage_view,
            &self.irradiance_storage_view,
            &self.prefilter_mip_views,
        );
    }

    pub fn bake_procedural_sky_into(&self, device: &Device, sky: &SkySettings, dst: &mut IblEnv) {
        dst.has_hdr_env = false;
        let params = BakeParams {
            zenith: [sky.zenith_color[0], sky.zenith_color[1], sky.zenith_color[2], 0.0],
            horizon: [sky.horizon_color[0], sky.horizon_color[1], sky.horizon_color[2], 0.0],
            ground: [sky.ground_color[0], sky.ground_color[1], sky.ground_color[2], 0.0],
            extra: [0.0, ENV_SIZE as f32, 0.0, 0.0],
        };
        self.dispatch_env_and_convolve(
            device,
            &self.dummy_equirect_view,
            params,
            &dst.env_cube_view,
            &dst.env_storage_view,
            &dst.irradiance_storage_view,
            &dst.prefilter_mip_views,
        );
    }

    /// Loads an equirectangular HDR or LDR image from disk and bakes cubemap, irradiance, and prefilter maps.
    pub fn load_equirect_hdr(
        &mut self,
        device: &Device,
        path: impl AsRef<Path>,
    ) -> Result<(), IblError> {
        let bytes = std::fs::read(path)?;
        self.load_equirect_bytes(device, &bytes)
    }

    /// Loads an equirectangular HDR or LDR image from disk into a separate `IblEnv`.
    pub fn load_equirect_hdr_into(
        &self,
        device: &Device,
        path: impl AsRef<Path>,
        dst: &mut IblEnv,
    ) -> Result<(), IblError> {
        let bytes = std::fs::read(path)?;
        self.load_equirect_bytes_into(device, &bytes, dst)
    }

    /// Decodes an equirectangular HDR or LDR image from memory and bakes IBL maps.
    pub fn load_equirect_bytes(&mut self, device: &Device, bytes: &[u8]) -> Result<(), IblError> {
        let (_tex, equirect_view) = decode_equirect_texture(device, bytes)?;
        self.has_hdr_env = true;
        let params = BakeParams {
            zenith: [0.0; 4],
            horizon: [0.0; 4],
            ground: [0.0; 4],
            extra: [0.0, ENV_SIZE as f32, 1.0, 0.0],
        };
        self.dispatch_env_and_convolve(
            device,
            &equirect_view,
            params,
            &self.env_cube_view,
            &self.env_storage_view,
            &self.irradiance_storage_view,
            &self.prefilter_mip_views,
        );
        Ok(())
    }

    /// Decodes an equirectangular HDR or LDR image from memory and bakes IBL maps into `dst`.
    pub fn load_equirect_bytes_into(
        &self,
        device: &Device,
        bytes: &[u8],
        dst: &mut IblEnv,
    ) -> Result<(), IblError> {
        let (_tex, equirect_view) = decode_equirect_texture(device, bytes)?;
        dst.has_hdr_env = true;
        let params = BakeParams {
            zenith: [0.0; 4],
            horizon: [0.0; 4],
            ground: [0.0; 4],
            extra: [0.0, ENV_SIZE as f32, 1.0, 0.0],
        };
        self.dispatch_env_and_convolve(
            device,
            &equirect_view,
            params,
            &dst.env_cube_view,
            &dst.env_storage_view,
            &dst.irradiance_storage_view,
            &dst.prefilter_mip_views,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_env_and_convolve(
        &self,
        device: &Device,
        equirect_view: &wgpu::TextureView,
        mut params: BakeParams,
        env_cube_view: &wgpu::TextureView,
        env_storage_view: &wgpu::TextureView,
        irradiance_storage_view: &wgpu::TextureView,
        prefilter_mip_views: &[wgpu::TextureView],
    ) {
        // Pass 1: bake environment cubemap
        params.extra[1] = ENV_SIZE as f32;
        device
            .queue
            .write_buffer(&self.bake_params_buffer, 0, bytemuck::bytes_of(&params));
        let bg_env = self.create_bake_bg(
            &device.device,
            equirect_view,
            &self.dummy_cube_view,
            env_storage_view,
        );
        self.run_compute(device, &self.pipe_env_cube, &bg_env, ENV_SIZE, 6);

        // Pass 2: diffuse irradiance
        params.extra[1] = IRRADIANCE_SIZE as f32;
        device
            .queue
            .write_buffer(&self.bake_params_buffer, 0, bytemuck::bytes_of(&params));
        let bg_irr = self.create_bake_bg(
            &device.device,
            &self.dummy_equirect_view,
            env_cube_view,
            irradiance_storage_view,
        );
        self.run_compute(device, &self.pipe_irradiance, &bg_irr, IRRADIANCE_SIZE, 6);

        // Pass 3: GGX prefilter mip chain
        for (mip, mip_view) in prefilter_mip_views.iter().enumerate() {
            let mip_size = (PREFILTER_SIZE >> mip).max(1);
            let roughness = (mip as f32) / ((PREFILTER_MIPS - 1) as f32);
            params.extra[0] = roughness;
            params.extra[1] = mip_size as f32;
            device
                .queue
                .write_buffer(&self.bake_params_buffer, 0, bytemuck::bytes_of(&params));
            let bg_pre = self.create_bake_bg(
                &device.device,
                &self.dummy_equirect_view,
                env_cube_view,
                mip_view,
            );
            self.run_compute(device, &self.pipe_prefilter, &bg_pre, mip_size, 6);
        }
    }

    fn create_bake_bg(
        &self,
        dev: &wgpu::Device,
        equirect_view: &wgpu::TextureView,
        env_cube_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani-ibl-bg"),
            layout: &self.bake_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.bake_params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(equirect_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(env_cube_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(dst_view),
                },
            ],
        })
    }

    fn run_compute(
        &self,
        device: &Device,
        pipeline: &wgpu::ComputePipeline,
        bg: &wgpu::BindGroup,
        face_size: u32,
        faces: u32,
    ) {
        let mut encoder = device
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mani-ibl-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mani-ibl-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            let groups = face_size.div_ceil(8);
            pass.dispatch_workgroups(groups, groups, faces);
        }
        device.queue.submit(std::iter::once(encoder.finish()));
    }
}

fn decode_equirect_texture(
    device: &Device,
    bytes: &[u8],
) -> Result<(wgpu::Texture, wgpu::TextureView), IblError> {
    let dyn_img = image::load_from_memory(bytes)?;
    let rgba32f = dyn_img.to_rgba32f();
    let width = rgba32f.width();
    let height = rgba32f.height();
    if width == 0 || height == 0 {
        return Err(IblError::InvalidDimensions);
    }

    let mut half_pixels: Vec<u16> = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for &c in rgba32f.as_raw() {
        let clamped = if c.is_finite() { c.clamp(0.0, 65504.0) } else { 0.0 };
        half_pixels.push(f32_to_f16(clamped));
    }

    let equirect_tex = device.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mani-ibl-equirect"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    device.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &equirect_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&half_pixels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 8),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let equirect_view = equirect_tex.create_view(&wgpu::TextureViewDescriptor::default());
    Ok((equirect_tex, equirect_view))
}

fn create_cube_tex(
    dev: &wgpu::Device,
    label: &str,
    size: u32,
    mip_levels: u32,
) -> wgpu::Texture {
    dev.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        mip_level_count: mip_levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    })
}

fn bake_brdf_lut(device: &Device, lut_view: &wgpu::TextureView) {
    let dev = &device.device;
    let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani-brdf-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        }],
    });
    let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("mani-brdf-layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let shader = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mani-brdf-lut"),
        source: wgpu::ShaderSource::Wgsl(WGSL_BRDF_LUT.into()),
    });
    let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("mani-brdf-pipe"),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("cs_main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani-brdf-bg"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(lut_view),
        }],
    });

    let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mani-brdf-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mani-brdf-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        let groups = BRDF_LUT_SIZE.div_ceil(8);
        pass.dispatch_workgroups(groups, groups, 1);
    }
    device.queue.submit(std::iter::once(encoder.finish()));
}

fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7bff;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        return sign | (m as u16);
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}
