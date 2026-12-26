use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU32, Ordering};

use bytemuck::{Pod, Zeroable};
use thiserror::Error;

use crate::gpu::device::Device;

pub const WGSL_COLOR_GRADE_2D: &str = include_str!("../shaders/color_grade_2d.wgsl");
const WGSL_TEXTURE_FILTER_TEMPLATE: &str = include_str!("../shaders/texture_filter_template.wgsl");
const USER_FILTER_MARKER: &str = "// __USER_TEXTURE_FILTER__";

const UNIFORM_SLOTS_MAX: u32 = 128;

const _: () = {
    assert!(std::mem::size_of::<ColorGradeUniforms>() == 64);
    assert!(std::mem::size_of::<TextureFilterUniforms>() == 80);
    assert!(UNIFORM_SLOTS_MAX.is_power_of_two());
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct ColorGradeUniforms {
    tint_sat: [f32; 4],
    grade_exp: [f32; 4],
    vignette_time: [f32; 4],
    texel_size: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct TextureFilterUniforms {
    viewport: [f32; 4],
    params: [[f32; 4]; 4],
}

/// Texture and view produced by [`ColorGradePass::apply`] or [`TextureFilterPass::apply`].
pub struct FilterOutput {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width_px: u32,
    pub height_px: u32,
    pub format: wgpu::TextureFormat,
}

/// Errors returned when compiling a custom [`TextureFilterPass`] shader.
#[derive(Debug, Error)]
pub enum FilterShaderError {
    #[error("filter shader source is empty")]
    EmptySource,
    #[error("filter shader validation failed: {0}")]
    Validation(String),
}

/// Parameters for 2D color grading, vignette, chromatic aberration, and film grain.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ColorGradeOptions {
    pub exposure: f32,
    pub saturation: f32,
    pub contrast: f32,
    pub tint: [f32; 3],
    pub vignette_strength: f32,
    pub vignette_softness: f32,
    pub chromatic_aberration: f32,
    pub grain: f32,
    pub time_seconds: f32,
    pub premultiplied: bool,
    pub format: wgpu::TextureFormat,
}

impl Default for ColorGradeOptions {
    fn default() -> Self {
        Self {
            exposure: 1.0,
            saturation: 1.0,
            contrast: 1.0,
            tint: [1.0, 1.0, 1.0],
            vignette_strength: 0.0,
            vignette_softness: 0.5,
            chromatic_aberration: 0.0,
            grain: 0.0,
            time_seconds: 0.0,
            premultiplied: false,
            format: wgpu::TextureFormat::Rgba8Unorm,
        }
    }
}

/// Parameters passed to a custom [`TextureFilterPass`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TextureFilterOptions {
    pub params: [[f32; 4]; 4],
    pub format: wgpu::TextureFormat,
}

impl Default for TextureFilterOptions {
    fn default() -> Self {
        Self {
            params: [[0.0; 4]; 4],
            format: wgpu::TextureFormat::Rgba8Unorm,
        }
    }
}

/// Reusable 2D color grading pass (exposure, saturation, contrast, tint, vignette,
/// chromatic aberration, and grain) without 3D depth or bloom dependencies.
pub struct ColorGradePass {
    core: FullscreenPassCore,
}

impl ColorGradePass {
    pub fn new(device: &Device) -> Self {
        let shader = device
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("mani-color-grade-2d"),
                source: wgpu::ShaderSource::Wgsl(WGSL_COLOR_GRADE_2D.into()),
            });
        let core = FullscreenPassCore::new(
            &device.device,
            shader,
            std::mem::size_of::<ColorGradeUniforms>() as u32,
            "mani-color-grade",
        );
        Self { core }
    }

    /// Applies color grading to `src_view` into a newly allocated texture.
    pub fn apply(
        &self,
        device: &Device,
        src_view: &wgpu::TextureView,
        width_px: u32,
        height_px: u32,
        options: ColorGradeOptions,
    ) -> FilterOutput {
        assert!(width_px > 0);
        assert!(height_px > 0);

        let output = create_filter_output(&device.device, width_px, height_px, options.format);
        let mut encoder = device
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mani-color-grade-encoder"),
            });
        self.encode_to_view(
            device,
            &mut encoder,
            src_view,
            &output.view,
            width_px,
            height_px,
            options,
        );
        device.queue.submit(std::iter::once(encoder.finish()));
        output
    }

    /// Encodes the color grading pass into `encoder`, writing into `dst_view`.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit GPU view and dimension parameters"
    )]
    pub fn encode_to_view(
        &self,
        device: &Device,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        width_px: u32,
        height_px: u32,
        options: ColorGradeOptions,
    ) {
        assert!(width_px > 0);
        assert!(height_px > 0);

        let uniforms = ColorGradeUniforms {
            tint_sat: [
                options.tint[0],
                options.tint[1],
                options.tint[2],
                options.saturation,
            ],
            grade_exp: [
                options.exposure,
                options.contrast,
                options.chromatic_aberration,
                options.grain,
            ],
            vignette_time: [
                options.vignette_strength,
                options.vignette_softness,
                options.time_seconds,
                if options.premultiplied { 1.0 } else { 0.0 },
            ],
            texel_size: [
                1.0 / (width_px as f32),
                1.0 / (height_px as f32),
                width_px as f32,
                height_px as f32,
            ],
        };
        self.core.encode(
            device,
            encoder,
            src_view,
            dst_view,
            bytemuck::bytes_of(&uniforms),
            options.format,
        );
    }
}

/// Custom fullscreen WGSL texture-to-texture filter pass.
///
/// The WGSL source must define:
/// `fn texture_filter(uv: vec2<f32>, color: vec4<f32>, params: array<vec4<f32>, 4>) -> vec4<f32>`
///
/// `src_tex`, `linear_sampler`, and `filter_u.viewport` (`width, height, 1/width, 1/height`)
/// are also available for multi-tap filters.
pub struct TextureFilterPass {
    core: FullscreenPassCore,
}

impl TextureFilterPass {
    /// Compiles and validates a custom fullscreen WGSL texture filter.
    pub fn new(device: &Device, wgsl_source: &str) -> Result<Self, FilterShaderError> {
        if wgsl_source.trim().is_empty() {
            return Err(FilterShaderError::EmptySource);
        }
        assert!(WGSL_TEXTURE_FILTER_TEMPLATE.contains(USER_FILTER_MARKER));
        let composed = WGSL_TEXTURE_FILTER_TEMPLATE.replace(USER_FILTER_MARKER, wgsl_source);

        let dev = &device.device;
        dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mani-custom-texture-filter"),
            source: wgpu::ShaderSource::Wgsl(composed.into()),
        });
        if let Some(err) = pollster::block_on(dev.pop_error_scope()) {
            return Err(FilterShaderError::Validation(err.to_string()));
        }

        dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let core = FullscreenPassCore::new(
            dev,
            shader,
            std::mem::size_of::<TextureFilterUniforms>() as u32,
            "mani-texture-filter",
        );
        if let Some(err) = pollster::block_on(dev.pop_error_scope()) {
            return Err(FilterShaderError::Validation(err.to_string()));
        }

        Ok(Self { core })
    }

    /// Runs the custom filter on `src_view` into a newly allocated texture.
    pub fn apply(
        &self,
        device: &Device,
        src_view: &wgpu::TextureView,
        width_px: u32,
        height_px: u32,
        options: TextureFilterOptions,
    ) -> FilterOutput {
        assert!(width_px > 0);
        assert!(height_px > 0);

        let output = create_filter_output(&device.device, width_px, height_px, options.format);
        let mut encoder = device
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mani-texture-filter-encoder"),
            });
        self.encode_to_view(
            device,
            &mut encoder,
            src_view,
            &output.view,
            width_px,
            height_px,
            options,
        );
        device.queue.submit(std::iter::once(encoder.finish()));
        output
    }

    /// Encodes the custom filter pass into `encoder`, writing into `dst_view`.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit GPU view and dimension parameters"
    )]
    pub fn encode_to_view(
        &self,
        device: &Device,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        width_px: u32,
        height_px: u32,
        options: TextureFilterOptions,
    ) {
        assert!(width_px > 0);
        assert!(height_px > 0);

        let uniforms = TextureFilterUniforms {
            viewport: [
                width_px as f32,
                height_px as f32,
                1.0 / (width_px as f32),
                1.0 / (height_px as f32),
            ],
            params: options.params,
        };
        self.core.encode(
            device,
            encoder,
            src_view,
            dst_view,
            bytemuck::bytes_of(&uniforms),
            options.format,
        );
    }
}

enum PipelineRef<'a> {
    Borrowed(&'a wgpu::RenderPipeline),
    Owned(wgpu::RenderPipeline),
}

impl PipelineRef<'_> {
    fn as_pipeline(&self) -> &wgpu::RenderPipeline {
        match self {
            Self::Borrowed(pipe) => pipe,
            Self::Owned(pipe) => pipe,
        }
    }
}

struct FullscreenPassCore {
    shader: wgpu::ShaderModule,
    bgl: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    sampler: wgpu::Sampler,
    uniform_buffer: wgpu::Buffer,
    uniform_size: NonZeroU64,
    uniform_stride: u32,
    next_slot: AtomicU32,
    pipe_rgba8: wgpu::RenderPipeline,
    pipe_bgra8: wgpu::RenderPipeline,
    pipe_rgba16f: wgpu::RenderPipeline,
}

impl FullscreenPassCore {
    fn new(
        dev: &wgpu::Device,
        shader: wgpu::ShaderModule,
        uniform_bytes: u32,
        label: &str,
    ) -> Self {
        let uniform_size =
            NonZeroU64::new(u64::from(uniform_bytes)).expect("invariant: uniform size is non-zero");

        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: Some(uniform_size),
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

        let pipeline_layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mani-filter-linear-clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let align = dev.limits().min_uniform_buffer_offset_alignment.max(32);
        let uniform_stride = align_up(uniform_bytes, align);
        let uniform_buffer = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: u64::from(uniform_stride) * u64::from(UNIFORM_SLOTS_MAX),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let pipe_rgba8 = create_fullscreen_pipeline(
            dev,
            &pipeline_layout,
            &shader,
            wgpu::TextureFormat::Rgba8Unorm,
            label,
        );
        let pipe_bgra8 = create_fullscreen_pipeline(
            dev,
            &pipeline_layout,
            &shader,
            wgpu::TextureFormat::Bgra8Unorm,
            label,
        );
        let pipe_rgba16f = create_fullscreen_pipeline(
            dev,
            &pipeline_layout,
            &shader,
            wgpu::TextureFormat::Rgba16Float,
            label,
        );

        Self {
            shader,
            bgl,
            pipeline_layout,
            sampler,
            uniform_buffer,
            uniform_size,
            uniform_stride,
            next_slot: AtomicU32::new(0),
            pipe_rgba8,
            pipe_bgra8,
            pipe_rgba16f,
        }
    }

    fn encode(
        &self,
        device: &Device,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        uniform_bytes: &[u8],
        format: wgpu::TextureFormat,
    ) {
        assert_eq!(uniform_bytes.len() as u64, self.uniform_size.get());

        let slot = self.next_slot.fetch_add(1, Ordering::Relaxed) % UNIFORM_SLOTS_MAX;
        let dynamic_offset = slot * self.uniform_stride;
        device.queue.write_buffer(
            &self.uniform_buffer,
            u64::from(dynamic_offset),
            uniform_bytes,
        );

        let bg = device.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani-filter-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.uniform_buffer,
                        offset: 0,
                        size: Some(self.uniform_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        let pipeline = match format {
            wgpu::TextureFormat::Rgba8Unorm => PipelineRef::Borrowed(&self.pipe_rgba8),
            wgpu::TextureFormat::Bgra8Unorm => PipelineRef::Borrowed(&self.pipe_bgra8),
            wgpu::TextureFormat::Rgba16Float => PipelineRef::Borrowed(&self.pipe_rgba16f),
            other => PipelineRef::Owned(create_fullscreen_pipeline(
                &device.device,
                &self.pipeline_layout,
                &self.shader,
                other,
                "mani-filter-pipe",
            )),
        };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mani-filter-pass"),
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
        pass.set_pipeline(pipeline.as_pipeline());
        pass.set_bind_group(0, &bg, &[dynamic_offset]);
        pass.draw(0..3, 0..1);
    }
}

fn create_filter_output(
    dev: &wgpu::Device,
    width_px: u32,
    height_px: u32,
    format: wgpu::TextureFormat,
) -> FilterOutput {
    let texture = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("mani-filter-output"),
        size: wgpu::Extent3d {
            width: width_px,
            height: height_px,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    FilterOutput {
        texture,
        view,
        width_px,
        height_px,
        format,
    }
}

fn create_fullscreen_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}

fn align_up(value: u32, alignment: u32) -> u32 {
    assert!(alignment > 0);
    assert!(alignment.is_power_of_two());
    (value + alignment - 1) & !(alignment - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn upload_solid_rgba8(
        device: &Device,
        width: u32,
        height: u32,
        rgba: [u8; 4],
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for _ in 0..(width * height) {
            pixels.extend_from_slice(&rgba);
        }
        let tex = device.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-filter-src"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        device.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn readback_rgba8(
        device: &Device,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let unpadded_row = width * 4;
        let padded_row = align_up(unpadded_row, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = device.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-filter-readback"),
            size: u64::from(padded_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test-filter-readback-enc"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        device.queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.wait_idle();
        rx.recv().unwrap().unwrap();

        let mapped = slice.get_mapped_range();
        let mut out = Vec::with_capacity((unpadded_row * height) as usize);
        for row in 0..height {
            let start = (row * padded_row) as usize;
            out.extend_from_slice(&mapped[start..start + (unpadded_row as usize)]);
        }
        drop(mapped);
        staging.unmap();
        out
    }

    #[test]
    fn color_grade_pass_applies_desaturation_and_vignette_on_gpu() {
        let Ok(device) = Device::new() else {
            return;
        };
        let grade = ColorGradePass::new(&device);

        // Desaturating pure red yields Rec.709 luma (~54) and preserves alpha.
        let (_red_tex, red_view) = upload_solid_rgba8(&device, 16, 16, [255, 0, 0, 200]);
        let desat = grade.apply(
            &device,
            &red_view,
            16,
            16,
            ColorGradeOptions {
                saturation: 0.0,
                ..Default::default()
            },
        );
        let px = readback_rgba8(&device, &desat.texture, 16, 16);
        assert!(
            (52..=56).contains(&px[0]),
            "expected luma ~54, got {}",
            px[0]
        );
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);
        assert_eq!(px[3], 200);

        // Vignette darkens corners while keeping center bright.
        let (_white_tex, white_view) = upload_solid_rgba8(&device, 32, 32, [255, 255, 255, 255]);
        let vig = grade.apply(
            &device,
            &white_view,
            32,
            32,
            ColorGradeOptions {
                vignette_strength: 0.9,
                vignette_softness: 0.5,
                ..Default::default()
            },
        );
        let vig_px = readback_rgba8(&device, &vig.texture, 32, 32);
        let corner = vig_px[0];
        let center = vig_px[((16 * 32 + 16) * 4) as usize];
        assert!(center > 245, "center should stay bright, got {center}");
        assert!(corner < 100, "corner should be darkened, got {corner}");
    }

    #[test]
    fn texture_filter_pass_validates_wgsl_and_applies_custom_filter_on_gpu() {
        let Ok(device) = Device::new() else {
            return;
        };

        assert!(matches!(
            TextureFilterPass::new(&device, "   "),
            Err(FilterShaderError::EmptySource)
        ));
        assert!(matches!(
            TextureFilterPass::new(
                &device,
                "fn texture_filter(uv: vec2<f32>) -> vec4<f32> { broken }"
            ),
            Err(FilterShaderError::Validation(_))
        ));
        assert!(matches!(
            TextureFilterPass::new(&device, "fn wrong_name() -> f32 { return 1.0; }"),
            Err(FilterShaderError::Validation(_))
        ));

        let custom_wgsl = r#"
fn texture_filter(uv: vec2<f32>, color: vec4<f32>, params: array<vec4<f32>, 4>) -> vec4<f32> {
    let scale = params[0].x;
    return vec4<f32>(color.b * scale, color.g * scale, color.r * scale, color.a);
}
"#;
        let pass = TextureFilterPass::new(&device, custom_wgsl)
            .expect("valid custom texture filter should compile");

        let (_src_tex, src_view) = upload_solid_rgba8(&device, 8, 8, [200, 100, 50, 255]);
        let out = pass.apply(
            &device,
            &src_view,
            8,
            8,
            TextureFilterOptions {
                params: [[0.5, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]],
                format: wgpu::TextureFormat::Rgba8Unorm,
            },
        );
        let px = readback_rgba8(&device, &out.texture, 8, 8);
        assert!((24..=26).contains(&px[0]), "expected ~25, got {}", px[0]);
        assert!((49..=51).contains(&px[1]), "expected ~50, got {}", px[1]);
        assert!((99..=101).contains(&px[2]), "expected ~100, got {}", px[2]);
        assert_eq!(px[3], 255);
    }
}
