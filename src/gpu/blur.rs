use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU32, Ordering};

use bytemuck::{Pod, Zeroable};

use crate::gpu::device::Device;

pub const WGSL_KAWASE_BLUR: &str = include_str!("../shaders/kawase_blur.wgsl");

pub const MAX_PYRAMID_LEVELS: u32 = 5;

const UNIFORM_SLOTS_MAX: u32 = 128;
const RADIUS_TO_SCALE: f32 = 4.8;
const MAX_LEVEL_OFFSET: f32 = 1.8;
const MIN_BLUR_OFFSET: f32 = 0.05;
const MAX_CLAMPED_OFFSET: f32 = 4.0;

// Cumulative variance scale sqrt((4^L - 1) / 3) for Dual Kawase pyramid depth L = 1..=5.
const LEVEL_SCALES: [f32; MAX_PYRAMID_LEVELS as usize] =
    [1.0, 2.236_068, 4.582_576, 9.219_544, 18.466_185];

const _: () = {
    assert!(std::mem::size_of::<BlurUniforms>() == 32);
    assert!(MAX_PYRAMID_LEVELS == 5);
    assert!(UNIFORM_SLOTS_MAX.is_power_of_two());
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct BlurUniforms {
    pub texel_size: [f32; 4],
    pub bloom_params: [f32; 4],
}

/// Shader mode for a single Dual Kawase pass.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KawaseMode {
    Downsample,
    Upsample,
    BrightDownsample,
}

impl KawaseMode {
    const fn to_shader_mode(self) -> f32 {
        match self {
            Self::Downsample => 0.0,
            Self::Upsample => 1.0,
            Self::BrightDownsample => 2.0,
        }
    }
}

/// Parameters for a single Dual Kawase render pass.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BlurPassParams {
    pub src_width_px: u32,
    pub src_height_px: u32,
    pub offset: f32,
    pub mode: KawaseMode,
    pub format: wgpu::TextureFormat,
    pub bright_threshold: f32,
    pub premultiplied: bool,
}

/// Options controlling a multi-level Dual Kawase blur.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BlurOptions {
    /// Target blur radius in source pixels. Values `<= 0.0` perform an identity copy.
    pub radius_px: f32,
    /// Pixel format for intermediate pyramid targets and allocated output textures.
    pub format: wgpu::TextureFormat,
    /// When `Some(threshold)` and `radius_px >= threshold`, output renders at half resolution.
    pub half_res_threshold: Option<f32>,
}

impl Default for BlurOptions {
    fn default() -> Self {
        Self {
            radius_px: 8.0,
            format: wgpu::TextureFormat::Rgba8Unorm,
            half_res_threshold: None,
        }
    }
}

impl BlurOptions {
    pub const fn new(radius_px: f32) -> Self {
        Self {
            radius_px,
            format: wgpu::TextureFormat::Rgba8Unorm,
            half_res_threshold: None,
        }
    }

    /// Returns the output texture dimensions produced for a given source size.
    pub fn output_size(self, width_px: u32, height_px: u32) -> (u32, u32) {
        assert!(width_px > 0);
        assert!(height_px > 0);
        let schedule = compute_blur_schedule(width_px, height_px, self);
        if schedule.half_res_output {
            ((width_px / 2).max(1), (height_px / 2).max(1))
        } else {
            (width_px, height_px)
        }
    }
}

/// Pyramid depth and tap offset computed from a blur radius and source dimensions.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BlurSchedule {
    pub levels: u32,
    pub offset: f32,
    pub half_res_output: bool,
}

/// Texture and view produced by [`KawaseBlur::blur`].
pub struct BlurOutput {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width_px: u32,
    pub height_px: u32,
    pub format: wgpu::TextureFormat,
}

/// Computes a smooth Dual Kawase pyramid schedule so animating `radius_px` across level
/// boundaries preserves effective blur width without visible jumps.
pub fn compute_blur_schedule(width_px: u32, height_px: u32, options: BlurOptions) -> BlurSchedule {
    assert!(width_px > 0);
    assert!(height_px > 0);

    if !options.radius_px.is_finite() || options.radius_px <= 0.001 {
        return BlurSchedule {
            levels: 0,
            offset: 0.0,
            half_res_output: false,
        };
    }

    let max_levels = max_pyramid_levels_for_size(width_px, height_px);
    let mut chosen_levels = max_levels;
    let mut chosen_offset = MAX_CLAMPED_OFFSET;

    for level in 1..=max_levels {
        let scale = LEVEL_SCALES[(level - 1) as usize];
        let offset = options.radius_px / (RADIUS_TO_SCALE * scale);
        if offset <= MAX_LEVEL_OFFSET || level == max_levels {
            chosen_levels = level;
            chosen_offset = offset.clamp(MIN_BLUR_OFFSET, MAX_CLAMPED_OFFSET);
            break;
        }
    }

    let half_res_output = options
        .half_res_threshold
        .is_some_and(|threshold| threshold.is_finite() && options.radius_px >= threshold)
        && width_px >= 2
        && height_px >= 2;

    BlurSchedule {
        levels: chosen_levels,
        offset: chosen_offset,
        half_res_output,
    }
}

fn max_pyramid_levels_for_size(width_px: u32, height_px: u32) -> u32 {
    let mut w = width_px;
    let mut h = height_px;
    let mut levels = 0u32;
    while levels < MAX_PYRAMID_LEVELS && (w > 1 || h > 1) {
        w = (w / 2).max(1);
        h = (h / 2).max(1);
        levels += 1;
    }
    levels.max(1)
}

fn align_up(value: u32, alignment: u32) -> u32 {
    assert!(alignment > 0);
    assert!(alignment.is_power_of_two());
    (value + alignment - 1) & !(alignment - 1)
}

struct PyramidTarget {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    width_px: u32,
    height_px: u32,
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

/// Reusable GPU Dual Kawase blur pass supporting 2D (`Rgba8Unorm`, `Bgra8Unorm`) and
/// HDR (`Rgba16Float`) textures.
pub struct KawaseBlur {
    shader: wgpu::ShaderModule,
    bgl: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    sampler: wgpu::Sampler,
    uniform_buffer: wgpu::Buffer,
    uniform_stride: u32,
    next_slot: AtomicU32,
    pipe_rgba8: wgpu::RenderPipeline,
    pipe_bgra8: wgpu::RenderPipeline,
    pipe_rgba16f: wgpu::RenderPipeline,
}

impl KawaseBlur {
    pub fn new(device: &Device) -> Self {
        let dev = &device.device;
        let shader = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mani-kawase-blur"),
            source: wgpu::ShaderSource::Wgsl(WGSL_KAWASE_BLUR.into()),
        });

        let uniform_size = NonZeroU64::new(std::mem::size_of::<BlurUniforms>() as u64)
            .expect("invariant: BlurUniforms size is non-zero");
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani-blur-bgl"),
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
            label: Some("mani-blur-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mani-blur-linear-clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let align = dev.limits().min_uniform_buffer_offset_alignment.max(32);
        let uniform_stride = align_up(std::mem::size_of::<BlurUniforms>() as u32, align);
        let uniform_buffer = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani-blur-uniforms"),
            size: u64::from(uniform_stride) * u64::from(UNIFORM_SLOTS_MAX),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let pipe_rgba8 = create_blur_pipeline(
            dev,
            &pipeline_layout,
            &shader,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let pipe_bgra8 = create_blur_pipeline(
            dev,
            &pipeline_layout,
            &shader,
            wgpu::TextureFormat::Bgra8Unorm,
        );
        let pipe_rgba16f = create_blur_pipeline(
            dev,
            &pipeline_layout,
            &shader,
            wgpu::TextureFormat::Rgba16Float,
        );

        Self {
            shader,
            bgl,
            pipeline_layout,
            sampler,
            uniform_buffer,
            uniform_stride,
            next_slot: AtomicU32::new(0),
            pipe_rgba8,
            pipe_bgra8,
            pipe_rgba16f,
        }
    }

    /// Blurs `src_view` into a newly allocated texture using a single command submission.
    pub fn blur(
        &self,
        device: &Device,
        src_view: &wgpu::TextureView,
        width_px: u32,
        height_px: u32,
        options: BlurOptions,
    ) -> BlurOutput {
        assert!(width_px > 0);
        assert!(height_px > 0);

        let (out_w, out_h) = options.output_size(width_px, height_px);
        let texture = device.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani-blur-output"),
            size: wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: options.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = device
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mani-blur-encoder"),
            });
        self.encode_to_view(
            device,
            &mut encoder,
            src_view,
            &view,
            width_px,
            height_px,
            options,
        );
        device.queue.submit(std::iter::once(encoder.finish()));

        BlurOutput {
            texture,
            view,
            width_px: out_w,
            height_px: out_h,
            format: options.format,
        }
    }

    /// Encodes all Dual Kawase pyramid passes into `encoder`, writing the final result to `dst_view`.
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
        options: BlurOptions,
    ) {
        assert!(width_px > 0);
        assert!(height_px > 0);

        let schedule = compute_blur_schedule(width_px, height_px, options);
        if schedule.levels == 0 {
            self.encode_pass(
                device,
                encoder,
                src_view,
                dst_view,
                BlurPassParams {
                    src_width_px: width_px,
                    src_height_px: height_px,
                    offset: 0.0,
                    mode: KawaseMode::Downsample,
                    format: options.format,
                    bright_threshold: 0.0,
                    premultiplied: false,
                },
            );
            return;
        }

        let pyramid = allocate_pyramid(
            &device.device,
            width_px,
            height_px,
            schedule.levels,
            options.format,
        );
        self.encode_pyramid(
            device,
            encoder,
            src_view,
            dst_view,
            width_px,
            height_px,
            &pyramid,
            schedule,
            options.format,
        );
    }

    /// Encodes a single Dual Kawase pass (downsample, upsample, or bright-pass downsample).
    pub fn encode_pass(
        &self,
        device: &Device,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        params: BlurPassParams,
    ) {
        let src_w = params.src_width_px.max(1);
        let src_h = params.src_height_px.max(1);
        let uniforms = BlurUniforms {
            texel_size: [
                1.0 / (src_w as f32),
                1.0 / (src_h as f32),
                params.offset,
                params.mode.to_shader_mode(),
            ],
            bloom_params: [
                params.bright_threshold,
                if params.premultiplied { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
        };
        let dynamic_offset = self.write_uniform_slot(&device.queue, uniforms);

        let uniform_size = NonZeroU64::new(std::mem::size_of::<BlurUniforms>() as u64)
            .expect("invariant: BlurUniforms size is non-zero");
        let bg = device.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mani-blur-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.uniform_buffer,
                        offset: 0,
                        size: Some(uniform_size),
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

        let pipeline = self.pipeline_for_format(&device.device, params.format);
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
        pass.set_pipeline(pipeline.as_pipeline());
        pass.set_bind_group(0, &bg, &[dynamic_offset]);
        pass.draw(0..3, 0..1);
    }

    #[expect(clippy::too_many_arguments, reason = "internal pyramid helper")]
    fn encode_pyramid(
        &self,
        device: &Device,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        src_width_px: u32,
        src_height_px: u32,
        pyramid: &[PyramidTarget],
        schedule: BlurSchedule,
        format: wgpu::TextureFormat,
    ) {
        assert!(!pyramid.is_empty());
        assert_eq!(pyramid.len(), schedule.levels as usize);

        // Downsample chain: src -> L0 -> L1 -> ... -> L_{k-1}.
        let mut prev_view = src_view;
        let mut prev_w = src_width_px;
        let mut prev_h = src_height_px;
        for level in pyramid {
            self.encode_pass(
                device,
                encoder,
                prev_view,
                &level.view,
                BlurPassParams {
                    src_width_px: prev_w,
                    src_height_px: prev_h,
                    offset: schedule.offset,
                    mode: KawaseMode::Downsample,
                    format,
                    bright_threshold: 0.0,
                    premultiplied: false,
                },
            );
            prev_view = &level.view;
            prev_w = level.width_px;
            prev_h = level.height_px;
        }

        // Upsample chain back to dst_view (or stop at half-res when half_res_output is set).
        let stop_index = if schedule.half_res_output && pyramid.len() >= 2 {
            1
        } else {
            0
        };
        for idx in (stop_index..pyramid.len()).rev() {
            let src_level = &pyramid[idx];
            let target_view = if idx == stop_index {
                dst_view
            } else {
                &pyramid[idx - 1].view
            };
            self.encode_pass(
                device,
                encoder,
                &src_level.view,
                target_view,
                BlurPassParams {
                    src_width_px: src_level.width_px,
                    src_height_px: src_level.height_px,
                    offset: schedule.offset,
                    mode: KawaseMode::Upsample,
                    format,
                    bright_threshold: 0.0,
                    premultiplied: false,
                },
            );
        }
    }

    fn write_uniform_slot(&self, queue: &wgpu::Queue, uniforms: BlurUniforms) -> u32 {
        let slot = self.next_slot.fetch_add(1, Ordering::Relaxed) % UNIFORM_SLOTS_MAX;
        let byte_offset = u64::from(slot) * u64::from(self.uniform_stride);
        queue.write_buffer(
            &self.uniform_buffer,
            byte_offset,
            bytemuck::bytes_of(&uniforms),
        );
        slot * self.uniform_stride
    }

    fn pipeline_for_format(
        &self,
        dev: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> PipelineRef<'_> {
        match format {
            wgpu::TextureFormat::Rgba8Unorm => PipelineRef::Borrowed(&self.pipe_rgba8),
            wgpu::TextureFormat::Bgra8Unorm => PipelineRef::Borrowed(&self.pipe_bgra8),
            wgpu::TextureFormat::Rgba16Float => PipelineRef::Borrowed(&self.pipe_rgba16f),
            other => PipelineRef::Owned(create_blur_pipeline(
                dev,
                &self.pipeline_layout,
                &self.shader,
                other,
            )),
        }
    }
}

fn allocate_pyramid(
    dev: &wgpu::Device,
    width_px: u32,
    height_px: u32,
    levels: u32,
    format: wgpu::TextureFormat,
) -> Vec<PyramidTarget> {
    assert!(levels >= 1);
    assert!(levels <= MAX_PYRAMID_LEVELS);
    let mut targets = Vec::with_capacity(levels as usize);
    let mut cur_w = width_px;
    let mut cur_h = height_px;
    for _ in 0..levels {
        cur_w = (cur_w / 2).max(1);
        cur_h = (cur_h / 2).max(1);
        let texture = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani-blur-pyramid"),
            size: wgpu::Extent3d {
                width: cur_w,
                height: cur_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        targets.push(PyramidTarget {
            _texture: texture,
            view,
            width_px: cur_w,
            height_px: cur_h,
        });
    }
    targets
}

fn create_blur_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("mani-blur-pipe"),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn readback_rgba8(
        device: &Device,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let bytes_per_pixel = 4u32;
        let unpadded_row = width * bytes_per_pixel;
        let padded_row = align_up(unpadded_row, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buf_size = u64::from(padded_row) * u64::from(height);

        let staging = device.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-blur-readback"),
            size: buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test-blur-readback-enc"),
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
            let end = start + (unpadded_row as usize);
            out.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        staging.unmap();
        out
    }

    #[test]
    fn blur_schedule_is_smooth_and_monotonic_across_level_boundaries() {
        let zero = compute_blur_schedule(512, 512, BlurOptions::new(0.0));
        assert_eq!(zero.levels, 0);
        assert_eq!(zero.offset, 0.0);

        let neg = compute_blur_schedule(512, 512, BlurOptions::new(-4.0));
        assert_eq!(neg.levels, 0);

        let mut prev_sigma = 0.0f32;
        let mut max_level_seen = 0u32;
        for step in 1..=256 {
            let radius = (step as f32) * 0.5;
            let sched = compute_blur_schedule(512, 512, BlurOptions::new(radius));
            assert!((1..=MAX_PYRAMID_LEVELS).contains(&sched.levels));
            max_level_seen = max_level_seen.max(sched.levels);

            let sigma = LEVEL_SCALES[(sched.levels - 1) as usize] * sched.offset;
            assert!(
                sigma >= prev_sigma - 1e-4,
                "blur width regressed at radius {radius}: {sigma} < {prev_sigma}"
            );
            if step > 2 {
                let delta = sigma - prev_sigma;
                assert!(
                    delta <= 0.2,
                    "blur width jumped at radius {radius}: delta={delta}"
                );
            }
            prev_sigma = sigma;
        }
        assert_eq!(max_level_seen, MAX_PYRAMID_LEVELS);

        let small = compute_blur_schedule(4, 4, BlurOptions::new(64.0));
        assert_eq!(small.levels, 2);

        let half_opts = BlurOptions {
            radius_px: 20.0,
            format: wgpu::TextureFormat::Rgba8Unorm,
            half_res_threshold: Some(12.0),
        };
        assert_eq!(half_opts.output_size(100, 80), (50, 40));
    }

    #[test]
    fn kawase_blur_softens_sharp_edge_into_smooth_gradient_on_gpu() {
        let Ok(device) = Device::new() else {
            return;
        };
        let blur = KawaseBlur::new(&device);
        let width = 64u32;
        let height = 64u32;

        // Sharp vertical edge: left half 255, right half 0.
        let mut src_pixels = vec![0u8; (width * height * 4) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 4) as usize;
                let v = if x < width / 2 { 255u8 } else { 0u8 };
                src_pixels[idx] = v;
                src_pixels[idx + 1] = v;
                src_pixels[idx + 2] = v;
                src_pixels[idx + 3] = 255;
            }
        }

        let src_tex = device.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-blur-src"),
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
                texture: &src_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &src_pixels,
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
        let src_view = src_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Blur with radius 16px and read back the middle row.
        let blurred = blur.blur(&device, &src_view, width, height, BlurOptions::new(16.0));
        assert_eq!(blurred.width_px, width);
        assert_eq!(blurred.height_px, height);
        let pixels = readback_rgba8(&device, &blurred.texture, width, height);

        let mid_y = height / 2;
        let row: Vec<u8> = (0..width)
            .map(|x| pixels[((mid_y * width + x) * 4) as usize])
            .collect();

        assert!(
            row[2] > 220,
            "far left should remain bright, got {}",
            row[2]
        );
        assert!(
            row[61] < 35,
            "far right should remain dark, got {}",
            row[61]
        );
        assert!(
            (80..=175).contains(&row[32]),
            "edge center should be mid-tone, got {}",
            row[32]
        );

        let mut intermediate_count = 0usize;
        for pair in row.windows(2) {
            assert!(
                pair[1] <= pair[0].saturating_add(2),
                "blur gradient should be monotonically non-increasing across 255->0 edge: {row:?}"
            );
            if pair[0] > 20 && pair[0] < 235 {
                intermediate_count += 1;
            }
        }
        assert!(
            intermediate_count >= 8,
            "expected smooth gradient across edge, got only {intermediate_count} mid pixels"
        );

        // Zero radius preserves the sharp edge without blurring.
        let sharp = blur.blur(&device, &src_view, width, height, BlurOptions::new(0.0));
        let sharp_pixels = readback_rgba8(&device, &sharp.texture, width, height);
        assert_eq!(sharp_pixels[((mid_y * width + 31) * 4) as usize], 255);
        assert_eq!(sharp_pixels[((mid_y * width + 32) * 4) as usize], 0);

        // Rgba16Float + half-res threshold succeeds cleanly on GPU.
        let hdr_half = blur.blur(
            &device,
            &src_view,
            width,
            height,
            BlurOptions {
                radius_px: 24.0,
                format: wgpu::TextureFormat::Rgba16Float,
                half_res_threshold: Some(12.0),
            },
        );
        assert_eq!(hdr_half.width_px, width / 2);
        assert_eq!(hdr_half.height_px, height / 2);
        assert_eq!(hdr_half.format, wgpu::TextureFormat::Rgba16Float);
        device.wait_idle();
    }
}
