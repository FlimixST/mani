use bytemuck::{Pod, Zeroable};

use crate::core::surface::AlphaMode;
use crate::gpu::buffer::DynamicBuffer;
use crate::gpu::device::{Device, GpuError, SurfaceTarget};
use crate::ui::atlas::Atlas;
use crate::ui::draw_list::{MAX_UI_QUADS, UiLayer, UiQuad};

const WGSL_UI_QUAD: &str = include_str!("../shaders/ui_quad.wgsl");

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct UiUniforms {
    viewport: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<UiUniforms>() == 16);

struct AtlasGpuTex {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
    source_ptr: usize,
    uploaded_version: u64,
}

struct DrawRun {
    start: u32,
    count: u32,
    external_bg: Option<wgpu::BindGroup>,
}

/// Standalone 2D UI renderer supporting straight and premultiplied alpha targets
/// and safe multi-window sharing of font/SVG atlases via monotonic version tracking.
pub struct UiRenderer {
    sampler: wgpu::Sampler,
    uniform_buffer: wgpu::Buffer,
    glyph_tex: AtlasGpuTex,
    icon_tex: AtlasGpuTex,
    bgl: wgpu::BindGroupLayout,
    bg: wgpu::BindGroup,
    pipe_straight: wgpu::RenderPipeline,
    pipe_premul: wgpu::RenderPipeline,
    quad_buffer: DynamicBuffer<UiQuad>,
    draw_runs: Vec<DrawRun>,
}

impl UiRenderer {
    pub fn new(device: &Device) -> Self {
        let sampler = device.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mani-ui-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let uniform_buffer = device.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani-ui-uniforms"),
            size: std::mem::size_of::<UiUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let glyph_tex = create_atlas_tex(device, 1, 1, wgpu::TextureFormat::R8Unorm, &[0u8], 1);
        let icon_tex = create_atlas_tex(
            device,
            1,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
            &[255, 255, 255, 255],
            4,
        );

        let bgl = device
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mani-ui-bgl"),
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
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let layout = device
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mani-ui-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });

        let pipe_straight = create_ui_pipeline(&device.device, &layout, AlphaMode::Opaque);
        let pipe_premul = create_ui_pipeline(&device.device, &layout, AlphaMode::Premultiplied);

        let mut quad_buffer =
            DynamicBuffer::new(wgpu::BufferUsages::VERTEX, Some("mani-ui-quads"));
        quad_buffer.ensure_capacity(device, 512);

        let bg = create_bind_group(
            &device.device,
            &bgl,
            &uniform_buffer,
            &glyph_tex.view,
            &icon_tex.view,
            &sampler,
        );

        Self {
            sampler,
            uniform_buffer,
            glyph_tex,
            icon_tex,
            bgl,
            bg,
            pipe_straight,
            pipe_premul,
            quad_buffer,
            draw_runs: Vec::new(),
        }
    }

    /// Uploads dirty atlas rows and quad vertex data. Returns the quad count to draw.
    pub fn prepare(&mut self, device: &Device, ui_layer: UiLayer<'_>) -> u32 {
        self.sync_atlases(device, &ui_layer);
        self.draw_runs.clear();

        let quads = ui_layer.draw_list.slice();
        let count = quads.len().min(MAX_UI_QUADS as usize) as u32;
        if count == 0 {
            return 0;
        }

        self.quad_buffer.upload(device, &quads[..count as usize]);
        let ext_views = &ui_layer.draw_list.external_views;
        if ext_views.is_empty() {
            self.draw_runs.push(DrawRun {
                start: 0,
                count,
                external_bg: None,
            });
            return count;
        }

        let mut run_start = 0u32;
        let mut run_slot = quad_tex_slot(&quads[0]);
        for (i, quad) in quads.iter().enumerate().take(count as usize).skip(1) {
            let slot = quad_tex_slot(quad);
            if slot != run_slot {
                self.append_run(device, run_start, (i as u32) - run_start, run_slot, ext_views);
                run_start = i as u32;
                run_slot = slot;
            }
        }
        self.append_run(device, run_start, count - run_start, run_slot, ext_views);
        count
    }

    fn append_run(
        &mut self,
        device: &Device,
        start: u32,
        count: u32,
        slot: u32,
        ext_views: &[wgpu::TextureView],
    ) {
        let external_bg = if slot > 0 && (slot as usize) <= ext_views.len() {
            Some(create_bind_group(
                &device.device,
                &self.bgl,
                &self.uniform_buffer,
                &self.glyph_tex.view,
                &ext_views[(slot - 1) as usize],
                &self.sampler,
            ))
        } else {
            None
        };
        self.draw_runs.push(DrawRun {
            start,
            count,
            external_bg,
        });
    }

    pub fn draw_pass<'a>(
        &'a self,
        device: &Device,
        pass: &mut wgpu::RenderPass<'a>,
        width_px: u32,
        height_px: u32,
        quad_count: u32,
        alpha_mode: AlphaMode,
    ) {
        if quad_count == 0 {
            return;
        }
        let premul_flag = if alpha_mode == AlphaMode::Premultiplied {
            1.0
        } else {
            0.0
        };
        let uniforms = UiUniforms {
            viewport: [width_px.max(1) as f32, height_px.max(1) as f32, premul_flag, 0.0],
        };
        device
            .queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let Some(qbuf) = self.quad_buffer.buffer() else {
            return;
        };
        let pipe = match alpha_mode {
            AlphaMode::Premultiplied => &self.pipe_premul,
            AlphaMode::Opaque => &self.pipe_straight,
        };
        pass.set_pipeline(pipe);
        let byte_len = (quad_count as u64) * (std::mem::size_of::<UiQuad>() as u64);
        pass.set_vertex_buffer(0, qbuf.slice(0..byte_len));

        if self.draw_runs.is_empty() {
            pass.set_bind_group(0, &self.bg, &[]);
            pass.draw(0..6, 0..quad_count);
            return;
        }

        for run in &self.draw_runs {
            let bg = run.external_bg.as_ref().unwrap_or(&self.bg);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..6, run.start..run.start + run.count);
        }
    }

    pub fn render_to_surface(
        &mut self,
        device: &Device,
        target: &mut SurfaceTarget,
        ui_layer: UiLayer<'_>,
        clear_color: [f32; 4],
    ) -> Result<(), GpuError> {
        let frame = target.acquire_frame(device)?;
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.render_to_view(
            device,
            &view,
            target.width_px,
            target.height_px,
            ui_layer,
            clear_color,
            target.alpha_mode,
        );
        frame.present();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_to_view(
        &mut self,
        device: &Device,
        back_buffer_view: &wgpu::TextureView,
        width_px: u32,
        height_px: u32,
        ui_layer: UiLayer<'_>,
        clear_color: [f32; 4],
        alpha_mode: AlphaMode,
    ) {
        let count = self.prepare(device, ui_layer);
        let mut encoder = device
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mani-ui-encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mani-ui-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: back_buffer_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: f64::from(clear_color[0]),
                            g: f64::from(clear_color[1]),
                            b: f64::from(clear_color[2]),
                            a: f64::from(clear_color[3]),
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            self.draw_pass(device, &mut pass, width_px, height_px, count, alpha_mode);
        }
        device.queue.submit(std::iter::once(encoder.finish()));
    }

    fn sync_atlases(&mut self, device: &Device, ui_layer: &UiLayer<'_>) {
        let mut rebuild_bg = false;
        if let Some(fonts) = ui_layer.fonts
            && sync_single_atlas(
                device,
                &mut self.glyph_tex,
                &fonts.atlas,
                wgpu::TextureFormat::R8Unorm,
            )
        {
            rebuild_bg = true;
        }
        if let Some(svgs) = ui_layer.svgs
            && sync_single_atlas(
                device,
                &mut self.icon_tex,
                &svgs.atlas,
                wgpu::TextureFormat::Rgba8Unorm,
            )
        {
            rebuild_bg = true;
        }
        if rebuild_bg {
            self.bg = create_bind_group(
                &device.device,
                &self.bgl,
                &self.uniform_buffer,
                &self.glyph_tex.view,
                &self.icon_tex.view,
                &self.sampler,
            );
        }
    }
}

fn quad_tex_slot(quad: &UiQuad) -> u32 {
    let raw = quad.params[3];
    if raw <= 0.5 {
        0
    } else {
        (raw + 0.5) as u32
    }
}

fn sync_single_atlas(
    device: &Device,
    dst: &mut AtlasGpuTex,
    src: &Atlas,
    format: wgpu::TextureFormat,
) -> bool {
    let src_ptr = src as *const Atlas as usize;
    if dst.width != src.width || dst.height != src.height {
        *dst = create_atlas_tex(
            device,
            src.width,
            src.height,
            format,
            &src.pixels,
            src.bytes_per_pixel,
        );
        dst.source_ptr = src_ptr;
        dst.uploaded_version = src.version;
        return true;
    }

    let uploaded_ver = if dst.source_ptr == src_ptr {
        dst.uploaded_version
    } else {
        0
    };
    let Some(band) = src.dirty_band_since(uploaded_ver) else {
        return false;
    };
    if band.y_max > band.y_min {
        let y0 = band.y_min;
        let rows = band.y_max.min(src.height) - y0;
        let row_bytes = (src.width as usize) * (src.bytes_per_pixel as usize);
        let start = (y0 as usize) * row_bytes;
        let end = start + (rows as usize) * row_bytes;
        device.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &dst.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: y0, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &src.pixels[start..end],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(src.width * src.bytes_per_pixel),
                rows_per_image: Some(rows),
            },
            wgpu::Extent3d {
                width: src.width,
                height: rows,
                depth_or_array_layers: 1,
            },
        );
    }
    dst.source_ptr = src_ptr;
    dst.uploaded_version = src.version;
    false
}

fn create_atlas_tex(
    device: &Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    pixels: &[u8],
    bytes_per_pixel: u32,
) -> AtlasGpuTex {
    let texture = device.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mani-ui-atlas"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let expected = (width as usize) * (height as usize) * (bytes_per_pixel as usize);
    device.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels[..expected],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * bytes_per_pixel),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    AtlasGpuTex {
        texture,
        view,
        width,
        height,
        source_ptr: 0,
        uploaded_version: 0,
    }
}

fn create_bind_group(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    glyph_view: &wgpu::TextureView,
    icon_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani-ui-bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(glyph_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(icon_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn create_ui_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    alpha_mode: AlphaMode,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mani-ui-quad"),
        source: wgpu::ShaderSource::Wgsl(WGSL_UI_QUAD.into()),
    });

    let attrs = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 16,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 32,
            shader_location: 2,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 48,
            shader_location: 3,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 64,
            shader_location: 4,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 80,
            shader_location: 5,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 96,
            shader_location: 6,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 112,
            shader_location: 7,
        },
    ];

    let blend = match alpha_mode {
        AlphaMode::Premultiplied => wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        AlphaMode::Opaque => wgpu::BlendState::ALPHA_BLENDING,
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("mani-ui-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<UiQuad>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &attrs,
            }],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: Device::swapchain_format(),
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}
