use bytemuck::{Pod, Zeroable};
use thiserror::Error;

use crate::core::surface::AlphaMode;
use crate::gpu::buffer::DynamicBuffer;
use crate::gpu::device::{Device, GpuError, SurfaceTarget};
use crate::ui::atlas::Atlas;
use crate::ui::draw_list::{CustomQuadMeta, MAX_UI_QUADS, UiLayer, UiQuad};
pub use crate::ui::draw_list::UiShaderId;

const WGSL_UI_QUAD: &str = include_str!("../shaders/ui_quad.wgsl");
const WGSL_UI_CUSTOM_TEMPLATE: &str = include_str!("../shaders/ui_custom_template.wgsl");
const USER_SHADER_MARKER: &str = "// __USER_UI_SHADER__";
const MAX_CUSTOM_SHADERS: usize = 256;

#[derive(Debug, Error)]
pub enum UiShaderError {
    #[error("UI shader source is empty")]
    EmptySource,
    #[error("maximum number of custom UI shaders ({MAX_CUSTOM_SHADERS}) reached")]
    TooManyShaders,
    #[error("UI shader compilation failed: {0}")]
    Validation(String),
}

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

struct OwnedUiShader {
    pipe_straight: wgpu::RenderPipeline,
    pipe_premul: wgpu::RenderPipeline,
}

struct CustomShaderSlot {
    generation: u32,
    entry: Option<OwnedUiShader>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PlannedRun {
    start: u32,
    count: u32,
    shader_id: Option<UiShaderId>,
    tex_slot: u32,
}

struct DrawRun {
    start: u32,
    count: u32,
    shader_id: Option<UiShaderId>,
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
    pipeline_layout: wgpu::PipelineLayout,
    bg: wgpu::BindGroup,
    pipe_straight: wgpu::RenderPipeline,
    pipe_premul: wgpu::RenderPipeline,
    quad_buffer: DynamicBuffer<UiQuad>,
    planned_runs: Vec<PlannedRun>,
    draw_runs: Vec<DrawRun>,
    custom_shaders: Vec<CustomShaderSlot>,
    time_sec: f32,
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

        let pipeline_layout = device
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mani-ui-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });

        let shader = device
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("mani-ui-quad"),
                source: wgpu::ShaderSource::Wgsl(WGSL_UI_QUAD.into()),
            });
        let pipe_straight =
            create_ui_pipeline_from_module(&device.device, &pipeline_layout, &shader, AlphaMode::Opaque);
        let pipe_premul = create_ui_pipeline_from_module(
            &device.device,
            &pipeline_layout,
            &shader,
            AlphaMode::Premultiplied,
        );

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
            pipeline_layout,
            bg,
            pipe_straight,
            pipe_premul,
            quad_buffer,
            planned_runs: Vec::new(),
            draw_runs: Vec::new(),
            custom_shaders: Vec::new(),
            time_sec: 0.0,
        }
    }

    /// Compiles and registers a custom fragment shader spliced into the UI quad template.
    ///
    /// The WGSL source must define `fn ui_shader(in: UiShaderInput) -> vec4<f32>` returning
    /// straight-alpha RGBA. Validation errors are returned instead of panicking.
    pub fn register_shader(
        &mut self,
        device: &Device,
        wgsl_source: &str,
    ) -> Result<UiShaderId, UiShaderError> {
        if wgsl_source.trim().is_empty() {
            return Err(UiShaderError::EmptySource);
        }

        let composed = compose_custom_ui_wgsl(wgsl_source);
        let entry = compile_custom_ui_shader(&device.device, &self.pipeline_layout, &composed)?;

        if let Some((idx, slot)) = self
            .custom_shaders
            .iter_mut()
            .enumerate()
            .find(|(_, slot)| slot.entry.is_none())
        {
            slot.entry = Some(entry);
            return Ok(UiShaderId {
                index: idx as u32,
                generation: slot.generation,
            });
        }

        if self.custom_shaders.len() >= MAX_CUSTOM_SHADERS {
            return Err(UiShaderError::TooManyShaders);
        }
        let index = self.custom_shaders.len() as u32;
        self.custom_shaders.push(CustomShaderSlot {
            generation: 1,
            entry: Some(entry),
        });
        Ok(UiShaderId {
            index,
            generation: 1,
        })
    }

    /// Removes a previously registered custom UI shader. Returns false if the ID is invalid or stale.
    pub fn unregister_shader(&mut self, id: UiShaderId) -> bool {
        if !id.is_valid() {
            return false;
        }
        let Some(slot) = self.custom_shaders.get_mut(id.index as usize) else {
            return false;
        };
        if slot.generation != id.generation || slot.entry.is_none() {
            return false;
        }
        slot.entry = None;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        true
    }

    /// Sets elapsed time in seconds exposed as `in.time` in custom UI shaders.
    pub fn set_time(&mut self, time_sec: f32) {
        self.time_sec = time_sec;
    }

    fn resolve_shader_pipeline(
        &self,
        id: UiShaderId,
        alpha_mode: AlphaMode,
    ) -> Option<&wgpu::RenderPipeline> {
        if !id.is_valid() {
            return None;
        }
        let slot = self.custom_shaders.get(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        let entry = slot.entry.as_ref()?;
        Some(match alpha_mode {
            AlphaMode::Premultiplied => &entry.pipe_premul,
            AlphaMode::Opaque => &entry.pipe_straight,
        })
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
        let custom_quads = ui_layer.draw_list.custom_quads();
        if ext_views.is_empty() && custom_quads.is_empty() {
            self.draw_runs.push(DrawRun {
                start: 0,
                count,
                shader_id: None,
                external_bg: None,
            });
            return count;
        }

        collect_run_spans(&quads[..count as usize], custom_quads, &mut self.planned_runs);
        for i in 0..self.planned_runs.len() {
            let run = self.planned_runs[i];
            self.append_run(device, run, ext_views);
        }
        count
    }

    fn append_run(
        &mut self,
        device: &Device,
        run: PlannedRun,
        ext_views: &[wgpu::TextureView],
    ) {
        let external_bg = if run.tex_slot > 0 && (run.tex_slot as usize) <= ext_views.len() {
            Some(create_bind_group(
                &device.device,
                &self.bgl,
                &self.uniform_buffer,
                &self.glyph_tex.view,
                &ext_views[(run.tex_slot - 1) as usize],
                &self.sampler,
            ))
        } else {
            None
        };
        self.draw_runs.push(DrawRun {
            start: run.start,
            count: run.count,
            shader_id: run.shader_id,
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
            viewport: [
                width_px.max(1) as f32,
                height_px.max(1) as f32,
                premul_flag,
                self.time_sec,
            ],
        };
        device
            .queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let Some(qbuf) = self.quad_buffer.buffer() else {
            return;
        };
        let default_pipe = match alpha_mode {
            AlphaMode::Premultiplied => &self.pipe_premul,
            AlphaMode::Opaque => &self.pipe_straight,
        };
        let byte_len = (quad_count as u64) * (std::mem::size_of::<UiQuad>() as u64);
        pass.set_vertex_buffer(0, qbuf.slice(0..byte_len));

        if self.draw_runs.is_empty() {
            pass.set_pipeline(default_pipe);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.draw(0..6, 0..quad_count);
            return;
        }

        let mut active_shader: Option<Option<UiShaderId>> = None;
        for run in &self.draw_runs {
            let pipe = match run.shader_id {
                None => default_pipe,
                Some(id) => match self.resolve_shader_pipeline(id, alpha_mode) {
                    Some(custom_pipe) => custom_pipe,
                    None => continue,
                },
            };
            if active_shader != Some(run.shader_id) {
                pass.set_pipeline(pipe);
                active_shader = Some(run.shader_id);
            }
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

fn quad_run_key(
    quad_index: usize,
    quad: &UiQuad,
    custom_quads: &[CustomQuadMeta],
    custom_cursor: &mut usize,
) -> (Option<UiShaderId>, u32) {
    while custom_quads
        .get(*custom_cursor)
        .is_some_and(|meta| (meta.quad_index as usize) < quad_index)
    {
        *custom_cursor += 1;
    }
    if let Some(meta) = custom_quads.get(*custom_cursor)
        && (meta.quad_index as usize) == quad_index
    {
        *custom_cursor += 1;
        return (Some(meta.shader_id), meta.tex_slot);
    }
    (None, quad_tex_slot(quad))
}

fn collect_run_spans(
    quads: &[UiQuad],
    custom_quads: &[CustomQuadMeta],
    out: &mut Vec<PlannedRun>,
) {
    out.clear();
    if quads.is_empty() {
        return;
    }

    let mut custom_cursor = 0usize;
    let mut run_start = 0u32;
    let (mut run_shader, mut run_slot) =
        quad_run_key(0, &quads[0], custom_quads, &mut custom_cursor);

    for (i, quad) in quads.iter().enumerate().skip(1) {
        let (shader, slot) = quad_run_key(i, quad, custom_quads, &mut custom_cursor);
        if shader != run_shader || slot != run_slot {
            out.push(PlannedRun {
                start: run_start,
                count: (i as u32) - run_start,
                shader_id: run_shader,
                tex_slot: run_slot,
            });
            run_start = i as u32;
            run_shader = shader;
            run_slot = slot;
        }
    }

    out.push(PlannedRun {
        start: run_start,
        count: (quads.len() as u32) - run_start,
        shader_id: run_shader,
        tex_slot: run_slot,
    });
}

fn compose_custom_ui_wgsl(user_source: &str) -> String {
    assert!(WGSL_UI_CUSTOM_TEMPLATE.contains(USER_SHADER_MARKER));
    WGSL_UI_CUSTOM_TEMPLATE.replace(USER_SHADER_MARKER, user_source)
}

fn compile_custom_ui_shader(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    wgsl_source: &str,
) -> Result<OwnedUiShader, UiShaderError> {
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mani-ui-custom-shader"),
        source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
    });
    if let Some(err) = pollster::block_on(device.pop_error_scope()) {
        return Err(UiShaderError::Validation(err.to_string()));
    }

    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipe_straight = create_ui_pipeline_from_module(device, layout, &module, AlphaMode::Opaque);
    let pipe_premul =
        create_ui_pipeline_from_module(device, layout, &module, AlphaMode::Premultiplied);
    if let Some(err) = pollster::block_on(device.pop_error_scope()) {
        return Err(UiShaderError::Validation(err.to_string()));
    }

    Ok(OwnedUiShader {
        pipe_straight,
        pipe_premul,
    })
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

fn create_ui_pipeline_from_module(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    alpha_mode: AlphaMode,
) -> wgpu::RenderPipeline {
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
            module: shader,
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
            module: shader,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::draw_list::{RectDesc, ShaderQuadDesc, UiDrawList};

    const VALID_CUSTOM_WGSL: &str = r#"
fn ui_shader(in: UiShaderInput) -> vec4<f32> {
    let d = sdRoundedBox(in.local_pos, in.half_size, in.radii);
    let mask = smoothstep(0.5, -0.5, d);
    let wave = 0.5 + 0.5 * sin(in.uv.x * in.params.x + in.time);
    let tint = mix(in.color, in.extra, wave);
    return vec4<f32>(tint.rgb * in.tex_color.rgb, tint.a * mask);
}
"#;

    #[test]
    fn draw_runs_batch_by_shader_id_and_ignore_user_params_w() {
        let shader_a = UiShaderId {
            index: 0,
            generation: 1,
        };
        let shader_b = UiShaderId {
            index: 1,
            generation: 1,
        };

        let mut dl = UiDrawList::new();
        dl.add_rect(RectDesc {
            x: 0.0,
            y: 0.0,
            w: 10.0,
            h: 10.0,
            ..Default::default()
        });
        dl.add_rect(RectDesc {
            x: 12.0,
            y: 0.0,
            w: 10.0,
            h: 10.0,
            ..Default::default()
        });
        dl.add_shader_quad(ShaderQuadDesc {
            x: 0.0,
            y: 20.0,
            w: 30.0,
            h: 30.0,
            shader_id: shader_a,
            params: [1.0, 2.0, 3.0, 42.0],
            ..Default::default()
        });
        dl.add_shader_quad(ShaderQuadDesc {
            x: 40.0,
            y: 20.0,
            w: 30.0,
            h: 30.0,
            shader_id: shader_a,
            params: [4.0, 5.0, 6.0, 99.0],
            ..Default::default()
        });
        dl.add_shader_quad(ShaderQuadDesc {
            x: 80.0,
            y: 20.0,
            w: 30.0,
            h: 30.0,
            shader_id: shader_b,
            ..Default::default()
        });
        dl.add_rect(RectDesc {
            x: 0.0,
            y: 60.0,
            w: 10.0,
            h: 10.0,
            ..Default::default()
        });
        // Invalid shader ID must be ignored without shifting metadata indices.
        dl.add_shader_quad(ShaderQuadDesc {
            x: 20.0,
            y: 60.0,
            w: 10.0,
            h: 10.0,
            shader_id: UiShaderId::default(),
            ..Default::default()
        });

        let mut runs = Vec::new();
        collect_run_spans(dl.slice(), dl.custom_quads(), &mut runs);
        assert_eq!(
            runs,
            vec![
                PlannedRun {
                    start: 0,
                    count: 2,
                    shader_id: None,
                    tex_slot: 0,
                },
                PlannedRun {
                    start: 2,
                    count: 2,
                    shader_id: Some(shader_a),
                    tex_slot: 0,
                },
                PlannedRun {
                    start: 4,
                    count: 1,
                    shader_id: Some(shader_b),
                    tex_slot: 0,
                },
                PlannedRun {
                    start: 5,
                    count: 1,
                    shader_id: None,
                    tex_slot: 0,
                },
            ]
        );
    }

    #[test]
    fn custom_shader_registration_validation_and_batching_on_gpu() {
        let Ok(device) = Device::new() else {
            return;
        };
        let mut renderer = UiRenderer::new(&device);

        assert!(matches!(
            renderer.register_shader(&device, "   "),
            Err(UiShaderError::EmptySource)
        ));
        assert!(matches!(
            renderer.register_shader(&device, "fn ui_shader(in: UiShaderInput) -> vec4<f32> { broken }"),
            Err(UiShaderError::Validation(_))
        ));
        assert!(matches!(
            renderer.register_shader(&device, "fn wrong_name() -> f32 { return 1.0; }"),
            Err(UiShaderError::Validation(_))
        ));

        let id_a = renderer
            .register_shader(&device, VALID_CUSTOM_WGSL)
            .expect("valid custom UI shader should compile");
        assert!(id_a.is_valid());

        assert!(renderer.unregister_shader(id_a));
        assert!(!renderer.unregister_shader(id_a));
        assert!(renderer.resolve_shader_pipeline(id_a, AlphaMode::Opaque).is_none());

        let id_reloaded = renderer
            .register_shader(&device, VALID_CUSTOM_WGSL)
            .expect("reloaded custom UI shader should reuse freed slot");
        assert_eq!(id_reloaded.index, id_a.index);
        assert_ne!(id_reloaded.generation, id_a.generation);
        assert!(renderer.resolve_shader_pipeline(id_a, AlphaMode::Opaque).is_none());
        assert!(
            renderer
                .resolve_shader_pipeline(id_reloaded, AlphaMode::Premultiplied)
                .is_some()
        );

        let tex = device.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-ui-ext-tex"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let tex_view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut dl = UiDrawList::new();
        dl.add_shader_quad(ShaderQuadDesc {
            x: 0.0,
            y: 0.0,
            w: 32.0,
            h: 32.0,
            shader_id: id_reloaded,
            params: [6.0, 0.0, 0.0, 1.0],
            ..Default::default()
        });
        dl.add_shader_quad(ShaderQuadDesc {
            x: 32.0,
            y: 0.0,
            w: 32.0,
            h: 32.0,
            shader_id: id_reloaded,
            params: [6.0, 0.0, 0.0, 2.0],
            ..Default::default()
        });
        dl.add_shader_quad(ShaderQuadDesc {
            x: 0.0,
            y: 32.0,
            w: 32.0,
            h: 32.0,
            shader_id: id_reloaded,
            texture: Some(tex_view.clone()),
            ..Default::default()
        });
        dl.add_shader_quad(ShaderQuadDesc {
            x: 32.0,
            y: 32.0,
            w: 32.0,
            h: 32.0,
            shader_id: id_reloaded,
            texture: Some(tex_view),
            ..Default::default()
        });

        let target = device.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-ui-target"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Device::swapchain_format(),
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

        renderer.set_time(1.25);
        let layer = UiLayer {
            draw_list: &dl,
            fonts: None,
            svgs: None,
        };
        renderer.render_to_view(
            &device,
            &target_view,
            64,
            64,
            layer,
            [0.0, 0.0, 0.0, 0.0],
            AlphaMode::Premultiplied,
        );
        assert_eq!(renderer.draw_runs.len(), 2);
        assert_eq!(renderer.draw_runs[0].count, 2);
        assert!(renderer.draw_runs[0].external_bg.is_none());
        assert_eq!(renderer.draw_runs[1].count, 2);
        assert!(renderer.draw_runs[1].external_bg.is_some());
    }
}
