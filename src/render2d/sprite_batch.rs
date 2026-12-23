use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};

use crate::core::color::LinearColor;
use crate::core::surface::AlphaMode;
use crate::gpu::buffer::DynamicBuffer;
use crate::gpu::device::{Device, GpuError, SurfaceTarget};
use crate::gpu::texture::GpuTexture;
use crate::scene::camera::Camera2D;

const WGSL_SPRITE2D: &str = include_str!("../shaders/sprite2d.wgsl");

pub const MAX_SPRITES_PER_FRAME: u32 = 65536;

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SamplerFilter {
    #[default]
    Linear = 0,
    Nearest = 1,
}

#[derive(Copy, Clone, Debug)]
pub struct SpriteDesc {
    pub position: [f32; 2],
    pub size: [f32; 2],
    pub scale: [f32; 2],
    pub pivot: [f32; 2],
    pub rotation_rad: f32,
    pub uv_rect: [f32; 4],
    pub flip_x: bool,
    pub flip_y: bool,
    pub tint: LinearColor,
    pub filter: SamplerFilter,
}

impl Default for SpriteDesc {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0],
            size: [1.0, 1.0],
            scale: [1.0, 1.0],
            pivot: [0.0, 0.0],
            rotation_rad: 0.0,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            flip_x: false,
            flip_y: false,
            tint: LinearColor::WHITE,
            filter: SamplerFilter::Linear,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SpriteInstance {
    pub pos_size: [f32; 4],
    pub pivot_rot_flip: [f32; 4],
    pub uv_rect: [f32; 4],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct SpriteUniforms {
    view_proj: [f32; 16],
    params: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<SpriteInstance>() == 64);
    assert!(std::mem::size_of::<SpriteUniforms>() == 80);
};

#[derive(Clone)]
pub struct BatchRun {
    pub texture_id: u64,
    pub texture_view: Option<wgpu::TextureView>,
    pub filter: SamplerFilter,
    pub first_instance: u32,
    pub instance_count: u32,
}

/// CPU-side sprite batch recorder merging consecutive sprites sharing texture and sampler.
#[derive(Default)]
pub struct SpriteList {
    pub instances: Vec<SpriteInstance>,
    pub batches: Vec<BatchRun>,
}

impl SpriteList {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.instances.clear();
        self.batches.clear();
    }

    pub fn draw(&mut self, texture: &GpuTexture, desc: SpriteDesc) {
        self.draw_view(texture.id, Some(texture.view.clone()), desc);
    }

    pub fn draw_view(
        &mut self,
        texture_id: u64,
        texture_view: Option<wgpu::TextureView>,
        desc: SpriteDesc,
    ) {
        if self.instances.len() >= MAX_SPRITES_PER_FRAME as usize {
            return;
        }
        let scaled_w = desc.size[0] * desc.scale[0];
        let scaled_h = desc.size[1] * desc.scale[1];
        if scaled_w == 0.0 || scaled_h == 0.0 {
            return;
        }

        let mut flip_bits = 0u32;
        if desc.flip_x {
            flip_bits |= 1;
        }
        if desc.flip_y {
            flip_bits |= 2;
        }

        let idx = self.instances.len() as u32;
        self.instances.push(SpriteInstance {
            pos_size: [desc.position[0], desc.position[1], scaled_w, scaled_h],
            pivot_rot_flip: [
                desc.pivot[0],
                desc.pivot[1],
                desc.rotation_rad,
                flip_bits as f32,
            ],
            uv_rect: desc.uv_rect,
            color: desc.tint.to_array(),
        });

        if let Some(last) = self.batches.last_mut()
            && last.texture_id == texture_id
            && last.filter == desc.filter
        {
            last.instance_count += 1;
            return;
        }

        self.batches.push(BatchRun {
            texture_id,
            texture_view,
            filter: desc.filter,
            first_instance: idx,
            instance_count: 1,
        });
    }
}

/// Computes a column-major view-projection matrix matching `Camera2D::world_to_screen`.
pub fn camera_view_proj_matrix(camera: Camera2D, viewport_w: f32, viewport_h: f32) -> [f32; 16] {
    let safe_w = viewport_w.max(1.0);
    let safe_h = viewport_h.max(1.0);
    let (s, c) = (-camera.rotation_rad).sin_cos();
    let sx = (2.0 * camera.zoom) / safe_w;
    let sy = (-2.0 * camera.zoom) / safe_h;
    let px = camera.position.x;
    let py = camera.position.y;

    [
        sx * c,
        sy * s,
        0.0,
        0.0,
        -sx * s,
        sy * c,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        -sx * (c * px - s * py),
        -sy * (s * px + c * py),
        0.0,
        1.0,
    ]
}

/// Evaluates the world-space position of a normalized sprite corner in [0, 1]^2.
pub fn transform_sprite_corner(desc: SpriteDesc, corner: [f32; 2]) -> [f32; 2] {
    let local_x = (corner[0] - desc.pivot[0]) * (desc.size[0] * desc.scale[0]);
    let local_y = (corner[1] - desc.pivot[1]) * (desc.size[1] * desc.scale[1]);
    let (sin_r, cos_r) = desc.rotation_rad.sin_cos();
    [
        desc.position[0] + local_x * cos_r - local_y * sin_r,
        desc.position[1] + local_x * sin_r + local_y * cos_r,
    ]
}

const SPRITE_UNIFORM_STRIDE: u64 = 256;
const SPRITE_UNIFORM_SLOTS: u32 = 16;

/// Instanced 2D sprite batch renderer.
pub struct SpriteBatch {
    pub list: SpriteList,
    sampler_linear: wgpu::Sampler,
    sampler_nearest: wgpu::Sampler,
    uniform_buffer: wgpu::Buffer,
    uniform_slot: u32,
    bgl: wgpu::BindGroupLayout,
    pipe_straight: wgpu::RenderPipeline,
    pipe_premul: wgpu::RenderPipeline,
    instance_buffer: DynamicBuffer<SpriteInstance>,
    bind_groups: HashMap<(u64, SamplerFilter), wgpu::BindGroup>,
}

impl SpriteBatch {
    pub fn new(device: &Device) -> Self {
        let sampler_linear = device.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mani-sprite-linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let sampler_nearest = device.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mani-sprite-nearest"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let uniform_buffer = device.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani-sprite-uniforms"),
            size: SPRITE_UNIFORM_STRIDE * u64::from(SPRITE_UNIFORM_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = device
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mani-sprite-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: std::num::NonZeroU64::new(
                                std::mem::size_of::<SpriteUniforms>() as u64,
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

        let layout = device
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mani-sprite-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });

        let pipe_straight = create_sprite_pipeline(&device.device, &layout, AlphaMode::Opaque);
        let pipe_premul = create_sprite_pipeline(&device.device, &layout, AlphaMode::Premultiplied);

        let mut instance_buffer =
            DynamicBuffer::new(wgpu::BufferUsages::VERTEX, Some("mani-sprite2d-instances"));
        instance_buffer.ensure_capacity(device, 512);

        Self {
            list: SpriteList::new(),
            sampler_linear,
            sampler_nearest,
            uniform_buffer,
            uniform_slot: 0,
            bgl,
            pipe_straight,
            pipe_premul,
            instance_buffer,
            bind_groups: HashMap::new(),
        }
    }

    pub fn invalidate_bind_groups(&mut self) {
        self.bind_groups.clear();
    }

    pub fn begin(&mut self) {
        self.list.clear();
    }

    pub fn draw(&mut self, texture: &GpuTexture, desc: SpriteDesc) {
        self.list.draw(texture, desc);
    }

    pub fn prepare(&mut self, device: &Device) -> u32 {
        if self.list.instances.is_empty() {
            return 0;
        }
        self.instance_buffer.upload(device, &self.list.instances);
        self.list.instances.len() as u32
    }

    pub fn draw_pass<'a>(
        &'a mut self,
        device: &Device,
        pass: &mut wgpu::RenderPass<'a>,
        width_px: u32,
        height_px: u32,
        camera: Camera2D,
        alpha_mode: AlphaMode,
    ) {
        if self.list.instances.is_empty() {
            return;
        }
        let premul_flag = if alpha_mode == AlphaMode::Premultiplied {
            1.0
        } else {
            0.0
        };
        let uniforms = SpriteUniforms {
            view_proj: camera_view_proj_matrix(
                camera,
                width_px.max(1) as f32,
                height_px.max(1) as f32,
            ),
            params: [premul_flag, 0.0, 0.0, 0.0],
        };
        let slot = self.uniform_slot;
        self.uniform_slot = (self.uniform_slot + 1) % SPRITE_UNIFORM_SLOTS;
        let dynamic_offset = slot * (SPRITE_UNIFORM_STRIDE as u32);
        device.queue.write_buffer(
            &self.uniform_buffer,
            u64::from(dynamic_offset),
            bytemuck::bytes_of(&uniforms),
        );

        for batch in &self.list.batches {
            let key = (batch.texture_id, batch.filter);
            if !self.bind_groups.contains_key(&key)
                && let Some(view) = &batch.texture_view
            {
                let sampler = match batch.filter {
                    SamplerFilter::Linear => &self.sampler_linear,
                    SamplerFilter::Nearest => &self.sampler_nearest,
                };
                let bg = device.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mani-sprite-bg"),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &self.uniform_buffer,
                                offset: 0,
                                size: std::num::NonZeroU64::new(
                                    std::mem::size_of::<SpriteUniforms>() as u64,
                                ),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                    ],
                });
                self.bind_groups.insert(key, bg);
            }
        }

        let Some(vbuf) = self.instance_buffer.buffer() else {
            return;
        };
        let pipe = match alpha_mode {
            AlphaMode::Premultiplied => &self.pipe_premul,
            AlphaMode::Opaque => &self.pipe_straight,
        };
        pass.set_pipeline(pipe);
        let byte_len =
            (self.list.instances.len() as u64) * (std::mem::size_of::<SpriteInstance>() as u64);
        pass.set_vertex_buffer(0, vbuf.slice(0..byte_len));

        for batch in &self.list.batches {
            if let Some(bg) = self.bind_groups.get(&(batch.texture_id, batch.filter)) {
                pass.set_bind_group(0, bg, &[dynamic_offset]);
                pass.draw(0..6, batch.first_instance..batch.first_instance + batch.instance_count);
            }
        }
    }

    pub fn render_to_surface(
        &mut self,
        device: &Device,
        target: &mut SurfaceTarget,
        camera: Camera2D,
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
            camera,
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
        camera: Camera2D,
        clear_color: [f32; 4],
        alpha_mode: AlphaMode,
    ) {
        self.prepare(device);
        let mut encoder = device
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mani-sprite-encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mani-sprite-pass"),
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
            self.draw_pass(device, &mut pass, width_px, height_px, camera, alpha_mode);
        }
        device.queue.submit(std::iter::once(encoder.finish()));
    }
}

fn create_sprite_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    alpha_mode: AlphaMode,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mani-sprite2d"),
        source: wgpu::ShaderSource::Wgsl(WGSL_SPRITE2D.into()),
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
    ];

    let blend = match alpha_mode {
        AlphaMode::Premultiplied => wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        AlphaMode::Opaque => wgpu::BlendState::ALPHA_BLENDING,
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("mani-sprite2d-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<SpriteInstance>() as u64,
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

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn sprite_list_merges_consecutive_batches_and_splits_on_change() {
        let mut list = SpriteList::new();
        list.draw_view(
            1,
            None,
            SpriteDesc {
                position: [0.0, 0.0],
                size: [32.0, 32.0],
                filter: SamplerFilter::Linear,
                ..Default::default()
            },
        );
        list.draw_view(
            1,
            None,
            SpriteDesc {
                position: [32.0, 0.0],
                size: [32.0, 32.0],
                filter: SamplerFilter::Linear,
                ..Default::default()
            },
        );
        list.draw_view(
            1,
            None,
            SpriteDesc {
                position: [64.0, 0.0],
                size: [32.0, 32.0],
                filter: SamplerFilter::Nearest,
                ..Default::default()
            },
        );
        list.draw_view(
            2,
            None,
            SpriteDesc {
                position: [96.0, 0.0],
                size: [16.0, 16.0],
                scale: [2.0, 2.0],
                flip_x: true,
                flip_y: true,
                filter: SamplerFilter::Nearest,
                ..Default::default()
            },
        );

        assert_eq!(list.instances.len(), 4);
        assert_eq!(list.batches.len(), 3);
        assert_eq!(list.batches[0].instance_count, 2);
        assert_eq!(list.batches[1].instance_count, 1);
        assert_eq!(list.batches[2].instance_count, 1);

        let inst = list.instances[3];
        assert!((inst.pos_size[2] - 32.0).abs() < 1e-5);
        assert!((inst.pos_size[3] - 32.0).abs() < 1e-5);
        assert!((inst.pivot_rot_flip[3] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn camera2d_view_proj_matches_world_to_screen() {
        let cam = Camera2D {
            position: Vec2::new(120.0, -40.0),
            zoom: 1.75,
            rotation_rad: 0.4,
        };
        let mat = camera_view_proj_matrix(cam, 800.0, 600.0);
        let ndc_x = mat[0] * 210.0 + mat[4] * 55.0 + mat[12];
        let ndc_y = mat[1] * 210.0 + mat[5] * 55.0 + mat[13];

        let screen = cam.world_to_screen(210.0, 55.0, 800.0, 600.0);
        let expected_x = (screen.x / 800.0) * 2.0 - 1.0;
        let expected_y = 1.0 - (screen.y / 600.0) * 2.0;

        assert!((expected_x - ndc_x).abs() < 1e-4);
        assert!((expected_y - ndc_y).abs() < 1e-4);
    }

    #[test]
    fn sprite_corner_transform_rotates_around_pivot_with_scale() {
        let desc = SpriteDesc {
            position: [100.0, 200.0],
            size: [20.0, 10.0],
            scale: [2.0, 2.0],
            pivot: [0.5, 0.5],
            rotation_rad: FRAC_PI_2,
            ..Default::default()
        };
        let p = transform_sprite_corner(desc, [1.0, 0.0]);
        assert!((p[0] - 110.0).abs() < 1e-4);
        assert!((p[1] - 220.0).abs() < 1e-4);
    }
}
