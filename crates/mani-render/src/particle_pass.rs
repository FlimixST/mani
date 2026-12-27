use std::num::NonZeroU64;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use mani_gpu::{
    BlendMode, FrameUniformRing, GpuContext, MsaaSamples, PipelineCache, RenderPipelineKey,
};
use mani_shader::{ShaderId, ShaderRegistry};

use crate::error::RenderError;

/// Billboard fragment mask shape encoded as an explicit `u32` uniform flag.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ParticleShape {
    #[default]
    Circle = 0,
    Soft = 1,
    Quad = 2,
    Ring = 3,
    Star = 4,
}

impl ParticleShape {
    #[inline]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Per-particle instance data (32 bytes, matching `mani_scene::GpuParticle` layout).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ParticleDrawInstance {
    pub position: [f32; 3],
    pub size: f32,
    pub color: [f32; 4],
}

const _: () = assert!(size_of::<ParticleDrawInstance>() == 32);

/// Alias for [`ParticleDrawInstance`].
pub type ParticleVertex = ParticleDrawInstance;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ParticleUniforms {
    view_proj: [[f32; 4]; 4],
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    shape_flags: [u32; 4],
}

const _: () = assert!(size_of::<ParticleUniforms>() == 112);

const PARTICLE_INSTANCE_ATTRS: [wgpu::VertexAttribute; 3] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 16,
        shader_location: 2,
    },
];

/// Vertex buffer layout for instanced [`ParticleDrawInstance`] streams.
pub fn particle_instance_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: u64::try_from(size_of::<ParticleDrawInstance>()).unwrap_or(32),
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &PARTICLE_INSTANCE_ATTRS,
    }
}

/// Camera-facing 3D instanced billboard particle pass.
///
/// Caches pipelines across arbitrary `TextureFormat`, `MsaaSamples`, and `BlendMode`
/// combinations (`AlphaStraight`, `Additive`, etc.).
#[derive(Debug)]
pub struct ParticlePass {
    shader_id: ShaderId,
    bgl: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    uniform_ring: FrameUniformRing,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    instance_cursor: usize,
    pipelines: PipelineCache<RenderPipelineKey>,
}

impl ParticlePass {
    pub fn new(ctx: &GpuContext, particle_shader: ShaderId) -> Result<Self, RenderError> {
        let device = ctx.device();
        let min_size = NonZeroU64::new(u64::try_from(size_of::<ParticleUniforms>()).unwrap_or(112));
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_particle_3d_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: min_size,
                },
                count: None,
            }],
        });

        let uniform_ring = FrameUniformRing::new(ctx, 4 * 1024);
        let bind_group = create_particle_bind_group(device, &bgl, &uniform_ring);
        let initial_cap = 256usize;
        let instance_buffer = create_particle_instance_buffer(device, initial_cap);

        Ok(Self {
            shader_id: particle_shader,
            bgl,
            bind_group,
            uniform_ring,
            instance_buffer,
            instance_capacity: initial_cap,
            instance_cursor: 0,
            pipelines: PipelineCache::new(),
        })
    }

    /// Resets per-frame dynamic uniform ring and instance append cursor. Call once at frame start.
    pub fn begin_frame(&mut self) {
        self.uniform_ring.reset();
        self.instance_cursor = 0;
    }

    pub fn invalidate_pipelines(&mut self) {
        self.pipelines.invalidate_all();
    }

    /// Returns a cached render pipeline for the requested target format, MSAA, and blend mode.
    pub fn get_or_create_pipeline(
        &mut self,
        ctx: &GpuContext,
        shaders: &ShaderRegistry,
        color_format: wgpu::TextureFormat,
        depth_format: Option<wgpu::TextureFormat>,
        msaa: MsaaSamples,
        blend: BlendMode,
    ) -> Result<Arc<wgpu::RenderPipeline>, RenderError> {
        let key = RenderPipelineKey {
            shader_id: self.shader_id.raw(),
            target_format: color_format,
            depth_format,
            msaa,
            blend,
            cull_mode: None,
        };
        let shader_id = self.shader_id;
        let bgl = &self.bgl;
        self.pipelines
            .get_or_create_render(key, || -> Result<_, RenderError> {
                let module = shaders.get_or_create_wgpu_module(ctx.device(), shader_id, &[])?;
                let layout = ctx
                    .device()
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("mani_particle_3d_layout"),
                        bind_group_layouts: &[bgl],
                        push_constant_ranges: &[],
                    });
                Ok(ctx
                    .device()
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("mani_particle_3d_pipeline"),
                        layout: Some(&layout),
                        vertex: wgpu::VertexState {
                            module: &module,
                            entry_point: Some("vs_main"),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            buffers: &[particle_instance_layout()],
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &module,
                            entry_point: Some("fs_main"),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: color_format,
                                blend: blend.to_wgpu(),
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        primitive: wgpu::PrimitiveState::default(),
                        depth_stencil: depth_format.map(|format| wgpu::DepthStencilState {
                            format,
                            depth_write_enabled: false,
                            depth_compare: wgpu::CompareFunction::LessEqual,
                            stencil: wgpu::StencilState::default(),
                            bias: wgpu::DepthBiasState::default(),
                        }),
                        multisample: wgpu::MultisampleState {
                            count: msaa.count(),
                            ..Default::default()
                        },
                        multiview: None,
                        cache: None,
                    }))
            })
    }

    /// Uploads `particles` and records an instanced billboard draw into `encoder`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        shaders: &ShaderRegistry,
        color_view: &wgpu::TextureView,
        resolve_target: Option<&wgpu::TextureView>,
        depth_view: Option<&wgpu::TextureView>,
        color_format: wgpu::TextureFormat,
        msaa: MsaaSamples,
        blend: BlendMode,
        shape: ParticleShape,
        camera_view: Mat4,
        camera_proj: Mat4,
        particles: &[ParticleDrawInstance],
    ) -> Result<(), RenderError> {
        if particles.is_empty() {
            return Ok(());
        }

        let count = u32::try_from(particles.len()).map_err(|_| {
            RenderError::Gpu(mani_gpu::GpuError::BufferOverflow {
                bytes: particles
                    .len()
                    .saturating_mul(size_of::<ParticleDrawInstance>()),
            })
        })?;
        let needed = self.instance_cursor.saturating_add(particles.len());
        if needed > self.instance_capacity {
            let next_cap = needed
                .next_power_of_two()
                .max(self.instance_capacity.saturating_mul(2));
            self.instance_buffer = create_particle_instance_buffer(ctx.device(), next_cap);
            self.instance_capacity = next_cap;
            self.instance_cursor = 0;
        }
        let stride = size_of::<ParticleDrawInstance>();
        let byte_offset = u64::try_from(self.instance_cursor.saturating_mul(stride)).unwrap_or(0);
        let byte_len = u64::try_from(particles.len().saturating_mul(stride)).unwrap_or(0);
        ctx.queue().write_buffer(
            &self.instance_buffer,
            byte_offset,
            bytemuck::cast_slice(particles),
        );
        self.instance_cursor = self.instance_cursor.saturating_add(particles.len());

        let (right, up) = extract_billboard_axes(camera_view);
        let uniforms = ParticleUniforms {
            view_proj: (camera_proj * camera_view).to_cols_array_2d(),
            camera_right: [right.x, right.y, right.z, 0.0],
            camera_up: [up.x, up.y, up.z, 0.0],
            shape_flags: [shape.as_u32(), 0, 0, 0],
        };
        let uniform_offset = self.uniform_ring.push(&uniforms)?;
        if self.uniform_ring.flush(ctx) {
            self.bind_group =
                create_particle_bind_group(ctx.device(), &self.bgl, &self.uniform_ring);
        }

        let depth_format = depth_view.map(|_| wgpu::TextureFormat::Depth32Float);
        let pipeline =
            self.get_or_create_pipeline(ctx, shaders, color_format, depth_format, msaa, blend)?;

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mani_particle_3d_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: depth_view.map(|view| {
                wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &self.bind_group, &[uniform_offset]);
        pass.set_vertex_buffer(
            0,
            self.instance_buffer
                .slice(byte_offset..byte_offset + byte_len),
        );
        pass.draw(0..6, 0..count);
        Ok(())
    }
}

fn create_particle_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    let byte_size = u64::try_from(
        capacity
            .max(1)
            .saturating_mul(size_of::<ParticleDrawInstance>()),
    )
    .unwrap_or(8192);
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mani_particle_3d_instances"),
        size: byte_size,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_particle_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    ring: &FrameUniformRing,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_particle_3d_bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ring.dynamic_binding(ring.alignment()),
        }],
    })
}

fn extract_billboard_axes(view: Mat4) -> (Vec3, Vec3) {
    let raw_right = Vec3::new(view.x_axis.x, view.y_axis.x, view.z_axis.x);
    let raw_up = Vec3::new(view.x_axis.y, view.y_axis.y, view.z_axis.y);
    let right = if raw_right.length_squared() > 1e-8 {
        raw_right.normalize()
    } else {
        Vec3::X
    };
    let up = if raw_up.length_squared() > 1e-8 {
        raw_up.normalize()
    } else {
        Vec3::Y
    };
    (right, up)
}

#[cfg(test)]
mod tests {
    use mani_gpu::GpuConfig;

    use super::*;
    use crate::shaders::register_builtin_3d_shaders;

    #[test]
    fn particle_pass_creates_pipelines_and_draws_across_blend_and_msaa_modes() {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };

        let mut registry = ShaderRegistry::new();
        let shaders = register_builtin_3d_shaders(&mut registry);

        let mut pass = ParticlePass::new(&ctx, shaders.particle_3d).unwrap();
        pass.begin_frame();

        for (format, msaa, blend) in [
            (
                wgpu::TextureFormat::Rgba16Float,
                MsaaSamples::Off,
                BlendMode::AlphaStraight,
            ),
            (
                wgpu::TextureFormat::Rgba16Float,
                MsaaSamples::Off,
                BlendMode::Additive,
            ),
            (
                wgpu::TextureFormat::Rgba8Unorm,
                MsaaSamples::X4,
                BlendMode::Additive,
            ),
        ] {
            let _pipe = pass
                .get_or_create_pipeline(
                    &ctx,
                    &registry,
                    format,
                    Some(wgpu::TextureFormat::Depth32Float),
                    msaa,
                    blend,
                )
                .unwrap();
        }

        let color_tex = ctx.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("test_particle_color"),
            size: wgpu::Extent3d {
                width: 32,
                height: 32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let particles = [
            ParticleDrawInstance {
                position: [0.0, 1.0, 0.0],
                size: 0.5,
                color: [1.0, 0.6, 0.2, 0.9],
            },
            ParticleDrawInstance {
                position: [1.0, 0.5, -1.0],
                size: 0.25,
                color: [0.2, 0.8, 1.0, 1.0],
            },
        ];
        let view = Mat4::look_at_rh(Vec3::new(0.0, 1.0, 4.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh(60.0_f32.to_radians(), 1.0, 0.1, 100.0);

        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        pass.draw(
            &ctx,
            &mut encoder,
            &registry,
            &color_view,
            None,
            None,
            wgpu::TextureFormat::Rgba16Float,
            MsaaSamples::Off,
            BlendMode::Additive,
            ParticleShape::Star,
            view,
            proj,
            &particles,
        )
        .unwrap();
        ctx.queue().submit(std::iter::once(encoder.finish()));
    }
}
