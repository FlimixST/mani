use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};

use mani_gpu::{
    BlendMode, GpuContext, MsaaSamples, PipelineCache, RenderPipelineKey, SamplerKey,
    TransientTextureDesc, TransientTexturePool,
};
use mani_shader::{ShaderId, ShaderRegistry};

use crate::error::RenderError;
use crate::uniforms::TonemapUniforms;

/// Context passed to each [`PostEffect`] in a [`PostProcessStack`].
pub struct PostContext<'a> {
    pub ctx: &'a GpuContext,
    pub encoder: &'a mut wgpu::CommandEncoder,
    pub input_view: &'a wgpu::TextureView,
    pub output_view: &'a wgpu::TextureView,
    pub depth_view: Option<&'a wgpu::TextureView>,
    pub output_format: wgpu::TextureFormat,
    pub width: u32,
    pub height: u32,
    pub pipelines: &'a mut PipelineCache<RenderPipelineKey>,
    pub shaders: &'a ShaderRegistry,
    pub transient: &'a mut TransientTexturePool,
}

impl fmt::Debug for PostContext<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PostContext")
            .field("output_format", &self.output_format)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

/// Modular full-screen post-processing effect chained inside [`PostProcessStack`].
pub trait PostEffect: fmt::Debug {
    fn name(&self) -> &str;

    fn enabled(&self) -> bool {
        true
    }

    fn execute(&mut self, ctx: &mut PostContext<'_>) -> Result<(), RenderError>;
}

/// Logical source or destination slot for ping-pong post-process routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PingPongSlot {
    SceneInput,
    Ping,
    Pong,
    FinalOutput,
}

/// Routing step for one active effect in the post-process chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PingPongStep {
    pub effect_index: usize,
    pub input: PingPongSlot,
    pub output: PingPongSlot,
}

/// Computes ping-pong target routing for a list of active effect indices.
///
/// Allocates at most two intermediate textures (`Ping` and `Pong`) regardless of stack depth.
pub fn plan_ping_pong_steps(active_indices: &[usize]) -> Vec<PingPongStep> {
    let mut steps = Vec::with_capacity(active_indices.len());
    fill_ping_pong_steps(active_indices, &mut steps);
    steps
}

fn fill_ping_pong_steps(active_indices: &[usize], out: &mut Vec<PingPongStep>) {
    out.clear();
    let total = active_indices.len();
    for (step_idx, &effect_index) in active_indices.iter().enumerate() {
        let input = if step_idx == 0 {
            PingPongSlot::SceneInput
        } else if step_idx % 2 == 1 {
            PingPongSlot::Ping
        } else {
            PingPongSlot::Pong
        };
        let output = if step_idx + 1 == total {
            PingPongSlot::FinalOutput
        } else if step_idx % 2 == 0 {
            PingPongSlot::Ping
        } else {
            PingPongSlot::Pong
        };
        out.push(PingPongStep {
            effect_index,
            input,
            output,
        });
    }
}

/// Ordered chain of [`PostEffect`] passes with automatic [`TransientTexturePool`] ping-ponging.
#[derive(Debug, Default)]
pub struct PostProcessStack {
    effects: Vec<Box<dyn PostEffect>>,
    scratch_active: Vec<usize>,
    scratch_steps: Vec<PingPongStep>,
}

impl PostProcessStack {
    pub fn new() -> Self {
        Self {
            effects: Vec::new(),
            scratch_active: Vec::new(),
            scratch_steps: Vec::new(),
        }
    }

    pub fn push(&mut self, effect: Box<dyn PostEffect>) {
        self.effects.push(effect);
    }

    pub fn clear(&mut self) {
        self.effects.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.effects.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.effects.is_empty()
    }

    pub fn active_count(&self) -> usize {
        self.effects.iter().filter(|e| e.enabled()).count()
    }

    /// Executes all enabled effects in order without a depth attachment.
    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &mut self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        transient: &mut TransientTexturePool,
        pipelines: &mut PipelineCache<RenderPipelineKey>,
        shaders: &ShaderRegistry,
        scene_input: &wgpu::TextureView,
        final_output: &wgpu::TextureView,
        intermediate_format: wgpu::TextureFormat,
        final_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<(), RenderError> {
        self.execute_with_depth(
            ctx,
            encoder,
            transient,
            pipelines,
            shaders,
            scene_input,
            final_output,
            None,
            intermediate_format,
            final_format,
            width,
            height,
        )
    }

    /// Executes all enabled effects in order, automatically allocating ping-pong targets
    /// from `transient` only when two or more effects are active.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_with_depth(
        &mut self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        transient: &mut TransientTexturePool,
        pipelines: &mut PipelineCache<RenderPipelineKey>,
        shaders: &ShaderRegistry,
        scene_input: &wgpu::TextureView,
        final_output: &wgpu::TextureView,
        depth_view: Option<&wgpu::TextureView>,
        intermediate_format: wgpu::TextureFormat,
        final_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<(), RenderError> {
        self.scratch_active.clear();
        for (idx, effect) in self.effects.iter().enumerate() {
            if effect.enabled() {
                self.scratch_active.push(idx);
            }
        }
        if self.scratch_active.is_empty() {
            return Ok(());
        }

        fill_ping_pong_steps(&self.scratch_active, &mut self.scratch_steps);
        let step_count = self.scratch_steps.len();
        let needs_ping = step_count >= 2;
        let needs_pong = step_count >= 3;

        let desc = TransientTextureDesc {
            width: NonZeroU32::new(width.max(1)).unwrap_or(NonZeroU32::MIN),
            height: NonZeroU32::new(height.max(1)).unwrap_or(NonZeroU32::MIN),
            format: intermediate_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        };

        let ping = needs_ping.then(|| transient.acquire(ctx, desc));
        let pong = needs_pong.then(|| transient.acquire(ctx, desc));

        for idx in 0..step_count {
            let step = self.scratch_steps[idx];
            let input_view = match step.input {
                PingPongSlot::SceneInput => scene_input,
                PingPongSlot::Ping => ping.as_ref().map_or(scene_input, |tex| &tex.view),
                PingPongSlot::Pong => pong.as_ref().map_or(scene_input, |tex| &tex.view),
                PingPongSlot::FinalOutput => final_output,
            };
            let (output_view, output_format) = match step.output {
                PingPongSlot::FinalOutput => (final_output, final_format),
                PingPongSlot::Ping => (
                    ping.as_ref().map_or(final_output, |tex| &tex.view),
                    intermediate_format,
                ),
                PingPongSlot::Pong => (
                    pong.as_ref().map_or(final_output, |tex| &tex.view),
                    intermediate_format,
                ),
                PingPongSlot::SceneInput => (scene_input, intermediate_format),
            };

            let mut post_ctx = PostContext {
                ctx,
                encoder,
                input_view,
                output_view,
                depth_view,
                output_format,
                width,
                height,
                pipelines,
                shaders,
                transient,
            };
            self.effects[step.effect_index].execute(&mut post_ctx)?;
        }
        Ok(())
    }
}

/// Built-in AgX tonemapping + exposure + optional vignette post-process effect.
#[derive(Debug)]
pub struct AgxTonemapEffect {
    shader_id: ShaderId,
    bgl: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    cached_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    pub exposure: f32,
    pub vignette_strength: f32,
    pub vignette_radius: f32,
    pub enabled: bool,
}

impl AgxTonemapEffect {
    pub fn new(ctx: &GpuContext, post_agx_shader: ShaderId) -> Self {
        let device = ctx.device();
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_post_agx_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            u64::try_from(size_of::<TonemapUniforms>()).unwrap_or(16),
                        ),
                    },
                    count: None,
                },
            ],
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani_post_agx_uniforms"),
            size: u64::try_from(size_of::<TonemapUniforms>()).unwrap_or(16),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            shader_id: post_agx_shader,
            bgl,
            uniform_buffer,
            cached_bg: None,
            exposure: 1.0,
            vignette_strength: 0.0,
            vignette_radius: 0.45,
            enabled: true,
        }
    }
}

impl PostEffect for AgxTonemapEffect {
    fn name(&self) -> &str {
        "agx_tonemap"
    }

    fn enabled(&self) -> bool {
        self.enabled
    }

    fn execute(&mut self, ctx: &mut PostContext<'_>) -> Result<(), RenderError> {
        let uniforms = TonemapUniforms {
            exposure: self.exposure,
            vignette_strength: self.vignette_strength,
            vignette_radius: self.vignette_radius,
            _pad: 0.0,
        };
        ctx.ctx
            .queue()
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let needs_rebuild = !matches!(&self.cached_bg, Some((view, _)) if view == ctx.input_view);
        if needs_rebuild {
            let sampler = ctx.ctx.sampler(SamplerKey::LINEAR_CLAMP);
            let bg = ctx
                .ctx
                .device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mani_post_agx_bg"),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(ctx.input_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.uniform_buffer.as_entire_binding(),
                        },
                    ],
                });
            self.cached_bg = Some((ctx.input_view.clone(), bg));
        }

        let key = RenderPipelineKey {
            shader_id: self.shader_id.raw(),
            target_format: ctx.output_format,
            depth_format: None,
            msaa: MsaaSamples::Off,
            blend: BlendMode::Opaque,
            cull_mode: None,
        };

        let pipeline = ctx
            .pipelines
            .get_or_create_render(key, || -> Result<_, RenderError> {
                let module =
                    ctx.shaders
                        .get_or_create_wgpu_module(ctx.ctx.device(), self.shader_id, &[])?;
                let layout =
                    ctx.ctx
                        .device()
                        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some("mani_post_agx_layout"),
                            bind_group_layouts: &[&self.bgl],
                            push_constant_ranges: &[],
                        });
                Ok(ctx
                    .ctx
                    .device()
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("mani_post_agx_pipeline"),
                        layout: Some(&layout),
                        vertex: wgpu::VertexState {
                            module: &module,
                            entry_point: Some("vs_fullscreen"),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            buffers: &[],
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &module,
                            entry_point: Some("fs_main"),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: ctx.output_format,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        primitive: wgpu::PrimitiveState::default(),
                        depth_stencil: None,
                        multisample: wgpu::MultisampleState::default(),
                        multiview: None,
                        cache: None,
                    }))
            })?;

        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mani_post_agx_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: ctx.output_view,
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
        pass.set_pipeline(&pipeline);
        if let Some((_, ref bind_group)) = self.cached_bg {
            pass.set_bind_group(0, bind_group, &[]);
        }
        pass.draw(0..3, 0..1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use mani_gpu::GpuConfig;

    use super::*;

    #[derive(Debug)]
    struct RecordingEffect {
        name: &'static str,
        enabled: bool,
        log: Arc<Mutex<Vec<&'static str>>>,
    }

    impl PostEffect for RecordingEffect {
        fn name(&self) -> &str {
            self.name
        }

        fn enabled(&self) -> bool {
            self.enabled
        }

        fn execute(&mut self, _ctx: &mut PostContext<'_>) -> Result<(), RenderError> {
            self.log.lock().unwrap().push(self.name);
            Ok(())
        }
    }

    #[test]
    fn ping_pong_plan_routes_zero_one_two_and_four_effects() {
        assert!(plan_ping_pong_steps(&[]).is_empty());

        let one = plan_ping_pong_steps(&[0]);
        assert_eq!(
            one,
            vec![PingPongStep {
                effect_index: 0,
                input: PingPongSlot::SceneInput,
                output: PingPongSlot::FinalOutput,
            }]
        );

        let two = plan_ping_pong_steps(&[0, 2]);
        assert_eq!(
            two,
            vec![
                PingPongStep {
                    effect_index: 0,
                    input: PingPongSlot::SceneInput,
                    output: PingPongSlot::Ping,
                },
                PingPongStep {
                    effect_index: 2,
                    input: PingPongSlot::Ping,
                    output: PingPongSlot::FinalOutput,
                },
            ]
        );

        let four = plan_ping_pong_steps(&[0, 1, 2, 3]);
        assert_eq!(
            four,
            vec![
                PingPongStep {
                    effect_index: 0,
                    input: PingPongSlot::SceneInput,
                    output: PingPongSlot::Ping,
                },
                PingPongStep {
                    effect_index: 1,
                    input: PingPongSlot::Ping,
                    output: PingPongSlot::Pong,
                },
                PingPongStep {
                    effect_index: 2,
                    input: PingPongSlot::Pong,
                    output: PingPongSlot::Ping,
                },
                PingPongStep {
                    effect_index: 3,
                    input: PingPongSlot::Ping,
                    output: PingPongSlot::FinalOutput,
                },
            ]
        );
    }

    #[test]
    fn post_process_stack_chains_enabled_effects_and_reuses_two_transient_targets() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut stack = PostProcessStack::new();
        stack.push(Box::new(RecordingEffect {
            name: "bloom",
            enabled: true,
            log: Arc::clone(&log),
        }));
        stack.push(Box::new(RecordingEffect {
            name: "disabled_dof",
            enabled: false,
            log: Arc::clone(&log),
        }));
        stack.push(Box::new(RecordingEffect {
            name: "tonemap",
            enabled: true,
            log: Arc::clone(&log),
        }));
        stack.push(Box::new(RecordingEffect {
            name: "vignette",
            enabled: true,
            log: Arc::clone(&log),
        }));

        assert_eq!(stack.len(), 4);
        assert_eq!(stack.active_count(), 3);

        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };

        let desc = TransientTextureDesc {
            width: NonZeroU32::new(64).unwrap(),
            height: NonZeroU32::new(64).unwrap(),
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        };
        let mut transient = TransientTexturePool::new(4);
        transient.begin_frame();
        let scene_in = transient.acquire(&ctx, desc);
        let final_out = transient.acquire(&ctx, desc);

        let mut pipelines = PipelineCache::new();
        let shaders = ShaderRegistry::new();
        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

        stack
            .execute(
                &ctx,
                &mut encoder,
                &mut transient,
                &mut pipelines,
                &shaders,
                &scene_in.view,
                &final_out.view,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureFormat::Rgba16Float,
                64,
                64,
            )
            .unwrap();

        assert_eq!(*log.lock().unwrap(), vec!["bloom", "tonemap", "vignette"]);
        // 2 initial textures (scene_in, final_out) + 2 ping-pong textures = 4 total.
        assert_eq!(transient.cached_count(), 4);
    }
}
