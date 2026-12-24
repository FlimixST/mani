use crate::gpu::device::{Device, RenderTarget};
use crate::gpu::shader::{ComposeError, IncludeEntry, compose};
use crate::render3d::uniforms::SkinnedVertex;
use crate::scene::particles::GpuParticle;

pub const WGSL_COMMON: &str = include_str!("../shaders/common.wgsl");
pub const WGSL_MMD_TOON: &str = include_str!("../shaders/mmd_toon.wgsl");
pub const WGSL_MMD_EDGE: &str = include_str!("../shaders/mmd_edge.wgsl");
pub const WGSL_PBR: &str = include_str!("../shaders/pbr.wgsl");
pub const WGSL_SHADOW: &str = include_str!("../shaders/shadow.wgsl");
pub const WGSL_POST: &str = include_str!("../shaders/post.wgsl");
pub const WGSL_SKIN_MORPH: &str = include_str!("../shaders/skin_morph.wgsl");
pub const WGSL_LIGHT_CULL: &str = include_str!("../shaders/light_cull.wgsl");
pub const WGSL_SKYBOX: &str = include_str!("../shaders/skybox.wgsl");
pub const WGSL_PARTICLE: &str = include_str!("../shaders/particle.wgsl");
pub const WGSL_KAWASE_BLUR: &str = include_str!("../shaders/kawase_blur.wgsl");

const COMMON_INCLUDES: [IncludeEntry<'static>; 1] = [IncludeEntry {
    name: "common.wgsl",
    source: WGSL_COMMON,
}];

const POST_PREFIX_MSAA: &str = "@group(0) @binding(4) var depth_tex: texture_depth_multisampled_2d;";
const POST_PREFIX_SINGLE: &str = "@group(0) @binding(4) var depth_tex: texture_depth_2d;";

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BlendKind {
    None,
    Straight,
    Premultiplied,
}

#[derive(Copy, Clone, Debug)]
pub struct MeshPipelineOptions {
    pub cull_mode: Option<wgpu::Face>,
    pub blend_kind: BlendKind,
    pub depth_write: bool,
    pub msaa_samples: u32,
}

#[derive(Clone, Debug)]
pub struct CustomShaderOptions<'a> {
    pub wgsl_source: &'a str,
    pub cull_mode: Option<wgpu::Face>,
    pub blend_kind: BlendKind,
    pub depth_write: bool,
}

pub struct PipelineLayouts {
    pub mesh: wgpu::PipelineLayout,
    pub shadow_opaque: wgpu::PipelineLayout,
    pub shadow_mask: wgpu::PipelineLayout,
    pub frame_only: wgpu::PipelineLayout,
    pub blur: wgpu::PipelineLayout,
    pub post: wgpu::PipelineLayout,
    pub skin: wgpu::PipelineLayout,
    pub light_cull: wgpu::PipelineLayout,
}

/// Owns all compiled 3D compute and render pipelines.
pub struct PipelineSet {
    pub pipe_skin_morph: wgpu::ComputePipeline,
    pub pipe_light_cull: wgpu::ComputePipeline,
    pub pipe_shadow_opaque: wgpu::RenderPipeline,
    pub pipe_shadow_mask: wgpu::RenderPipeline,
    pub pipe_skybox: wgpu::RenderPipeline,
    pub pipe_particle_alpha: wgpu::RenderPipeline,
    pub pipe_particle_additive: wgpu::RenderPipeline,
    pub pipe_blur: wgpu::RenderPipeline,
    pub pipe_post: wgpu::RenderPipeline,

    pub pipe_mmd_opaque_cull: wgpu::RenderPipeline,
    pub pipe_mmd_opaque_double: wgpu::RenderPipeline,
    pub pipe_mmd_blend_straight: wgpu::RenderPipeline,
    pub pipe_mmd_blend_premul: wgpu::RenderPipeline,
    pub pipe_mmd_edge_straight: wgpu::RenderPipeline,
    pub pipe_mmd_edge_premul: wgpu::RenderPipeline,

    pub pipe_pbr_opaque_cull: wgpu::RenderPipeline,
    pub pipe_pbr_opaque_double: wgpu::RenderPipeline,
    pub pipe_pbr_blend_straight: wgpu::RenderPipeline,
    pub pipe_pbr_blend_premul: wgpu::RenderPipeline,
}

impl PipelineSet {
    pub fn new(
        device: &wgpu::Device,
        layouts: &PipelineLayouts,
        msaa_samples: u32,
    ) -> Result<Self, ComposeError> {
        let skin_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mani-skin-morph"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SKIN_MORPH.into()),
        });
        let pipe_skin_morph = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("mani-pipe-skin-morph"),
            layout: Some(&layouts.skin),
            module: &skin_mod,
            entry_point: Some("cs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let lc_mod = compile_shader(device, WGSL_LIGHT_CULL, &[], "mani-light-cull")?;
        let pipe_light_cull = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("mani-pipe-light-cull"),
            layout: Some(&layouts.light_cull),
            module: &lc_mod,
            entry_point: Some("cs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let shadow_mod = compile_shader(device, WGSL_SHADOW, &[], "mani-shadow")?;
        let pipe_shadow_opaque = create_shadow_pipeline(device, &layouts.shadow_opaque, &shadow_mod, false);
        let pipe_shadow_mask = create_shadow_pipeline(device, &layouts.shadow_mask, &shadow_mod, true);

        let sky_mod = compile_shader(device, WGSL_SKYBOX, &[], "mani-skybox")?;
        let pipe_skybox = create_skybox_pipeline(device, &layouts.frame_only, &sky_mod, msaa_samples);

        let part_mod = compile_shader(device, WGSL_PARTICLE, &[], "mani-particle")?;
        let pipe_particle_alpha =
            create_particle_pipeline(device, &layouts.frame_only, &part_mod, false, msaa_samples);
        let pipe_particle_additive =
            create_particle_pipeline(device, &layouts.frame_only, &part_mod, true, msaa_samples);

        let blur_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mani-kawase-blur"),
            source: wgpu::ShaderSource::Wgsl(WGSL_KAWASE_BLUR.into()),
        });
        let pipe_blur = create_blur_pipeline(device, &layouts.blur, &blur_mod);

        let post_prefix = if msaa_samples > 1 {
            POST_PREFIX_MSAA
        } else {
            POST_PREFIX_SINGLE
        };
        let post_mod = compile_shader(device, WGSL_POST, &[post_prefix], "mani-post")?;
        let pipe_post = create_post_pipeline(device, &layouts.post, &post_mod);

        let mmd_mod = compile_shader(device, WGSL_MMD_TOON, &[], "mani-mmd-toon")?;
        let pipe_mmd_opaque_cull = create_mesh_pipeline(
            device,
            &layouts.mesh,
            &mmd_mod,
            MeshPipelineOptions {
                cull_mode: Some(wgpu::Face::Back),
                blend_kind: BlendKind::None,
                depth_write: true,
                msaa_samples,
            },
        );
        let pipe_mmd_opaque_double = create_mesh_pipeline(
            device,
            &layouts.mesh,
            &mmd_mod,
            MeshPipelineOptions {
                cull_mode: None,
                blend_kind: BlendKind::None,
                depth_write: true,
                msaa_samples,
            },
        );
        let pipe_mmd_blend_straight = create_mesh_pipeline(
            device,
            &layouts.mesh,
            &mmd_mod,
            MeshPipelineOptions {
                cull_mode: None,
                blend_kind: BlendKind::Straight,
                depth_write: false,
                msaa_samples,
            },
        );
        let pipe_mmd_blend_premul = create_mesh_pipeline(
            device,
            &layouts.mesh,
            &mmd_mod,
            MeshPipelineOptions {
                cull_mode: None,
                blend_kind: BlendKind::Premultiplied,
                depth_write: false,
                msaa_samples,
            },
        );

        let edge_mod = compile_shader(device, WGSL_MMD_EDGE, &[], "mani-mmd-edge")?;
        let pipe_mmd_edge_straight = create_mesh_pipeline(
            device,
            &layouts.mesh,
            &edge_mod,
            MeshPipelineOptions {
                cull_mode: Some(wgpu::Face::Front),
                blend_kind: BlendKind::Straight,
                depth_write: true,
                msaa_samples,
            },
        );
        let pipe_mmd_edge_premul = create_mesh_pipeline(
            device,
            &layouts.mesh,
            &edge_mod,
            MeshPipelineOptions {
                cull_mode: Some(wgpu::Face::Front),
                blend_kind: BlendKind::Premultiplied,
                depth_write: true,
                msaa_samples,
            },
        );

        let pbr_mod = compile_shader(device, WGSL_PBR, &[], "mani-pbr")?;
        let pipe_pbr_opaque_cull = create_mesh_pipeline(
            device,
            &layouts.mesh,
            &pbr_mod,
            MeshPipelineOptions {
                cull_mode: Some(wgpu::Face::Back),
                blend_kind: BlendKind::None,
                depth_write: true,
                msaa_samples,
            },
        );
        let pipe_pbr_opaque_double = create_mesh_pipeline(
            device,
            &layouts.mesh,
            &pbr_mod,
            MeshPipelineOptions {
                cull_mode: None,
                blend_kind: BlendKind::None,
                depth_write: true,
                msaa_samples,
            },
        );
        let pipe_pbr_blend_straight = create_mesh_pipeline(
            device,
            &layouts.mesh,
            &pbr_mod,
            MeshPipelineOptions {
                cull_mode: None,
                blend_kind: BlendKind::Straight,
                depth_write: false,
                msaa_samples,
            },
        );
        let pipe_pbr_blend_premul = create_mesh_pipeline(
            device,
            &layouts.mesh,
            &pbr_mod,
            MeshPipelineOptions {
                cull_mode: None,
                blend_kind: BlendKind::Premultiplied,
                depth_write: false,
                msaa_samples,
            },
        );

        Ok(Self {
            pipe_skin_morph,
            pipe_light_cull,
            pipe_shadow_opaque,
            pipe_shadow_mask,
            pipe_skybox,
            pipe_particle_alpha,
            pipe_particle_additive,
            pipe_blur,
            pipe_post,
            pipe_mmd_opaque_cull,
            pipe_mmd_opaque_double,
            pipe_mmd_blend_straight,
            pipe_mmd_blend_premul,
            pipe_mmd_edge_straight,
            pipe_mmd_edge_premul,
            pipe_pbr_opaque_cull,
            pipe_pbr_opaque_double,
            pipe_pbr_blend_straight,
            pipe_pbr_blend_premul,
        })
    }
}

pub fn compile_shader(
    device: &wgpu::Device,
    source: &str,
    prefixes: &[&str],
    label: &str,
) -> Result<wgpu::ShaderModule, ComposeError> {
    let composed = compose(source, &COMMON_INCLUDES, prefixes)?;
    Ok(device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(composed.into()),
    }))
}

pub fn create_custom_mesh_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    opts: &CustomShaderOptions<'_>,
    msaa_samples: u32,
) -> Result<wgpu::RenderPipeline, ComposeError> {
    let module = compile_shader(device, opts.wgsl_source, &[], "mani-custom-shader")?;
    Ok(create_mesh_pipeline(
        device,
        layout,
        &module,
        MeshPipelineOptions {
            cull_mode: opts.cull_mode,
            blend_kind: opts.blend_kind,
            depth_write: opts.depth_write,
            msaa_samples,
        },
    ))
}

pub fn create_custom_post_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    wgsl_source: &str,
    msaa_samples: u32,
) -> Result<wgpu::RenderPipeline, ComposeError> {
    let post_prefix = if msaa_samples > 1 {
        POST_PREFIX_MSAA
    } else {
        POST_PREFIX_SINGLE
    };
    let module = compile_shader(device, wgsl_source, &[post_prefix], "mani-custom-post-shader")?;
    Ok(create_post_pipeline(device, layout, &module))
}

fn mesh_vertex_attrs() -> [wgpu::VertexAttribute; 5] {
    [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 12,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 24,
            shader_location: 2,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32,
            offset: 32,
            shader_location: 3,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 36,
            shader_location: 8,
        },
    ]
}

fn instance_attrs() -> [wgpu::VertexAttribute; 6] {
    [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 0,
            shader_location: 4,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 16,
            shader_location: 5,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 32,
            shader_location: 6,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 48,
            shader_location: 7,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 64,
            shader_location: 9,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 80,
            shader_location: 10,
        },
    ]
}

fn create_mesh_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    opts: MeshPipelineOptions,
) -> wgpu::RenderPipeline {
    let v_attrs = mesh_vertex_attrs();
    let i_attrs = instance_attrs();
    let blend = match opts.blend_kind {
        BlendKind::None => None,
        BlendKind::Straight => Some(wgpu::BlendState::ALPHA_BLENDING),
        BlendKind::Premultiplied => Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("mani-mesh-pipe"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[
                wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SkinnedVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &v_attrs,
                },
                wgpu::VertexBufferLayout {
                    array_stride: 96,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &i_attrs,
                },
            ],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: opts.cull_mode,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: RenderTarget::DEPTH_FORMAT,
            depth_write_enabled: opts.depth_write,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: opts.msaa_samples,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: RenderTarget::HDR_FORMAT,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}

fn create_shadow_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    masked: bool,
) -> wgpu::RenderPipeline {
    let v_attrs = mesh_vertex_attrs();
    let i_attrs = instance_attrs();
    let fragment = if masked {
        Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_mask"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[],
        })
    } else {
        None
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(if masked {
            "mani-shadow-mask"
        } else {
            "mani-shadow-opaque"
        }),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(if masked { "vs_mask" } else { "vs_main" }),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[
                wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SkinnedVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &v_attrs[..4],
                },
                wgpu::VertexBufferLayout {
                    array_stride: 96,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &i_attrs,
                },
            ],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: RenderTarget::DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment,
        multiview: None,
        cache: None,
    })
}

fn create_skybox_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    msaa_samples: u32,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("mani-skybox-pipe"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: RenderTarget::DEPTH_FORMAT,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: msaa_samples,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: RenderTarget::HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}

fn create_particle_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    additive: bool,
    msaa_samples: u32,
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
    ];
    let blend = if additive {
        wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        }
    } else {
        wgpu::BlendState::ALPHA_BLENDING
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("mani-particle-pipe"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuParticle>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &attrs,
            }],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: RenderTarget::DEPTH_FORMAT,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: msaa_samples,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: RenderTarget::HDR_FORMAT,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}

fn create_blur_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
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
                format: RenderTarget::HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}

fn create_post_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("mani-post-pipe"),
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
                format: Device::swapchain_format(),
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}
