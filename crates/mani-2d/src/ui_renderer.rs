use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::Vec2;
use mani_core::Version;
use mani_gpu::{
    BlendMode, DynamicBuffer, FrameUniformRing, GpuContext, GpuTexture, PipelineCache, SamplerKey,
    TextureId,
};
use mani_shader::{ShaderId, ShaderRegistry};
use rustc_hash::FxHashMap;

use crate::atlas::{Atlas, GpuAtlas};
use crate::draw_list::{ClipRect, DrawListId, UiDrawCommand, UiDrawList, UiQuad};
use crate::error::Error2D;
use crate::font::FontAtlas;

const INITIAL_QUAD_CAPACITY: usize = 256;
const INITIAL_UNIFORM_RING_BYTES: u64 = 16 * 1024;
const TEXTURE_BIND_GROUP_CACHE_MAX: usize = 256;

/// Instanced vertexless SDF UI quad shader registered via [`ShaderRegistry`].
pub const WGSL_UI_QUAD: &str = r#"
struct UiViewUniform {
    viewport: vec2<f32>,
    premultiply_output: u32,
    is_srgb_target: u32,
};

struct UiQuad {
    pos: vec2<f32>,
    size: vec2<f32>,
    uv_min: vec2<f32>,
    uv_max: vec2<f32>,
    color: vec4<f32>,
    color_secondary: vec4<f32>,
    clip_rect: vec4<f32>,
    corner_radii_packed: vec2<u32>,
    clip_radii_packed: vec2<u32>,
    param0: f32,
    param1: f32,
    kind: u32,
    flags: u32,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) screen_px: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) norm_uv: vec2<f32>,
    @location(4) @interpolate(flat) instance_idx: u32,
    @location(5) @interpolate(flat) clip_center: vec2<f32>,
    @location(6) @interpolate(flat) clip_half: vec2<f32>,
    @location(7) @interpolate(flat) gamma_exp: f32,
};

@group(0) @binding(0) var<uniform> view: UiViewUniform;
@group(1) @binding(0) var<storage, read> quads: array<UiQuad>;
@group(2) @binding(0) var tex: texture_2d<f32>;
@group(2) @binding(1) var tex_sampler: sampler;
@group(3) @binding(0) var color_glyph_tex: texture_2d<f32>;
@group(3) @binding(1) var color_glyph_sampler: sampler;

fn unpack_radii(packed: vec2<u32>) -> vec4<f32> {
    let scale = 1.0 / 16.0;
    return vec4<f32>(
        f32(packed.x & 0xFFFFu),
        f32(packed.x >> 16u),
        f32(packed.y & 0xFFFFu),
        f32(packed.y >> 16u),
    ) * scale;
}

fn rounded_box_sdf(p: vec2<f32>, half_size: vec2<f32>, radii: vec4<f32>) -> f32 {
    let r_right = select(radii.z, radii.y, p.y < 0.0);
    let r_left = select(radii.w, radii.x, p.y < 0.0);
    let r = select(r_left, r_right, p.x > 0.0);
    let clamped_r = min(r, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + vec2<f32>(clamped_r);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0))) - clamped_r;
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VertexOut {
    let q = quads[iid];
    let corner = vec2<f32>(f32(vid & 1u), f32((vid >> 1u) & 1u));

    let q_min = q.pos;
    let q_max = q.pos + q.size;
    let clipped_min = max(q_min, q.clip_rect.xy);
    let clipped_max = min(q_max, q.clip_rect.zw);
    let valid_max = max(clipped_min, clipped_max);
    let screen_px = mix(clipped_min, valid_max, corner);
    let local_px = screen_px - q.pos;
    let norm_uv = local_px / max(q.size, vec2<f32>(1e-5, 1e-5));

    let inv_vp = 1.0 / max(view.viewport, vec2<f32>(1.0, 1.0));
    let ndc_x = screen_px.x * inv_vp.x * 2.0 - 1.0;
    let ndc_y = 1.0 - screen_px.y * inv_vp.y * 2.0;

    let clip_half = max((q.clip_rect.zw - q.clip_rect.xy) * 0.5, vec2<f32>(0.0));
    let clip_center = q.clip_rect.xy + clip_half;
    let fg_luma = dot(q.color.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let gamma_exp = mix(1.15, 0.58, fg_luma);

    var out: VertexOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.local_px = local_px;
    out.screen_px = screen_px;
    out.uv = mix(q.uv_min, q.uv_max, norm_uv);
    out.norm_uv = norm_uv;
    out.instance_idx = iid;
    out.clip_center = clip_center;
    out.clip_half = clip_half;
    out.gamma_exp = gamma_exp;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let q = quads[in.instance_idx];
    var clip_mask = 1.0;
    if ((q.clip_radii_packed.x | q.clip_radii_packed.y) != 0u) {
        let clip_radii = unpack_radii(q.clip_radii_packed);
        let clip_dist = rounded_box_sdf(in.screen_px - in.clip_center, in.clip_half, clip_radii);
        clip_mask = smoothstep(0.5, -0.5, clip_dist);
        if (clip_mask <= 0.0) {
            discard;
        }
    }

    var out_color = q.color;
    if (q.kind == 3u) {
        let mask = textureSampleLevel(tex, tex_sampler, in.uv, 0.0).r;
        var alpha = mask * q.color.a;
        if (view.is_srgb_target == 0u) {
            alpha = pow(max(mask, 0.0), in.gamma_exp) * q.color.a;
        }
        out_color = vec4<f32>(q.color.rgb, alpha);
    } else if (q.kind == 5u) {
        let glyph = textureSampleLevel(color_glyph_tex, color_glyph_sampler, in.uv, 0.0);
        out_color = vec4<f32>(glyph.rgb, glyph.a * q.color.a);
    } else if (q.kind == 4u) {
        let half_size = q.size * 0.5;
        let centered = in.local_px - half_size;
        let blur = max(q.param0, 1.0);
        let inset = half_size - vec2<f32>(blur * 2.0);
        let radii = unpack_radii(q.corner_radii_packed);
        let shadow_dist = rounded_box_sdf(centered, max(inset, vec2<f32>(1.0)), radii);
        let falloff = 1.0 - smoothstep(-blur, blur, shadow_dist);
        out_color = vec4<f32>(q.color.rgb, q.color.a * falloff * falloff);
    } else if (q.kind == 1u) {
        let norm_p = in.norm_uv - vec2<f32>(0.5);
        var t: f32;
        if ((q.flags & 4u) != 0u) {
            t = clamp(length(norm_p * 2.0), 0.0, 1.0);
        } else {
            let dir = vec2<f32>(q.param0, q.param1);
            t = clamp(dot(norm_p, dir) + 0.5, 0.0, 1.0);
        }
        out_color = mix(q.color, q.color_secondary, t);
        if ((q.corner_radii_packed.x | q.corner_radii_packed.y) != 0u) {
            let half_size = q.size * 0.5;
            let radii = unpack_radii(q.corner_radii_packed);
            let dist = rounded_box_sdf(in.local_px - half_size, half_size, radii);
            out_color.a *= smoothstep(0.5, -0.5, dist);
        }
    } else if (q.kind == 2u) {
        let tex_sample = textureSampleLevel(tex, tex_sampler, in.uv, 0.0);
        out_color = tex_sample * q.color;
        if ((q.corner_radii_packed.x | q.corner_radii_packed.y) != 0u) {
            let half_size = q.size * 0.5;
            let radii = unpack_radii(q.corner_radii_packed);
            let dist = rounded_box_sdf(in.local_px - half_size, half_size, radii);
            out_color.a *= smoothstep(0.5, -0.5, dist);
        }
    } else {
        let has_border = (q.flags & 1u) != 0u && q.param0 > 0.0;
        let has_radii = (q.corner_radii_packed.x | q.corner_radii_packed.y) != 0u;
        if (has_border) {
            let half_size = q.size * 0.5;
            let radii = unpack_radii(q.corner_radii_packed);
            let dist = rounded_box_sdf(in.local_px - half_size, half_size, radii);
            let shape_alpha = smoothstep(0.5, -0.5, dist);
            let inner_alpha = smoothstep(0.5, -0.5, dist + q.param0);
            let fill_pre = vec4<f32>(q.color.rgb * q.color.a, q.color.a);
            let border_pre = vec4<f32>(q.color_secondary.rgb * q.color_secondary.a, q.color_secondary.a);
            let blended = mix(border_pre, fill_pre, inner_alpha);
            let final_a = blended.a * shape_alpha;
            let rgb = select(vec3<f32>(0.0), blended.rgb / max(blended.a, 1e-4), blended.a > 1e-4);
            out_color = vec4<f32>(rgb, final_a);
        } else if (has_radii) {
            let half_size = q.size * 0.5;
            let radii = unpack_radii(q.corner_radii_packed);
            let dist = rounded_box_sdf(in.local_px - half_size, half_size, radii);
            out_color.a *= smoothstep(0.5, -0.5, dist);
        }
    }

    out_color.a *= clip_mask;
    if (view.premultiply_output != 0u) {
        out_color = vec4<f32>(out_color.rgb * out_color.a, out_color.a);
    }
    return out_color;
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct UiViewUniform {
    viewport: [f32; 2],
    premultiply_output: u32,
    is_srgb_target: u32,
}

const _: () = assert!(size_of::<UiViewUniform>() == 16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct UiPipelineKey {
    target_format: wgpu::TextureFormat,
    blend: BlendMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CustomUiPipelineKey {
    shader_id: ShaderId,
    shader_version: Version,
    target_format: wgpu::TextureFormat,
    blend: BlendMode,
}

#[derive(Debug)]
struct CachedTextureBg {
    bind_group: wgpu::BindGroup,
    last_used_frame: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundGroup2 {
    None,
    Atlas,
    Texture(TextureId),
}

#[derive(Debug)]
struct SyncedAtlas {
    gpu_atlas: GpuAtlas,
    bind_group: wgpu::BindGroup,
    bind_group_texture_id: TextureId,
}

impl SyncedAtlas {
    fn new_fallback(ctx: &GpuContext, layout: &wgpu::BindGroupLayout, label: &str) -> Self {
        let gpu_atlas = GpuAtlas::new(ctx, label);
        let bind_group = create_texture_bg(ctx, layout, gpu_atlas.view(), SamplerKey::LINEAR_CLAMP);
        let bind_group_texture_id = gpu_atlas.texture_id();
        Self {
            gpu_atlas,
            bind_group,
            bind_group_texture_id,
        }
    }

    fn sync(
        &mut self,
        ctx: &GpuContext,
        layout: &wgpu::BindGroupLayout,
        atlas: &mut Atlas,
    ) -> bool {
        let changed = self.gpu_atlas.sync(ctx, atlas);
        let current_id = self.gpu_atlas.texture_id();
        if self.bind_group_texture_id != current_id {
            self.bind_group =
                create_texture_bg(ctx, layout, self.gpu_atlas.view(), SamplerKey::LINEAR_CLAMP);
            self.bind_group_texture_id = current_id;
        }
        changed
    }
}

#[derive(Debug)]
enum PreparedUiCommand {
    AtlasQuads {
        range: Range<u32>,
    },
    TexturedQuads {
        texture_id: TextureId,
        range: Range<u32>,
    },
    CustomShader {
        pipeline: Arc<wgpu::RenderPipeline>,
        uniform_offset: u32,
        scissor: [u32; 4],
    },
}

/// Prepared UI draw submission produced by [`UiRenderer::prepare`].
#[derive(Debug)]
pub struct PreparedUiPass {
    pipeline: Arc<wgpu::RenderPipeline>,
    view_uniform_offset: u32,
    viewport_px: [u32; 2],
    commands: Vec<PreparedUiCommand>,
}

/// Instanced SDF 2D UI renderer with dirty-tracked uploads and multi-surface support.
#[derive(Debug)]
pub struct UiRenderer {
    shader_id: ShaderId,
    view_layout: wgpu::BindGroupLayout,
    quads_layout: wgpu::BindGroupLayout,
    texture_layout: wgpu::BindGroupLayout,
    custom_uniform_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    custom_pipeline_layout: wgpu::PipelineLayout,
    pipelines: PipelineCache<UiPipelineKey>,
    custom_pipelines: PipelineCache<CustomUiPipelineKey>,
    uniform_ring: FrameUniformRing,
    view_bind_group: wgpu::BindGroup,
    custom_uniform_bind_group: wgpu::BindGroup,
    quad_buffer: DynamicBuffer<UiQuad>,
    quad_bind_group: wgpu::BindGroup,
    quad_buffer_capacity: usize,
    last_draw_list: Option<(DrawListId, Version)>,
    atlas: SyncedAtlas,
    color_atlas: SyncedAtlas,
    texture_bind_groups: FxHashMap<TextureId, CachedTextureBg>,
    frame_index: u64,
}

impl UiRenderer {
    pub fn new(ctx: &GpuContext, shaders: &mut ShaderRegistry) -> Result<Self, Error2D> {
        let shader_id = shaders.register_source("mani_2d_ui_quad", WGSL_UI_QUAD);
        let _ = shaders.compile(shader_id, &[])?;

        let device = ctx.device();
        let view_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_2d_ui_view_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let quads_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_2d_ui_quads_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_2d_ui_texture_layout"),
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
            ],
        });

        let custom_uniform_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mani_2d_ui_custom_uniform_layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mani_2d_ui_pipeline_layout"),
            bind_group_layouts: &[
                &view_layout,
                &quads_layout,
                &texture_layout,
                &texture_layout,
            ],
            push_constant_ranges: &[],
        });

        let custom_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mani_2d_ui_custom_pipeline_layout"),
                bind_group_layouts: &[&view_layout, &custom_uniform_layout],
                push_constant_ranges: &[],
            });

        let uniform_ring = FrameUniformRing::new(ctx, INITIAL_UNIFORM_RING_BYTES);
        let view_bind_group = create_dynamic_uniform_bg(device, &view_layout, &uniform_ring);
        let custom_uniform_bind_group =
            create_dynamic_uniform_bg(device, &custom_uniform_layout, &uniform_ring);

        let quad_buffer = DynamicBuffer::new(
            ctx,
            INITIAL_QUAD_CAPACITY,
            wgpu::BufferUsages::STORAGE,
            "mani_2d_ui_quads",
        )?;
        let quad_buffer_capacity = quad_buffer.capacity();
        let quad_bind_group = create_quad_storage_bg(device, &quads_layout, quad_buffer.buffer());

        let atlas = SyncedAtlas::new_fallback(ctx, &texture_layout, "mani_2d_ui_atlas");
        let color_atlas = SyncedAtlas::new_fallback(ctx, &texture_layout, "mani_2d_ui_color_atlas");

        Ok(Self {
            shader_id,
            view_layout,
            quads_layout,
            texture_layout,
            custom_uniform_layout,
            pipeline_layout,
            custom_pipeline_layout,
            pipelines: PipelineCache::new(),
            custom_pipelines: PipelineCache::new(),
            uniform_ring,
            view_bind_group,
            custom_uniform_bind_group,
            quad_buffer,
            quad_bind_group,
            quad_buffer_capacity,
            last_draw_list: None,
            atlas,
            color_atlas,
            texture_bind_groups: FxHashMap::default(),
            frame_index: 0,
        })
    }

    #[inline]
    pub const fn shader_id(&self) -> ShaderId {
        self.shader_id
    }

    /// Resets per-frame dynamic uniform ring state. Call once at frame start.
    pub fn begin_frame(&mut self) {
        self.frame_index = self.frame_index.wrapping_add(1);
        self.uniform_ring.reset();
    }

    /// Uploads only dirty regions of `atlas` (or full atlas if ID/dimensions/format changed).
    ///
    /// Returns `true` when GPU texture data was uploaded and `false` when already in sync.
    pub fn sync_atlas(&mut self, ctx: &GpuContext, atlas: &mut Atlas) -> bool {
        self.atlas.sync(ctx, &self.texture_layout, atlas)
    }

    /// Uploads only dirty regions of the RGBA color glyph atlas.
    ///
    /// Returns `true` when GPU texture data was uploaded and `false` when already in sync.
    pub fn sync_color_atlas(&mut self, ctx: &GpuContext, atlas: &mut Atlas) -> bool {
        self.color_atlas.sync(ctx, &self.texture_layout, atlas)
    }

    /// Syncs the mask atlas and (when allocated) the RGBA color glyph atlas of `font_atlas`.
    pub fn sync_font_atlas(&mut self, ctx: &GpuContext, font_atlas: &mut FontAtlas) -> bool {
        let mask_synced = self
            .atlas
            .sync(ctx, &self.texture_layout, font_atlas.atlas_mut());
        let color_synced = if font_atlas.has_color_atlas() {
            self.color_atlas
                .sync(ctx, &self.texture_layout, font_atlas.color_atlas_mut())
        } else {
            false
        };
        mask_synced || color_synced
    }

    /// Uploads `draw_list` quads only when its [`Version`] changed and prepares a render pass view.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        ctx: &GpuContext,
        shaders: &ShaderRegistry,
        draw_list: &UiDrawList,
        viewport: Vec2,
        target_format: wgpu::TextureFormat,
        blend: BlendMode,
        textures: &HashMap<TextureId, &GpuTexture>,
    ) -> Result<PreparedUiPass, Error2D> {
        let draw_list_key = (draw_list.id(), draw_list.version());
        if self.last_draw_list != Some(draw_list_key) {
            let _ = self.quad_buffer.upload(ctx, draw_list.quads())?;
            if self.quad_buffer.capacity() != self.quad_buffer_capacity {
                self.quad_buffer_capacity = self.quad_buffer.capacity();
                self.quad_bind_group = create_quad_storage_bg(
                    ctx.device(),
                    &self.quads_layout,
                    self.quad_buffer.buffer(),
                );
            }
            self.last_draw_list = Some(draw_list_key);
        }

        let premultiply_output = u32::from(blend == BlendMode::AlphaPremultiplied);
        let is_srgb_target = u32::from(target_format.is_srgb());
        let view_uniform = UiViewUniform {
            viewport: viewport.to_array(),
            premultiply_output,
            is_srgb_target,
        };
        let view_uniform_offset = self.uniform_ring.push(&view_uniform)?;

        let pipeline = self.get_or_create_ui_pipeline(ctx, shaders, target_format, blend)?;
        let mut prepared_commands = Vec::with_capacity(draw_list.commands().len());

        for cmd in draw_list.commands() {
            match cmd {
                UiDrawCommand::AtlasQuads { range } => {
                    prepared_commands.push(PreparedUiCommand::AtlasQuads {
                        range: range.clone(),
                    });
                }
                UiDrawCommand::TexturedQuads { texture_id, range } => {
                    if let Some(&gpu_tex) = textures.get(texture_id) {
                        self.ensure_texture_bind_group(ctx, *texture_id, gpu_tex);
                        prepared_commands.push(PreparedUiCommand::TexturedQuads {
                            texture_id: *texture_id,
                            range: range.clone(),
                        });
                    }
                }
                UiDrawCommand::CustomShader {
                    shader_id,
                    pos,
                    size,
                    clip,
                    uniform_offset,
                    uniform_len,
                } => {
                    let custom_pipeline = self.get_or_create_custom_pipeline(
                        ctx,
                        shaders,
                        *shader_id,
                        target_format,
                        blend,
                    )?;
                    let bytes = draw_list.custom_uniform_slice(*uniform_offset, *uniform_len);
                    let payload = if bytes.is_empty() {
                        &[0u8; 16][..]
                    } else {
                        bytes
                    };
                    let offset = self.uniform_ring.push_bytes(payload)?;
                    let rect_clip = ClipRect::from_pos_size(*pos, *size).intersect(*clip);
                    if let Some(scissor) = clip_to_scissor(rect_clip, viewport) {
                        prepared_commands.push(PreparedUiCommand::CustomShader {
                            pipeline: custom_pipeline,
                            uniform_offset: offset,
                            scissor,
                        });
                    }
                }
            }
        }

        if self.uniform_ring.flush(ctx) {
            self.view_bind_group =
                create_dynamic_uniform_bg(ctx.device(), &self.view_layout, &self.uniform_ring);
            self.custom_uniform_bind_group = create_dynamic_uniform_bg(
                ctx.device(),
                &self.custom_uniform_layout,
                &self.uniform_ring,
            );
        }

        let viewport_px = [
            f32_to_u32_clamped(viewport.x.ceil()).max(1),
            f32_to_u32_clamped(viewport.y.ceil()).max(1),
        ];

        Ok(PreparedUiPass {
            pipeline,
            view_uniform_offset,
            viewport_px,
            commands: prepared_commands,
        })
    }

    /// Encodes all prepared UI draw commands into `pass`.
    pub fn render<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, prepared: &'a PreparedUiPass) {
        let mut scissor_narrowed = false;
        let mut ui_pipeline_bound = false;
        let mut bound_group2 = BoundGroup2::None;

        for cmd in &prepared.commands {
            match cmd {
                PreparedUiCommand::AtlasQuads { range } => {
                    if scissor_narrowed {
                        pass.set_scissor_rect(
                            0,
                            0,
                            prepared.viewport_px[0],
                            prepared.viewport_px[1],
                        );
                        scissor_narrowed = false;
                    }
                    if !ui_pipeline_bound {
                        pass.set_pipeline(&prepared.pipeline);
                        pass.set_bind_group(
                            0,
                            &self.view_bind_group,
                            &[prepared.view_uniform_offset],
                        );
                        pass.set_bind_group(1, &self.quad_bind_group, &[]);
                        pass.set_bind_group(3, &self.color_atlas.bind_group, &[]);
                        ui_pipeline_bound = true;
                    }
                    if bound_group2 != BoundGroup2::Atlas {
                        pass.set_bind_group(2, &self.atlas.bind_group, &[]);
                        bound_group2 = BoundGroup2::Atlas;
                    }
                    pass.draw(0..4, range.clone());
                }
                PreparedUiCommand::TexturedQuads { texture_id, range } => {
                    let Some(entry) = self.texture_bind_groups.get(texture_id) else {
                        continue;
                    };
                    if scissor_narrowed {
                        pass.set_scissor_rect(
                            0,
                            0,
                            prepared.viewport_px[0],
                            prepared.viewport_px[1],
                        );
                        scissor_narrowed = false;
                    }
                    if !ui_pipeline_bound {
                        pass.set_pipeline(&prepared.pipeline);
                        pass.set_bind_group(
                            0,
                            &self.view_bind_group,
                            &[prepared.view_uniform_offset],
                        );
                        pass.set_bind_group(1, &self.quad_bind_group, &[]);
                        pass.set_bind_group(3, &self.color_atlas.bind_group, &[]);
                        ui_pipeline_bound = true;
                    }
                    let target_group2 = BoundGroup2::Texture(*texture_id);
                    if bound_group2 != target_group2 {
                        pass.set_bind_group(2, &entry.bind_group, &[]);
                        bound_group2 = target_group2;
                    }
                    pass.draw(0..4, range.clone());
                }
                PreparedUiCommand::CustomShader {
                    pipeline,
                    uniform_offset,
                    scissor,
                } => {
                    pass.set_pipeline(pipeline);
                    pass.set_scissor_rect(scissor[0], scissor[1], scissor[2], scissor[3]);
                    scissor_narrowed = true;
                    ui_pipeline_bound = false;
                    bound_group2 = BoundGroup2::None;
                    pass.set_bind_group(0, &self.view_bind_group, &[prepared.view_uniform_offset]);
                    pass.set_bind_group(1, &self.custom_uniform_bind_group, &[*uniform_offset]);
                    pass.draw(0..6, 0..1);
                }
            }
        }
    }

    /// Drops cached bind groups for external textures that are no longer alive.
    pub fn evict_texture(&mut self, texture_id: TextureId) {
        self.texture_bind_groups.remove(&texture_id);
    }

    fn ensure_texture_bind_group(
        &mut self,
        ctx: &GpuContext,
        texture_id: TextureId,
        gpu_tex: &GpuTexture,
    ) {
        if let Some(entry) = self.texture_bind_groups.get_mut(&texture_id) {
            entry.last_used_frame = self.frame_index;
            return;
        }
        if self.texture_bind_groups.len() >= TEXTURE_BIND_GROUP_CACHE_MAX {
            evict_oldest_texture_bg(&mut self.texture_bind_groups);
        }
        let bind_group = create_texture_bg(
            ctx,
            &self.texture_layout,
            gpu_tex.view(),
            SamplerKey::LINEAR_CLAMP,
        );
        self.texture_bind_groups.insert(
            texture_id,
            CachedTextureBg {
                bind_group,
                last_used_frame: self.frame_index,
            },
        );
    }

    fn get_or_create_ui_pipeline(
        &mut self,
        ctx: &GpuContext,
        shaders: &ShaderRegistry,
        target_format: wgpu::TextureFormat,
        blend: BlendMode,
    ) -> Result<Arc<wgpu::RenderPipeline>, Error2D> {
        let key = UiPipelineKey {
            target_format,
            blend,
        };
        let shader_id = self.shader_id;
        let pipeline_layout = &self.pipeline_layout;
        self.pipelines.get_or_create_render(key, || {
            let module = shaders.get_or_create_wgpu_module(ctx.device(), shader_id, &[])?;
            Ok(ctx
                .device()
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("mani_2d_ui_pipeline"),
                    layout: Some(pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_format,
                            blend: blend.to_wgpu(),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleStrip,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                }))
        })
    }

    fn get_or_create_custom_pipeline(
        &mut self,
        ctx: &GpuContext,
        shaders: &ShaderRegistry,
        shader_id: ShaderId,
        target_format: wgpu::TextureFormat,
        blend: BlendMode,
    ) -> Result<Arc<wgpu::RenderPipeline>, Error2D> {
        let shader_version = shaders.version(shader_id).ok_or(Error2D::MissingShader {
            shader_id: shader_id.raw(),
        })?;
        let key = CustomUiPipelineKey {
            shader_id,
            shader_version,
            target_format,
            blend,
        };
        let layout = &self.custom_pipeline_layout;
        self.custom_pipelines.get_or_create_render(key, || {
            let module = shaders.get_or_create_wgpu_module(ctx.device(), shader_id, &[])?;
            Ok(ctx
                .device()
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("mani_2d_ui_custom_pipeline"),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_format,
                            blend: blend.to_wgpu(),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                }))
        })
    }
}

fn create_dynamic_uniform_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    ring: &FrameUniformRing,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_2d_ui_uniform_bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ring.dynamic_binding(ring.alignment()),
        }],
    })
}

fn create_quad_storage_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_2d_ui_quads_bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    })
}

fn create_texture_bg(
    ctx: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler_key: SamplerKey,
) -> wgpu::BindGroup {
    let sampler = ctx.sampler(sampler_key);
    ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_2d_ui_texture_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    })
}

fn evict_oldest_texture_bg(map: &mut FxHashMap<TextureId, CachedTextureBg>) {
    if let Some((&oldest_key, _)) = map.iter().min_by_key(|(_, v)| v.last_used_frame) {
        map.remove(&oldest_key);
    }
}

fn clip_to_scissor(clip: ClipRect, viewport: Vec2) -> Option<[u32; 4]> {
    let vp_w = viewport.x.max(0.0);
    let vp_h = viewport.y.max(0.0);
    let min_x = clip.min.x.clamp(0.0, vp_w).floor();
    let min_y = clip.min.y.clamp(0.0, vp_h).floor();
    let max_x = clip.max.x.clamp(0.0, vp_w).ceil();
    let max_y = clip.max.y.clamp(0.0, vp_h).ceil();
    if max_x <= min_x || max_y <= min_y {
        return None;
    }
    let x = f32_to_u32_clamped(min_x);
    let y = f32_to_u32_clamped(min_y);
    let w = f32_to_u32_clamped(max_x - min_x);
    let h = f32_to_u32_clamped(max_y - min_y);
    if w == 0 || h == 0 {
        None
    } else {
        Some([x, y, w, h])
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is checked finite and clamped to [0, u32::MAX]"
)]
fn f32_to_u32_clamped(value: f32) -> u32 {
    if !value.is_finite() || value <= 0.0 {
        0
    } else if value >= u32::MAX as f32 {
        u32::MAX
    } else {
        value as u32
    }
}

#[cfg(test)]
mod tests {
    use mani_core::LinearColor;
    use mani_gpu::GpuConfig;

    use super::*;

    const MINIMAL_CUSTOM_SHADER: &str = r#"
struct UiViewUniform {
    viewport: vec2<f32>,
    premultiply_output: u32,
    is_srgb_target: u32,
};
struct CustomUniform {
    color: vec4<f32>,
};
@group(0) @binding(0) var<uniform> view: UiViewUniform;
@group(1) @binding(0) var<uniform> custom: CustomUniform;
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = vec2<f32>(-1.0, -1.0);
    switch vid {
        case 0u: { pos = vec2<f32>(-1.0, 1.0); }
        case 1u: { pos = vec2<f32>(1.0, 1.0); }
        case 2u: { pos = vec2<f32>(1.0, -1.0); }
        case 3u: { pos = vec2<f32>(-1.0, 1.0); }
        case 4u: { pos = vec2<f32>(1.0, -1.0); }
        default: { pos = vec2<f32>(-1.0, -1.0); }
    }
    return vec4<f32>(pos, 0.0, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return custom.color;
}
"#;

    fn render_and_readback_rgba(
        ctx: &GpuContext,
        shaders: &ShaderRegistry,
        renderer: &mut UiRenderer,
        draw_list: &UiDrawList,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let tex = ctx.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("ui_test_rt"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        renderer.begin_frame();
        let textures = HashMap::new();
        let prepared = renderer
            .prepare(
                ctx,
                shaders,
                draw_list,
                Vec2::new(width as f32, height as f32),
                format,
                BlendMode::AlphaStraight,
                &textures,
            )
            .unwrap();

        let padded_row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let staging = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui_test_readback"),
            size: u64::from(padded_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ui_test_enc"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui_test_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            renderer.render(&mut pass, &prepared);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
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
        ctx.queue().submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        ctx.device().poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let mapped = slice.get_mapped_range();
        let mut out = vec![0u8; (width * height * 4) as usize];
        for y in 0..height as usize {
            let src =
                &mapped[y * padded_row as usize..y * padded_row as usize + width as usize * 4];
            let dst = &mut out[y * width as usize * 4..(y + 1) * width as usize * 4];
            dst.copy_from_slice(src);
        }
        drop(mapped);
        staging.unmap();
        out
    }

    #[test]
    fn ui_quad_wgsl_validates_via_shader_registry() {
        let mut shaders = ShaderRegistry::new();
        let id = shaders.register_source("ui_quad_test", WGSL_UI_QUAD);
        let compiled = shaders.compile(id, &[]).unwrap();
        assert_eq!(compiled.reflection.entry_points.len(), 2);
    }

    #[test]
    fn distinct_draw_lists_with_same_version_do_not_collide_on_gpu() {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };
        let mut shaders = ShaderRegistry::new();
        let mut renderer = UiRenderer::new(&ctx, &mut shaders).unwrap();

        let mut list_red = UiDrawList::new();
        list_red.push_rect(
            Vec2::ZERO,
            Vec2::splat(16.0),
            LinearColor::new(1.0, 0.0, 0.0, 1.0),
        );

        let mut list_green = UiDrawList::new();
        list_green.push_rect(
            Vec2::ZERO,
            Vec2::splat(16.0),
            LinearColor::new(0.0, 1.0, 0.0, 1.0),
        );
        assert_eq!(list_red.version(), list_green.version());
        assert_ne!(list_red.id(), list_green.id());

        let px_red = render_and_readback_rgba(&ctx, &shaders, &mut renderer, &list_red, 16, 16);
        let px_green = render_and_readback_rgba(&ctx, &shaders, &mut renderer, &list_green, 16, 16);

        let center = (8 * 16 + 8) * 4;
        assert!(px_red[center] > 200 && px_red[center + 1] < 30);
        assert!(px_green[center + 1] > 200 && px_green[center] < 30);
    }

    #[test]
    fn custom_shader_resets_scissor_for_following_quads() {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };
        let mut shaders = ShaderRegistry::new();
        let custom_id = shaders.register_source("ui_custom_scissor_test", MINIMAL_CUSTOM_SHADER);
        let mut renderer = UiRenderer::new(&ctx, &mut shaders).unwrap();

        let mut list = UiDrawList::new();
        let blue = [0.0f32, 0.0, 1.0, 1.0];
        list.push_custom_shader(
            custom_id,
            Vec2::ZERO,
            Vec2::splat(8.0),
            bytemuck::bytes_of(&blue),
        );
        list.push_rect(
            Vec2::new(16.0, 16.0),
            Vec2::splat(16.0),
            LinearColor::new(1.0, 0.0, 0.0, 1.0),
        );

        let px = render_and_readback_rgba(&ctx, &shaders, &mut renderer, &list, 32, 32);
        let top_left = (4 * 32 + 4) * 4;
        let bottom_right = (24 * 32 + 24) * 4;
        assert!(px[top_left + 2] > 200);
        assert!(px[bottom_right] > 200 && px[bottom_right + 3] > 200);
    }

    #[test]
    fn rounded_clip_masks_quad_corners_on_gpu() {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };
        let mut shaders = ShaderRegistry::new();
        let mut renderer = UiRenderer::new(&ctx, &mut shaders).unwrap();

        let mut list = UiDrawList::new();
        list.push_clip(ClipRect::from_pos_size_rounded(
            Vec2::ZERO,
            Vec2::splat(32.0),
            [12.0; 4],
        ));
        list.push_rect(
            Vec2::ZERO,
            Vec2::splat(32.0),
            LinearColor::new(1.0, 1.0, 1.0, 1.0),
        );
        let _ = list.pop_clip();

        let px = render_and_readback_rgba(&ctx, &shaders, &mut renderer, &list, 32, 32);
        // Corner pixel (1, 1) lies outside the r=12 rounded clip; center (16, 16) is inside.
        let corner = (32 + 1) * 4;
        let center = (16 * 32 + 16) * 4;
        assert_eq!(px[corner + 3], 0);
        assert!(px[center + 3] > 240);
    }
}
