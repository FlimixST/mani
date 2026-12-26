use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2};
use mani_core::LinearColor;
use mani_gpu::{
    BlendMode, DynamicBuffer, FrameUniformRing, GpuContext, GpuTexture, PipelineCache, SamplerKey,
    TextureId,
};
use mani_shader::{ShaderId, ShaderRegistry};

use crate::error::Error2D;

const INITIAL_SPRITE_CAPACITY: usize = 256;
const INITIAL_UNIFORM_RING_BYTES: u64 = 8 * 1024;
const BIND_GROUP_CACHE_MAX: usize = 256;

/// Instanced 2D sprite shader registered via [`ShaderRegistry`].
pub const WGSL_SPRITE_BATCH: &str = r#"
struct SpriteCameraUniform {
    view_proj: mat4x4<f32>,
};

struct SpriteInstance {
    pos_size: vec4<f32>,
    uv_rect: vec4<f32>,
    color: vec4<f32>,
    origin_rot: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: SpriteCameraUniform;
@group(1) @binding(0) var<storage, read> sprites: array<SpriteInstance>;
@group(2) @binding(0) var sprite_tex: texture_2d<f32>;
@group(2) @binding(1) var sprite_sampler: sampler;

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VertexOut {
    let s = sprites[iid];
    var corner = vec2<f32>(0.0, 0.0);
    switch vid {
        case 0u: { corner = vec2<f32>(0.0, 0.0); }
        case 1u: { corner = vec2<f32>(1.0, 0.0); }
        case 2u: { corner = vec2<f32>(1.0, 1.0); }
        case 3u: { corner = vec2<f32>(0.0, 0.0); }
        case 4u: { corner = vec2<f32>(1.0, 1.0); }
        default: { corner = vec2<f32>(0.0, 1.0); }
    }

    let local = (corner - s.origin_rot.xy) * s.pos_size.zw;
    let cos_r = s.origin_rot.z;
    let sin_r = s.origin_rot.w;
    let rotated = vec2<f32>(
        local.x * cos_r - local.y * sin_r,
        local.x * sin_r + local.y * cos_r,
    );
    let world = s.pos_size.xy + rotated;

    var out: VertexOut;
    out.clip_pos = camera.view_proj * vec4<f32>(world, 0.0, 1.0);
    out.uv = mix(s.uv_rect.xy, s.uv_rect.zw, corner);
    out.color = s.color;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let texel = textureSample(sprite_tex, sprite_sampler, in.uv);
    let out_color = texel * in.color;
    if (out_color.a <= 0.0001) {
        discard;
    }
    return out_color;
}
"#;

/// High-level 2D sprite descriptor queued into [`SpriteBatch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sprite {
    pub position: Vec2,
    pub size: Vec2,
    pub origin: Vec2,
    pub rotation: f32,
    pub uv_min: Vec2,
    pub uv_max: Vec2,
    pub color: LinearColor,
    pub texture_id: TextureId,
    pub sampler: SamplerKey,
    pub z_order: i32,
    pub flip_x: bool,
    pub flip_y: bool,
}

impl Sprite {
    pub fn new(texture_id: TextureId, position: Vec2, size: Vec2) -> Self {
        Self {
            position,
            size,
            origin: Vec2::ZERO,
            rotation: 0.0,
            uv_min: Vec2::ZERO,
            uv_max: Vec2::ONE,
            color: LinearColor::WHITE,
            texture_id,
            sampler: SamplerKey::LINEAR_CLAMP,
            z_order: 0,
            flip_x: false,
            flip_y: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SpriteCameraUniform {
    view_proj: [[f32; 4]; 4],
}

const _: () = assert!(size_of::<SpriteCameraUniform>() == 64);

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct SpriteInstance {
    pos_size: [f32; 4],
    uv_rect: [f32; 4],
    color: LinearColor,
    origin_rot: [f32; 4],
}

const _: () = assert!(size_of::<SpriteInstance>() == 64);

/// Consecutive instance range sharing one texture and sampler binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpriteDrawRun {
    pub texture_id: TextureId,
    pub sampler: SamplerKey,
    pub range: Range<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SpritePipelineKey {
    target_format: wgpu::TextureFormat,
    blend: BlendMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SpriteTextureKey {
    texture_id: TextureId,
    sampler: SamplerKey,
}

#[derive(Debug)]
struct CachedSpriteBg {
    bind_group: wgpu::BindGroup,
    last_used_frame: u64,
}

/// Prepared sprite submission usable with [`SpriteBatch::render`] across multiple draws.
#[derive(Debug)]
pub struct PreparedSpriteBatch {
    pipeline: Arc<wgpu::RenderPipeline>,
    camera_uniform_offset: u32,
    runs: Vec<SpriteDrawRun>,
}

/// Batched 2D sprite renderer with `z_order` sorting and bounded bind-group caching.
#[derive(Debug)]
pub struct SpriteBatch {
    shader_id: ShaderId,
    camera_layout: wgpu::BindGroupLayout,
    instances_layout: wgpu::BindGroupLayout,
    texture_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipelines: PipelineCache<SpritePipelineKey>,
    uniform_ring: FrameUniformRing,
    camera_bind_group: wgpu::BindGroup,
    instance_buffer: DynamicBuffer<SpriteInstance>,
    instance_bind_group: wgpu::BindGroup,
    instance_capacity: usize,
    bind_groups: HashMap<SpriteTextureKey, CachedSpriteBg>,
    queued: Vec<Sprite>,
    instances: Vec<SpriteInstance>,
    runs: Vec<SpriteDrawRun>,
    frame_index: u64,
}

impl SpriteBatch {
    pub fn new(ctx: &GpuContext, shaders: &mut ShaderRegistry) -> Result<Self, Error2D> {
        let shader_id = shaders.register_source("mani_2d_sprite_batch", WGSL_SPRITE_BATCH);
        let _ = shaders.compile(shader_id, &[])?;

        let device = ctx.device();
        let camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_2d_sprite_camera_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let instances_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_2d_sprite_instances_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mani_2d_sprite_texture_layout"),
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mani_2d_sprite_pipeline_layout"),
            bind_group_layouts: &[&camera_layout, &instances_layout, &texture_layout],
            push_constant_ranges: &[],
        });

        let uniform_ring = FrameUniformRing::new(ctx, INITIAL_UNIFORM_RING_BYTES);
        let camera_bind_group = create_camera_bg(device, &camera_layout, uniform_ring.buffer());

        let instance_buffer = DynamicBuffer::new(
            ctx,
            INITIAL_SPRITE_CAPACITY,
            wgpu::BufferUsages::STORAGE,
            "mani_2d_sprite_instances",
        )?;
        let instance_capacity = instance_buffer.capacity();
        let instance_bind_group =
            create_instances_bg(device, &instances_layout, instance_buffer.buffer());

        Ok(Self {
            shader_id,
            camera_layout,
            instances_layout,
            texture_layout,
            pipeline_layout,
            pipelines: PipelineCache::new(),
            uniform_ring,
            camera_bind_group,
            instance_buffer,
            instance_bind_group,
            instance_capacity,
            bind_groups: HashMap::new(),
            queued: Vec::new(),
            instances: Vec::new(),
            runs: Vec::new(),
            frame_index: 0,
        })
    }

    #[inline]
    pub const fn shader_id(&self) -> ShaderId {
        self.shader_id
    }

    /// Resets per-frame uniform ring state and advances the cache eviction clock.
    pub fn begin_frame(&mut self) {
        self.frame_index = self.frame_index.wrapping_add(1);
        self.uniform_ring.reset();
    }

    /// Clears queued sprites for the next batch build.
    pub fn clear(&mut self) {
        self.queued.clear();
    }

    /// Queues a sprite to be sorted and batched on [`Self::prepare`].
    pub fn push(&mut self, sprite: Sprite) {
        self.queued.push(sprite);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.queued.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.queued.is_empty()
    }

    /// Sorts queued sprites by `z_order`, builds GPU instances, uploads buffers, and caches bind groups.
    pub fn prepare(
        &mut self,
        ctx: &GpuContext,
        shaders: &ShaderRegistry,
        view_proj: Mat4,
        target_format: wgpu::TextureFormat,
        blend: BlendMode,
        textures: &HashMap<TextureId, &GpuTexture>,
    ) -> Result<PreparedSpriteBatch, Error2D> {
        build_sorted_runs(&mut self.queued, &mut self.instances, &mut self.runs);

        let _ = self.instance_buffer.upload(ctx, &self.instances)?;
        if self.instance_buffer.capacity() != self.instance_capacity {
            self.instance_capacity = self.instance_buffer.capacity();
            self.instance_bind_group = create_instances_bg(
                ctx.device(),
                &self.instances_layout,
                self.instance_buffer.buffer(),
            );
        }

        let camera_uniform = SpriteCameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
        };
        let camera_uniform_offset = self.uniform_ring.push(&camera_uniform)?;
        if self.uniform_ring.flush(ctx) {
            self.camera_bind_group = create_camera_bg(
                ctx.device(),
                &self.camera_layout,
                self.uniform_ring.buffer(),
            );
        }

        let pipeline = self.get_or_create_pipeline(ctx, shaders, target_format, blend)?;
        let mut active_runs = Vec::with_capacity(self.runs.len());
        for run in &self.runs {
            let Some(&gpu_tex) = textures.get(&run.texture_id) else {
                continue;
            };
            let key = SpriteTextureKey {
                texture_id: run.texture_id,
                sampler: run.sampler,
            };
            ensure_sprite_bind_group(
                ctx,
                &self.texture_layout,
                &mut self.bind_groups,
                self.frame_index,
                key,
                gpu_tex,
            );
            active_runs.push(run.clone());
        }

        Ok(PreparedSpriteBatch {
            pipeline,
            camera_uniform_offset,
            runs: active_runs,
        })
    }

    /// Encodes a prepared sprite batch into `pass`. Takes `&self` so it can be called repeatedly.
    pub fn render<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        prepared: &'a PreparedSpriteBatch,
    ) {
        if prepared.runs.is_empty() {
            return;
        }
        pass.set_pipeline(&prepared.pipeline);
        pass.set_bind_group(
            0,
            &self.camera_bind_group,
            &[prepared.camera_uniform_offset],
        );
        pass.set_bind_group(1, &self.instance_bind_group, &[]);
        for run in &prepared.runs {
            let key = SpriteTextureKey {
                texture_id: run.texture_id,
                sampler: run.sampler,
            };
            let Some(entry) = self.bind_groups.get(&key) else {
                continue;
            };
            pass.set_bind_group(2, &entry.bind_group, &[]);
            pass.draw(0..6, run.range.clone());
        }
    }

    /// Removes all cached bind groups referencing `texture_id`.
    pub fn evict_texture(&mut self, texture_id: TextureId) {
        self.bind_groups
            .retain(|key, _| key.texture_id != texture_id);
    }

    /// Returns the current number of cached texture bind groups.
    #[inline]
    pub fn cached_bind_group_count(&self) -> usize {
        self.bind_groups.len()
    }

    fn get_or_create_pipeline(
        &mut self,
        ctx: &GpuContext,
        shaders: &ShaderRegistry,
        target_format: wgpu::TextureFormat,
        blend: BlendMode,
    ) -> Result<Arc<wgpu::RenderPipeline>, Error2D> {
        let key = SpritePipelineKey {
            target_format,
            blend,
        };
        let shader_id = self.shader_id;
        let layout = &self.pipeline_layout;
        self.pipelines.get_or_create_render(key, || {
            let (module, _) = shaders.create_wgpu_module(ctx.device(), shader_id, &[])?;
            Ok(ctx
                .device()
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("mani_2d_sprite_pipeline"),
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

/// Builds a standard top-left pixel orthographic projection for 2D sprite rendering.
#[inline]
pub fn ortho_2d(width: f32, height: f32) -> Mat4 {
    Mat4::orthographic_rh(0.0, width.max(1.0), height.max(1.0), 0.0, -1.0, 1.0)
}

fn build_sorted_runs(
    queued: &mut [Sprite],
    instances: &mut Vec<SpriteInstance>,
    runs: &mut Vec<SpriteDrawRun>,
) {
    // Stable sort preserves submission order among sprites with equal z_order.
    queued.sort_by_key(|s| s.z_order);

    instances.clear();
    runs.clear();
    instances.reserve(queued.len());

    for sprite in queued.iter() {
        let Ok(index) = u32::try_from(instances.len()) else {
            break;
        };
        let (u0, u1) = if sprite.flip_x {
            (sprite.uv_max.x, sprite.uv_min.x)
        } else {
            (sprite.uv_min.x, sprite.uv_max.x)
        };
        let (v0, v1) = if sprite.flip_y {
            (sprite.uv_max.y, sprite.uv_min.y)
        } else {
            (sprite.uv_min.y, sprite.uv_max.y)
        };
        let (sin_r, cos_r) = sprite.rotation.sin_cos();

        instances.push(SpriteInstance {
            pos_size: [
                sprite.position.x,
                sprite.position.y,
                sprite.size.x,
                sprite.size.y,
            ],
            uv_rect: [u0, v0, u1, v1],
            color: sprite.color,
            origin_rot: [sprite.origin.x, sprite.origin.y, cos_r, sin_r],
        });

        let next = index.saturating_add(1);
        match runs.last_mut() {
            Some(prev)
                if prev.texture_id == sprite.texture_id
                    && prev.sampler == sprite.sampler
                    && prev.range.end == index =>
            {
                prev.range.end = next;
            }
            _ => {
                runs.push(SpriteDrawRun {
                    texture_id: sprite.texture_id,
                    sampler: sprite.sampler,
                    range: index..next,
                });
            }
        }
    }
}

fn ensure_sprite_bind_group(
    ctx: &GpuContext,
    texture_layout: &wgpu::BindGroupLayout,
    bind_groups: &mut HashMap<SpriteTextureKey, CachedSpriteBg>,
    frame_index: u64,
    key: SpriteTextureKey,
    gpu_tex: &GpuTexture,
) {
    if let Some(entry) = bind_groups.get_mut(&key) {
        entry.last_used_frame = frame_index;
        return;
    }
    if bind_groups.len() >= BIND_GROUP_CACHE_MAX
        && let Some((&oldest, _)) = bind_groups
            .iter()
            .min_by_key(|(_, entry)| entry.last_used_frame)
    {
        bind_groups.remove(&oldest);
    }

    let sampler = ctx.sampler(key.sampler);
    let bind_group = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_2d_sprite_tex_bg"),
        layout: texture_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(gpu_tex.view()),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    bind_groups.insert(
        key,
        CachedSpriteBg {
            bind_group,
            last_used_frame: frame_index,
        },
    );
}

fn create_camera_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_2d_sprite_camera_bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    })
}

fn create_instances_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_2d_sprite_instances_bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sprite_sorting_and_batching_merges_by_texture_and_sampler() {
        let tex_a = TextureId::next();
        let tex_b = TextureId::next();

        let mut s1 = Sprite::new(tex_a, Vec2::new(1.0, 0.0), Vec2::splat(16.0));
        s1.z_order = 10;
        let mut s2 = Sprite::new(tex_b, Vec2::new(2.0, 0.0), Vec2::splat(16.0));
        s2.z_order = 0;
        let mut s3 = Sprite::new(tex_a, Vec2::new(3.0, 0.0), Vec2::splat(16.0));
        s3.z_order = 10;
        let mut s4 = Sprite::new(tex_a, Vec2::new(4.0, 0.0), Vec2::splat(16.0));
        s4.z_order = 10;
        s4.sampler = SamplerKey::NEAREST_CLAMP;

        let mut queued = vec![s1, s2, s3, s4];
        let mut instances = Vec::new();
        let mut runs = Vec::new();
        build_sorted_runs(&mut queued, &mut instances, &mut runs);

        assert_eq!(instances.len(), 4);
        // z_order = 0 comes first (tex_b), then two LINEAR_CLAMP tex_a merged, then NEAREST_CLAMP tex_a.
        assert_eq!(runs.len(), 3);
        assert_eq!(runs[0].texture_id, tex_b);
        assert_eq!(runs[0].range, 0..1);
        assert_eq!(runs[1].texture_id, tex_a);
        assert_eq!(runs[1].sampler, SamplerKey::LINEAR_CLAMP);
        assert_eq!(runs[1].range, 1..3);
        assert_eq!(runs[2].texture_id, tex_a);
        assert_eq!(runs[2].sampler, SamplerKey::NEAREST_CLAMP);
        assert_eq!(runs[2].range, 3..4);
    }

    #[test]
    fn sprite_batch_wgsl_validates_via_shader_registry() {
        let mut shaders = ShaderRegistry::new();
        let id = shaders.register_source("sprite_batch_test", WGSL_SPRITE_BATCH);
        let compiled = shaders.compile(id, &[]).unwrap();
        assert_eq!(compiled.reflection.entry_points.len(), 2);
    }
}
