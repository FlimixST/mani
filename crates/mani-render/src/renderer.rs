use std::num::{NonZeroU32, NonZeroU64};

use glam::{Mat4, Vec3};
use mani_core::{Frustum, Handle, LinearColor};
use mani_gpu::{
    BlendMode, DynamicBuffer, FrameUniformRing, GpuContext, MsaaSamples, PipelineCache,
    RenderPipelineKey, RenderTarget, SamplerKey, TransientTextureDesc, TransientTexturePool,
};
use mani_shader::ShaderRegistry;
use rustc_hash::FxHashMap;

use crate::error::RenderError;
use crate::ibl::{IblBaker, IblEnv, SkyBakeParams};
use crate::lighting::{
    CLUSTER_X, CLUSTER_Y, CLUSTER_Z, ClusteredLightSystem, DirectionalLight, Light,
};
use crate::material_store::{GpuMaterial, MaterialStore};
use crate::mesh_store::{GpuMesh, MeshStore, instance_vertex_layout, static_vertex_layout};
use crate::pass::{PassContext, PassStage, PrepareContext, RenderPassNode};
use crate::post::{AgxTonemapEffect, PostEffect, PostProcessStack};
use crate::shaders::{BuiltinShaders, register_builtin_3d_shaders};
use crate::shadows::{CASCADE_COUNT, CascadeConfig, ShadowMapResources, compute_cascades};
use crate::uniforms::{ClusterCullUniforms, FrameUniforms, GpuInstance, ShadowCascadeUniforms};

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
// High bit distinguishes alpha-tested PBR pipelines from opaque Early-Z PBR pipelines.
const ALPHA_TEST_SHADER_BIT: u64 = 1u64 << 63;
const SKINNING_WORKGROUP_SIZE: u32 = 64;
const SKINNING_CACHE_PRUNE_THRESHOLD: usize = 256;

/// Camera parameters for a single 3D view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera3D {
    pub view: Mat4,
    pub proj: Mat4,
    pub position: Vec3,
    pub near: f32,
    pub far: f32,
}

/// Single mesh-submesh draw submission for a 3D scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawItem {
    pub mesh: Handle<GpuMesh>,
    pub submesh_index: u32,
    pub material: Handle<GpuMaterial>,
    pub world_matrix: Mat4,
    pub cast_shadows: bool,
}

/// Scene state submitted to [`Renderer3D::render_view`].
#[derive(Debug, Clone)]
pub struct SceneFrame {
    pub camera: Camera3D,
    pub sun: DirectionalLight,
    pub ambient_color: LinearColor,
    pub ibl_intensity: f32,
    pub time: f32,
    pub clear_color: LinearColor,
    pub draw_skybox: bool,
    pub lights: Vec<Light>,
    pub draws: Vec<DrawItem>,
}

impl Default for SceneFrame {
    fn default() -> Self {
        Self {
            camera: Camera3D {
                view: Mat4::look_at_rh(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO, Vec3::Y),
                proj: Mat4::perspective_rh(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 200.0),
                position: Vec3::new(0.0, 2.0, 5.0),
                near: 0.1,
                far: 200.0,
            },
            sun: DirectionalLight::default(),
            ambient_color: LinearColor::rgb(0.15, 0.18, 0.22),
            ibl_intensity: 1.0,
            time: 0.0,
            clear_color: LinearColor::rgb(0.04, 0.05, 0.07),
            draw_skybox: true,
            lights: Vec::new(),
            draws: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PreparedDraw {
    pipeline_key: RenderPipelineKey,
    material: Handle<GpuMaterial>,
    mesh: Handle<GpuMesh>,
    submesh_index: u32,
    draw_index: u32,
    distance_sq: f32,
}

#[derive(Debug, Clone, Copy)]
struct ShadowDraw {
    mesh: Handle<GpuMesh>,
    submesh_index: u32,
    draw_index: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct PackedInstanceRanges {
    opaque_start: u32,
    transparent_start: u32,
    shadow_starts: [u32; CASCADE_COUNT],
}

#[derive(Debug)]
struct CachedSkinningState {
    handle: Handle<GpuMesh>,
    bind_group: wgpu::BindGroup,
    bone_buffer_gen: u64,
    dispatched_bone_version: u64,
    dispatched_vertex_version: u64,
}

/// Modular 3D renderer with CSM shadows, clustered forward lighting, IBL,
/// pluggable [`RenderPassNode`]s, and chained [`PostEffect`]s.
#[derive(Debug)]
pub struct Renderer3D {
    shaders: BuiltinShaders,
    frame_ring: FrameUniformRing,
    pipelines: PipelineCache<RenderPipelineKey>,
    transient_pool: TransientTexturePool,
    instances: DynamicBuffer<GpuInstance>,
    shadow_maps: ShadowMapResources,
    cascade_config: CascadeConfig,
    lighting: ClusteredLightSystem,
    ibl: IblEnv,
    frame_bgl: wgpu::BindGroupLayout,
    frame_bind_group: wgpu::BindGroup,
    shadow_bgl: wgpu::BindGroupLayout,
    shadow_bind_group: wgpu::BindGroup,
    skybox_bgl: wgpu::BindGroupLayout,
    skybox_bind_group: wgpu::BindGroup,
    skinning_bgl: wgpu::BindGroupLayout,
    skinning_cache: FxHashMap<u64, CachedSkinningState>,
    custom_passes: Vec<Box<dyn RenderPassNode>>,
    post_stack: PostProcessStack,
    scratch_opaque: Vec<PreparedDraw>,
    scratch_transparent: Vec<PreparedDraw>,
    scratch_instances: Vec<GpuInstance>,
    scratch_shadow_cascades: [Vec<ShadowDraw>; CASCADE_COUNT],
    scratch_skin_meshes: Vec<Handle<GpuMesh>>,
}

impl Renderer3D {
    /// Creates a new 3D renderer, registering all built-in WGSL modules in `registry`
    /// and baking a default procedural sky IBL environment in one submission.
    pub fn new(
        ctx: &GpuContext,
        registry: &mut ShaderRegistry,
        cascade_config: CascadeConfig,
    ) -> Result<Self, RenderError> {
        let shaders = register_builtin_3d_shaders(registry);
        let ibl_baker = IblBaker::new(ctx, registry, &shaders)?;
        let ibl = ibl_baker.bake_procedural_sky(ctx, &SkyBakeParams::default())?;

        let frame_ring = FrameUniformRing::new(ctx, 16 * 1024);
        let pipelines = PipelineCache::new();
        let transient_pool = TransientTexturePool::default();
        let instances =
            DynamicBuffer::new(ctx, 256, wgpu::BufferUsages::VERTEX, "mani_3d_instances")?;
        let shadow_maps = ShadowMapResources::new(ctx.device(), cascade_config.resolution);
        let lighting = ClusteredLightSystem::new(ctx)?;

        let frame_bgl = create_frame_bgl(ctx.device());
        let frame_bind_group = create_frame_bind_group(
            ctx,
            &frame_bgl,
            frame_ring.buffer(),
            &shadow_maps,
            &lighting,
            &ibl,
        );

        let shadow_bgl = create_shadow_bgl(ctx.device());
        let shadow_bind_group =
            create_shadow_bind_group(ctx.device(), &shadow_bgl, frame_ring.buffer());

        let skybox_bgl = create_skybox_bgl(ctx.device());
        let skybox_bind_group =
            create_skybox_bind_group(ctx, &skybox_bgl, frame_ring.buffer(), &ibl);

        let skinning_bgl = create_skinning_bgl(ctx.device());

        let mut post_stack = PostProcessStack::new();
        post_stack.push(Box::new(AgxTonemapEffect::new(ctx, shaders.post_agx)));

        Ok(Self {
            shaders,
            frame_ring,
            pipelines,
            transient_pool,
            instances,
            shadow_maps,
            cascade_config,
            lighting,
            ibl,
            frame_bgl,
            frame_bind_group,
            shadow_bgl,
            shadow_bind_group,
            skybox_bgl,
            skybox_bind_group,
            skinning_bgl,
            skinning_cache: FxHashMap::default(),
            custom_passes: Vec::new(),
            post_stack,
            scratch_opaque: Vec::with_capacity(256),
            scratch_transparent: Vec::with_capacity(64),
            scratch_instances: Vec::with_capacity(256),
            scratch_shadow_cascades: std::array::from_fn(|_| Vec::with_capacity(128)),
            scratch_skin_meshes: Vec::with_capacity(16),
        })
    }

    /// Resets per-frame uniform ring and transient texture pool. Call once at frame start
    /// before one or more [`Self::render_view`] calls.
    pub fn begin_frame(&mut self) {
        self.frame_ring.reset();
        self.transient_pool.begin_frame();
    }

    #[inline]
    pub const fn builtin_shaders(&self) -> BuiltinShaders {
        self.shaders
    }

    #[inline]
    pub fn post_stack(&self) -> &PostProcessStack {
        &self.post_stack
    }

    #[inline]
    pub fn post_stack_mut(&mut self) -> &mut PostProcessStack {
        &mut self.post_stack
    }

    pub fn add_post_effect(&mut self, effect: Box<dyn PostEffect>) {
        self.post_stack.push(effect);
    }

    pub fn add_pass(&mut self, pass: Box<dyn RenderPassNode>) {
        self.custom_passes.push(pass);
    }

    pub fn clear_passes(&mut self) {
        self.custom_passes.clear();
    }

    /// Replaces the active IBL environment and rebuilds frame/skybox bind groups.
    pub fn set_ibl(&mut self, ctx: &GpuContext, ibl: IblEnv) {
        self.ibl = ibl;
        self.rebuild_frame_bind_groups(ctx);
    }

    pub fn invalidate_pipelines(&mut self) {
        self.pipelines.invalidate_all();
    }

    /// Renders a 3D view into `target` using one command submission.
    ///
    /// Safe to call multiple times per frame (multi-view) after [`Self::begin_frame`].
    pub fn render_view(
        &mut self,
        ctx: &GpuContext,
        registry: &ShaderRegistry,
        meshes: &MeshStore,
        materials: &MaterialStore,
        scene: &SceneFrame,
        target: &RenderTarget,
    ) -> Result<(), RenderError> {
        let depth_view = target
            .depth_view()
            .ok_or(RenderError::MissingDepthAttachment)?;
        let desc = target.desc();
        let width = desc.width.get();
        let height = desc.height.get();
        let use_post = self.post_stack.active_count() > 0;
        let scene_format = if use_post { HDR_FORMAT } else { desc.format };
        let scene_msaa = if use_post {
            MsaaSamples::Off
        } else {
            desc.msaa
        };

        let cascades = compute_cascades(
            scene.camera.view,
            scene.camera.proj,
            scene.camera.near,
            scene.camera.far,
            scene.sun.direction,
            &self.cascade_config,
        )?;

        let (light_count, lights_grew) = self.lighting.upload_lights(ctx, &scene.lights)?;
        if lights_grew {
            self.rebuild_frame_bind_groups(ctx);
        }

        let view_proj = scene.camera.proj * scene.camera.view;
        let inv_view_proj = if view_proj.determinant().abs() > 1e-12 {
            view_proj.inverse()
        } else {
            return Err(RenderError::InvalidCamera("view-projection is singular"));
        };
        let inv_proj = if scene.camera.proj.determinant().abs() > 1e-12 {
            scene.camera.proj.inverse()
        } else {
            return Err(RenderError::InvalidCamera("projection matrix is singular"));
        };

        let ranges = self.collect_and_sort_draws(
            meshes,
            materials,
            scene,
            view_proj,
            &cascades,
            scene_format,
            scene_msaa,
        );
        self.instances.upload(ctx, &self.scratch_instances)?;

        let frame_uniforms = build_frame_uniforms(
            scene,
            view_proj,
            inv_view_proj,
            &cascades,
            &self.cascade_config,
            width,
            height,
            light_count,
        );
        let frame_offset = self.frame_ring.push(&frame_uniforms)?;

        let sun_active = scene.sun.intensity > 0.0;
        let mut cascade_offsets = [0u32; CASCADE_COUNT];
        if sun_active {
            for (i, slot) in cascade_offsets.iter_mut().enumerate() {
                let shadow_u = ShadowCascadeUniforms {
                    light_view_proj: cascades.view_proj[i].to_cols_array_2d(),
                };
                *slot = self.frame_ring.push(&shadow_u)?;
            }
        }

        for pass in &mut self.custom_passes {
            let mut prep = PrepareContext {
                ctx,
                frame_ring: &mut self.frame_ring,
                transient: &mut self.transient_pool,
                shaders: registry,
                target_size: (width, height),
            };
            pass.prepare(&mut prep)?;
        }

        if self.frame_ring.flush(ctx) {
            self.rebuild_frame_bind_groups(ctx);
        }

        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mani_renderer_3d_encoder"),
            });

        self.encode_skinning_pass(ctx, registry, meshes, scene, &mut encoder)?;

        if light_count > 0 {
            let cull_pipeline = self.get_or_create_light_cull_pipeline(ctx, registry)?;
            let cull_uniforms = ClusterCullUniforms {
                inv_proj: inv_proj.to_cols_array_2d(),
                view: scene.camera.view.to_cols_array_2d(),
                screen_near_far: [
                    width as f32,
                    height as f32,
                    scene.camera.near,
                    scene.camera.far,
                ],
                counts: [CLUSTER_X, CLUSTER_Y, CLUSTER_Z, light_count],
            };
            self.lighting.dispatch_cull(
                ctx,
                &mut encoder,
                &cull_pipeline,
                &cull_uniforms,
                light_count,
            );
        }

        if sun_active {
            self.encode_shadow_passes(
                ctx,
                registry,
                meshes,
                &mut encoder,
                &cascade_offsets,
                &ranges.shadow_starts,
            )?;
        }

        let hdr_tex = use_post.then(|| {
            self.transient_pool.acquire(
                ctx,
                TransientTextureDesc {
                    width: NonZeroU32::new(width).unwrap_or(NonZeroU32::MIN),
                    height: NonZeroU32::new(height).unwrap_or(NonZeroU32::MIN),
                    format: HDR_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                },
            )
        });

        let (main_color_view, main_resolve_target) = match &hdr_tex {
            Some(tex) => (&tex.view, None),
            None => (target.render_view(), target.resolve_target()),
        };

        self.run_custom_passes(
            PassStage::BeforeMain,
            ctx,
            &mut encoder,
            main_color_view,
            scene_format,
            depth_view,
            target,
            frame_offset,
            meshes,
            materials,
            registry,
        )?;

        self.encode_main_pass(
            ctx,
            registry,
            meshes,
            materials,
            scene,
            &mut encoder,
            main_color_view,
            main_resolve_target,
            depth_view,
            scene_format,
            scene_msaa,
            frame_offset,
            ranges.opaque_start,
            ranges.transparent_start,
        )?;

        self.run_custom_passes(
            PassStage::AfterMain,
            ctx,
            &mut encoder,
            main_color_view,
            scene_format,
            depth_view,
            target,
            frame_offset,
            meshes,
            materials,
            registry,
        )?;

        if let Some(hdr) = hdr_tex {
            self.post_stack.execute_with_depth(
                ctx,
                &mut encoder,
                &mut self.transient_pool,
                &mut self.pipelines,
                registry,
                &hdr.view,
                target.color_view(),
                Some(depth_view),
                HDR_FORMAT,
                desc.format,
                width,
                height,
            )?;
        }

        ctx.queue().submit(std::iter::once(encoder.finish()));
        Ok(())
    }

    fn rebuild_frame_bind_groups(&mut self, ctx: &GpuContext) {
        self.frame_bind_group = create_frame_bind_group(
            ctx,
            &self.frame_bgl,
            self.frame_ring.buffer(),
            &self.shadow_maps,
            &self.lighting,
            &self.ibl,
        );
        self.shadow_bind_group =
            create_shadow_bind_group(ctx.device(), &self.shadow_bgl, self.frame_ring.buffer());
        self.skybox_bind_group =
            create_skybox_bind_group(ctx, &self.skybox_bgl, self.frame_ring.buffer(), &self.ibl);
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_and_sort_draws(
        &mut self,
        meshes: &MeshStore,
        materials: &MaterialStore,
        scene: &SceneFrame,
        view_proj: Mat4,
        cascades: &crate::shadows::CascadeResult,
        color_format: wgpu::TextureFormat,
        msaa: MsaaSamples,
    ) -> PackedInstanceRanges {
        self.scratch_opaque.clear();
        self.scratch_transparent.clear();
        self.scratch_instances.clear();
        for cascade_draws in &mut self.scratch_shadow_cascades {
            cascade_draws.clear();
        }

        let frustum = Frustum::from_view_proj(view_proj);
        let sun_active = scene.sun.intensity > 0.0;
        let cascade_frustums: [Frustum; CASCADE_COUNT] =
            std::array::from_fn(|i| Frustum::from_view_proj(cascades.view_proj[i]));

        for (raw_idx, item) in scene.draws.iter().enumerate() {
            let Ok(draw_index) = u32::try_from(raw_idx) else {
                break;
            };
            let Some(mesh) = meshes.get(item.mesh) else {
                continue;
            };
            let Some(material) = materials.get(item.material) else {
                continue;
            };
            if (item.submesh_index as usize) >= mesh.submeshes().len() {
                continue;
            }

            let world_sphere = mesh.bounding_sphere().transformed_by(item.world_matrix);
            if sun_active && item.cast_shadows {
                for (c, cascade_frustum) in cascade_frustums.iter().enumerate() {
                    if cascade_frustum.intersects_sphere(world_sphere) {
                        self.scratch_shadow_cascades[c].push(ShadowDraw {
                            mesh: item.mesh,
                            submesh_index: item.submesh_index,
                            draw_index,
                        });
                    }
                }
            }

            if !frustum.intersects_sphere(world_sphere) {
                continue;
            }

            let shader_key = if material.is_alpha_tested() {
                material.shader_id().raw() | ALPHA_TEST_SHADER_BIT
            } else {
                material.shader_id().raw()
            };
            let pipeline_key = RenderPipelineKey {
                shader_id: shader_key,
                target_format: color_format,
                depth_format: Some(wgpu::TextureFormat::Depth32Float),
                msaa,
                blend: material.blend_mode(),
                cull_mode: material.cull_mode(),
            };
            let prepared = PreparedDraw {
                pipeline_key,
                material: item.material,
                mesh: item.mesh,
                submesh_index: item.submesh_index,
                draw_index,
                distance_sq: world_sphere.center.distance_squared(scene.camera.position),
            };

            if material.blend_mode() == BlendMode::Opaque {
                self.scratch_opaque.push(prepared);
            } else {
                self.scratch_transparent.push(prepared);
            }
        }

        // Sort opaque draws by coarse front-to-back bucket, then (pipeline, material, mesh, submesh)
        // to retain Early-Z while coalescing identical draws into instanced calls.
        self.scratch_opaque.sort_unstable_by_key(|d| {
            (
                coarse_depth_bucket(d.distance_sq),
                d.pipeline_key.shader_id,
                d.pipeline_key.cull_mode.map_or(0u8, |f| match f {
                    wgpu::Face::Front => 1,
                    wgpu::Face::Back => 2,
                }),
                d.material.to_raw_u64(),
                d.mesh.to_raw_u64(),
                d.submesh_index,
            )
        });

        // Sort transparent draws back-to-front.
        self.scratch_transparent
            .sort_unstable_by(|a, b| b.distance_sq.total_cmp(&a.distance_sq));

        // Sort each shadow cascade by (mesh, submesh) for instanced shadow coalescing.
        for cascade_draws in &mut self.scratch_shadow_cascades {
            cascade_draws.sort_unstable_by_key(|d| (d.mesh.to_raw_u64(), d.submesh_index));
        }

        let opaque_start = u32::try_from(self.scratch_instances.len()).unwrap_or(0);
        for d in &self.scratch_opaque {
            let world = scene.draws[d.draw_index as usize].world_matrix;
            self.scratch_instances
                .push(GpuInstance::from_world_matrix(world));
        }

        let transparent_start = u32::try_from(self.scratch_instances.len()).unwrap_or(0);
        for d in &self.scratch_transparent {
            let world = scene.draws[d.draw_index as usize].world_matrix;
            self.scratch_instances
                .push(GpuInstance::from_world_matrix(world));
        }

        let mut shadow_starts = [0u32; CASCADE_COUNT];
        for (c, cascade_draws) in self.scratch_shadow_cascades.iter().enumerate() {
            shadow_starts[c] = u32::try_from(self.scratch_instances.len()).unwrap_or(0);
            for d in cascade_draws {
                let world = scene.draws[d.draw_index as usize].world_matrix;
                self.scratch_instances
                    .push(GpuInstance::from_world_matrix_shadow_only(world));
            }
        }

        PackedInstanceRanges {
            opaque_start,
            transparent_start,
            shadow_starts,
        }
    }

    fn get_or_create_skinning_pipeline(
        &mut self,
        ctx: &GpuContext,
        registry: &ShaderRegistry,
    ) -> Result<std::sync::Arc<wgpu::ComputePipeline>, RenderError> {
        let shader_id = self.shaders.skinning;
        let skinning_bgl = &self.skinning_bgl;
        self.pipelines
            .get_or_create_compute(shader_id.raw(), || -> Result<_, RenderError> {
                let module = registry.get_or_create_wgpu_module(ctx.device(), shader_id, &[])?;
                let layout = ctx
                    .device()
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("mani_skinning_layout"),
                        bind_group_layouts: &[skinning_bgl],
                        push_constant_ranges: &[],
                    });
                Ok(ctx
                    .device()
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("mani_skinning_pipeline"),
                        layout: Some(&layout),
                        module: &module,
                        entry_point: Some("cs_skin"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    }))
            })
    }

    fn encode_skinning_pass(
        &mut self,
        ctx: &GpuContext,
        registry: &ShaderRegistry,
        meshes: &MeshStore,
        scene: &SceneFrame,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), RenderError> {
        self.scratch_skin_meshes.clear();

        for item in &scene.draws {
            let Some(mesh) = meshes.get(item.mesh) else {
                continue;
            };
            let Some(skin) = mesh.skin() else {
                continue;
            };
            // Version 0 holds the rest pose uploaded at mesh creation.
            if skin.bone_version() == 0 || mesh.vertex_count() == 0 {
                continue;
            }
            let key = item.mesh.to_raw_u64();
            let needs_dispatch = self.skinning_cache.get(&key).is_none_or(|c| {
                c.dispatched_bone_version != skin.bone_version()
                    || c.dispatched_vertex_version != mesh.rest_vertex_version()
            });
            if needs_dispatch {
                self.scratch_skin_meshes.push(item.mesh);
            }
        }

        if self.scratch_skin_meshes.is_empty() {
            return Ok(());
        }

        self.scratch_skin_meshes
            .sort_unstable_by_key(|h| h.to_raw_u64());
        self.scratch_skin_meshes.dedup();

        if self.skinning_cache.len() > SKINNING_CACHE_PRUNE_THRESHOLD {
            self.skinning_cache
                .retain(|_, state| meshes.get(state.handle).is_some());
        }

        let pipeline = self.get_or_create_skinning_pipeline(ctx, registry)?;
        let device = ctx.device();

        // Populate or refresh bind groups before borrowing them inside the compute pass.
        for &handle in &self.scratch_skin_meshes {
            let Some(mesh) = meshes.get(handle) else {
                continue;
            };
            let Some(skin) = mesh.skin() else {
                continue;
            };
            let key = handle.to_raw_u64();
            let rebuild = self
                .skinning_cache
                .get(&key)
                .is_none_or(|c| c.bone_buffer_gen != skin.bone_buffer_gen());
            if rebuild {
                let bind_group = create_skinning_bind_group(device, &self.skinning_bgl, mesh, skin);
                self.skinning_cache.insert(
                    key,
                    CachedSkinningState {
                        handle,
                        bind_group,
                        bone_buffer_gen: skin.bone_buffer_gen(),
                        dispatched_bone_version: 0,
                        dispatched_vertex_version: 0,
                    },
                );
            }
        }

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mani_skinning_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);

        for &handle in &self.scratch_skin_meshes {
            let Some(mesh) = meshes.get(handle) else {
                continue;
            };
            let Some(skin) = mesh.skin() else {
                continue;
            };
            let key = handle.to_raw_u64();
            if let Some(cached) = self.skinning_cache.get_mut(&key) {
                pass.set_bind_group(0, &cached.bind_group, &[]);
                let workgroups = mesh.vertex_count().div_ceil(SKINNING_WORKGROUP_SIZE);
                pass.dispatch_workgroups(workgroups, 1, 1);
                cached.dispatched_bone_version = skin.bone_version();
                cached.dispatched_vertex_version = mesh.rest_vertex_version();
            }
        }

        Ok(())
    }

    fn get_or_create_light_cull_pipeline(
        &mut self,
        ctx: &GpuContext,
        registry: &ShaderRegistry,
    ) -> Result<std::sync::Arc<wgpu::ComputePipeline>, RenderError> {
        let shader_id = self.shaders.light_cull;
        let cull_bgl = self.lighting.cull_bind_group_layout();
        self.pipelines
            .get_or_create_compute(shader_id.raw(), || -> Result<_, RenderError> {
                let module = registry.get_or_create_wgpu_module(ctx.device(), shader_id, &[])?;
                let layout = ctx
                    .device()
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("mani_light_cull_layout"),
                        bind_group_layouts: &[cull_bgl],
                        push_constant_ranges: &[],
                    });
                Ok(ctx
                    .device()
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("mani_light_cull_pipeline"),
                        layout: Some(&layout),
                        module: &module,
                        entry_point: Some("cs_cull_lights"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    }))
            })
    }

    fn encode_shadow_passes(
        &mut self,
        ctx: &GpuContext,
        registry: &ShaderRegistry,
        meshes: &MeshStore,
        encoder: &mut wgpu::CommandEncoder,
        cascade_offsets: &[u32; CASCADE_COUNT],
        shadow_starts: &[u32; CASCADE_COUNT],
    ) -> Result<(), RenderError> {
        let key = RenderPipelineKey {
            shader_id: self.shaders.shadow.raw(),
            target_format: wgpu::TextureFormat::Depth32Float,
            depth_format: Some(wgpu::TextureFormat::Depth32Float),
            msaa: MsaaSamples::Off,
            blend: BlendMode::Opaque,
            cull_mode: Some(wgpu::Face::Back),
        };
        let shadow_bgl = &self.shadow_bgl;
        let shadow_shader = self.shaders.shadow;
        let pipeline = self
            .pipelines
            .get_or_create_render(key, || -> Result<_, RenderError> {
                let module =
                    registry.get_or_create_wgpu_module(ctx.device(), shadow_shader, &[])?;
                let layout = ctx
                    .device()
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("mani_shadow_pipeline_layout"),
                        bind_group_layouts: &[shadow_bgl],
                        push_constant_ranges: &[],
                    });
                Ok(ctx
                    .device()
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("mani_shadow_pipeline"),
                        layout: Some(&layout),
                        vertex: wgpu::VertexState {
                            module: &module,
                            entry_point: Some("vs_shadow"),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            buffers: &[static_vertex_layout(), instance_vertex_layout()],
                        },
                        fragment: None,
                        primitive: wgpu::PrimitiveState {
                            cull_mode: Some(wgpu::Face::Back),
                            ..Default::default()
                        },
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format: wgpu::TextureFormat::Depth32Float,
                            depth_write_enabled: true,
                            depth_compare: wgpu::CompareFunction::LessEqual,
                            stencil: wgpu::StencilState::default(),
                            bias: wgpu::DepthBiasState {
                                constant: 1,
                                slope_scale: 1.0,
                                clamp: 0.0,
                            },
                        }),
                        multisample: wgpu::MultisampleState::default(),
                        multiview: None,
                        cache: None,
                    }))
            })?;

        for (cascade_idx, &offset) in cascade_offsets.iter().enumerate() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mani_shadow_cascade_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self.shadow_maps.cascade_view(cascade_idx),
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            let draws = &self.scratch_shadow_cascades[cascade_idx];
            if draws.is_empty() {
                continue;
            }

            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &self.shadow_bind_group, &[offset]);
            pass.set_vertex_buffer(1, self.instances.buffer().slice(..));

            let base_instance = shadow_starts[cascade_idx];
            let mut last_mesh: Option<Handle<GpuMesh>> = None;
            let mut idx = 0usize;
            while idx < draws.len() {
                let first = draws[idx];
                let mut end = idx + 1;
                while end < draws.len()
                    && draws[end].mesh == first.mesh
                    && draws[end].submesh_index == first.submesh_index
                {
                    end += 1;
                }

                if let Some(mesh) = meshes.get(first.mesh)
                    && let Some(sub) = mesh.submeshes().get(first.submesh_index as usize)
                {
                    if last_mesh != Some(first.mesh) {
                        pass.set_vertex_buffer(0, mesh.render_vertex_buffer().slice(..));
                        pass.set_index_buffer(mesh.index_buffer().slice(..), mesh.index_format());
                        last_mesh = Some(first.mesh);
                    }
                    let inst_start = base_instance.saturating_add(u32::try_from(idx).unwrap_or(0));
                    let inst_end = base_instance.saturating_add(u32::try_from(end).unwrap_or(0));
                    pass.draw_indexed(sub.index_range.clone(), 0, inst_start..inst_end);
                }
                idx = end;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_main_pass(
        &mut self,
        ctx: &GpuContext,
        registry: &ShaderRegistry,
        meshes: &MeshStore,
        materials: &MaterialStore,
        scene: &SceneFrame,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        resolve_target: Option<&wgpu::TextureView>,
        depth_view: &wgpu::TextureView,
        color_format: wgpu::TextureFormat,
        msaa: MsaaSamples,
        frame_offset: u32,
        opaque_start: u32,
        transparent_start: u32,
    ) -> Result<(), RenderError> {
        let skybox_pipeline = if scene.draw_skybox {
            Some(self.get_or_create_skybox_pipeline(ctx, registry, color_format, msaa)?)
        } else {
            None
        };

        // Pre-warm required material pipelines before starting the render pass,
        // deduplicating consecutive identical keys.
        let mut warmed_key: Option<RenderPipelineKey> = None;
        for draw in self
            .scratch_opaque
            .iter()
            .chain(self.scratch_transparent.iter())
        {
            if warmed_key == Some(draw.pipeline_key) {
                continue;
            }
            let Some(mat) = materials.get(draw.material) else {
                continue;
            };
            let key = draw.pipeline_key;
            let frame_bgl = &self.frame_bgl;
            self.pipelines
                .get_or_create_render(key, || -> Result<_, RenderError> {
                    build_mesh_pipeline(ctx, registry, frame_bgl, mat, key)
                })?;
            warmed_key = Some(key);
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mani_main_3d_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: f64::from(scene.clear_color.r),
                        g: f64::from(scene.clear_color.g),
                        b: f64::from(scene.clear_color.b),
                        a: f64::from(scene.clear_color.a),
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        if !self.scratch_opaque.is_empty() {
            pass.set_bind_group(0, &self.frame_bind_group, &[frame_offset]);
            pass.set_vertex_buffer(1, self.instances.buffer().slice(..));
            encode_instanced_draw_list(
                &mut pass,
                &self.scratch_opaque,
                opaque_start,
                meshes,
                materials,
                &mut self.pipelines,
                ctx,
                registry,
                &self.frame_bgl,
            )?;
        }

        // Draw skybox after opaque geometry so hardware Early-Z skips occluded sky pixels.
        if let Some(ref sky_pipe) = skybox_pipeline {
            pass.set_pipeline(sky_pipe);
            pass.set_bind_group(0, &self.skybox_bind_group, &[frame_offset]);
            pass.draw(0..3, 0..1);
        }

        if !self.scratch_transparent.is_empty() {
            pass.set_bind_group(0, &self.frame_bind_group, &[frame_offset]);
            pass.set_vertex_buffer(1, self.instances.buffer().slice(..));
            encode_instanced_draw_list(
                &mut pass,
                &self.scratch_transparent,
                transparent_start,
                meshes,
                materials,
                &mut self.pipelines,
                ctx,
                registry,
                &self.frame_bgl,
            )?;
        }
        Ok(())
    }

    fn get_or_create_skybox_pipeline(
        &mut self,
        ctx: &GpuContext,
        registry: &ShaderRegistry,
        color_format: wgpu::TextureFormat,
        msaa: MsaaSamples,
    ) -> Result<std::sync::Arc<wgpu::RenderPipeline>, RenderError> {
        let key = RenderPipelineKey {
            shader_id: self.shaders.skybox.raw(),
            target_format: color_format,
            depth_format: Some(wgpu::TextureFormat::Depth32Float),
            msaa,
            blend: BlendMode::Opaque,
            cull_mode: None,
        };
        let skybox_bgl = &self.skybox_bgl;
        let skybox_shader = self.shaders.skybox;
        self.pipelines
            .get_or_create_render(key, || -> Result<_, RenderError> {
                let module =
                    registry.get_or_create_wgpu_module(ctx.device(), skybox_shader, &[])?;
                let layout = ctx
                    .device()
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("mani_skybox_layout"),
                        bind_group_layouts: &[skybox_bgl],
                        push_constant_ranges: &[],
                    });
                Ok(ctx
                    .device()
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("mani_skybox_pipeline"),
                        layout: Some(&layout),
                        vertex: wgpu::VertexState {
                            module: &module,
                            entry_point: Some("vs_skybox"),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            buffers: &[],
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &module,
                            entry_point: Some("fs_skybox"),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: color_format,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        primitive: wgpu::PrimitiveState::default(),
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format: wgpu::TextureFormat::Depth32Float,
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

    #[allow(clippy::too_many_arguments)]
    fn run_custom_passes(
        &mut self,
        stage: PassStage,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        color_format: wgpu::TextureFormat,
        depth_view: &wgpu::TextureView,
        target: &RenderTarget,
        frame_uniform_offset: u32,
        meshes: &MeshStore,
        materials: &MaterialStore,
        shaders: &ShaderRegistry,
    ) -> Result<(), RenderError> {
        for pass in &mut self.custom_passes {
            if pass.stage() != stage {
                continue;
            }
            let mut pass_ctx = PassContext {
                ctx,
                encoder,
                color_view,
                color_format,
                depth_view,
                target,
                frame_bind_group: &self.frame_bind_group,
                frame_bgl: &self.frame_bgl,
                frame_uniform_offset,
                meshes,
                materials,
                pipelines: &mut self.pipelines,
                shaders,
                transient: &mut self.transient_pool,
            };
            pass.execute(&mut pass_ctx)?;
        }
        Ok(())
    }
}

#[inline]
fn coarse_depth_bucket(distance_sq: f32) -> u8 {
    // Upper exponent bits of non-negative f32 give monotonic logarithmic distance buckets.
    (distance_sq.max(0.0).to_bits() >> 24) as u8
}

#[allow(clippy::too_many_arguments)]
fn encode_instanced_draw_list(
    pass: &mut wgpu::RenderPass<'_>,
    draws: &[PreparedDraw],
    base_instance: u32,
    meshes: &MeshStore,
    materials: &MaterialStore,
    pipelines: &mut PipelineCache<RenderPipelineKey>,
    ctx: &GpuContext,
    registry: &ShaderRegistry,
    frame_bgl: &wgpu::BindGroupLayout,
) -> Result<(), RenderError> {
    let mut last_key: Option<RenderPipelineKey> = None;
    let mut last_mat: Option<Handle<GpuMaterial>> = None;
    let mut last_mesh: Option<Handle<GpuMesh>> = None;

    let mut idx = 0usize;
    while idx < draws.len() {
        let first = draws[idx];
        let mut end = idx + 1;
        while end < draws.len()
            && draws[end].pipeline_key == first.pipeline_key
            && draws[end].material == first.material
            && draws[end].mesh == first.mesh
            && draws[end].submesh_index == first.submesh_index
        {
            end += 1;
        }

        if let Some(mesh) = meshes.get(first.mesh)
            && let Some(mat) = materials.get(first.material)
            && let Some(sub) = mesh.submeshes().get(first.submesh_index as usize)
        {
            if last_key != Some(first.pipeline_key) {
                let pipe = pipelines.get_or_create_render(first.pipeline_key, || {
                    build_mesh_pipeline(ctx, registry, frame_bgl, mat, first.pipeline_key)
                })?;
                pass.set_pipeline(&pipe);
                last_key = Some(first.pipeline_key);
            }
            if last_mat != Some(first.material) {
                pass.set_bind_group(1, mat.bind_group(), &[]);
                last_mat = Some(first.material);
            }
            if last_mesh != Some(first.mesh) {
                pass.set_vertex_buffer(0, mesh.render_vertex_buffer().slice(..));
                pass.set_index_buffer(mesh.index_buffer().slice(..), mesh.index_format());
                last_mesh = Some(first.mesh);
            }

            let inst_start = base_instance.saturating_add(u32::try_from(idx).unwrap_or(0));
            let inst_end = base_instance.saturating_add(u32::try_from(end).unwrap_or(0));
            pass.draw_indexed(sub.index_range.clone(), 0, inst_start..inst_end);
        }
        idx = end;
    }
    Ok(())
}

fn build_mesh_pipeline(
    ctx: &GpuContext,
    registry: &ShaderRegistry,
    frame_bgl: &wgpu::BindGroupLayout,
    material: &GpuMaterial,
    key: RenderPipelineKey,
) -> Result<wgpu::RenderPipeline, RenderError> {
    let defines: &[&str] = if material.is_alpha_tested() {
        &["ALPHA_TEST"]
    } else {
        &[]
    };
    let module = registry.get_or_create_wgpu_module(ctx.device(), material.shader_id(), defines)?;
    let layout = ctx
        .device()
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mani_mesh_pipeline_layout"),
            bind_group_layouts: &[frame_bgl, material.bind_group_layout()],
            push_constant_ranges: &[],
        });

    let depth_write = key.blend == BlendMode::Opaque;
    Ok(ctx
        .device()
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mani_mesh_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[static_vertex_layout(), instance_vertex_layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: key.target_format,
                    blend: key.blend.to_wgpu(),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: key.cull_mode,
                ..Default::default()
            },
            depth_stencil: key.depth_format.map(|format| wgpu::DepthStencilState {
                format,
                depth_write_enabled: depth_write,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: key.msaa.count(),
                ..Default::default()
            },
            multiview: None,
            cache: None,
        }))
}

#[allow(clippy::too_many_arguments)]
fn build_frame_uniforms(
    scene: &SceneFrame,
    view_proj: Mat4,
    inv_view_proj: Mat4,
    cascades: &crate::shadows::CascadeResult,
    cascade_cfg: &CascadeConfig,
    width: u32,
    height: u32,
    light_count: u32,
) -> FrameUniforms {
    let sun_dir = if scene.sun.direction.length_squared() > 1e-8 {
        scene.sun.direction.normalize()
    } else {
        Vec3::Y
    };
    let res = cascade_cfg.resolution.max(64) as f32;
    let texel_world = |vp: Mat4| -> f32 {
        let inv_radius = Vec3::new(vp.x_axis.x, vp.y_axis.x, vp.z_axis.x)
            .length()
            .max(1e-6);
        2.0 / (inv_radius * res)
    };
    let near = scene.camera.near.max(1e-4);
    let far = scene.camera.far.max(near + 1e-3);
    let log_ratio = (far / near).log2().max(1e-5);
    let z_scale = (CLUSTER_Z as f32) / log_ratio;
    let z_bias = -z_scale * near.log2();

    FrameUniforms {
        view: scene.camera.view.to_cols_array_2d(),
        proj: scene.camera.proj.to_cols_array_2d(),
        view_proj: view_proj.to_cols_array_2d(),
        inv_view_proj: inv_view_proj.to_cols_array_2d(),
        camera_pos: [
            scene.camera.position.x,
            scene.camera.position.y,
            scene.camera.position.z,
            scene.time,
        ],
        camera_params: [
            scene.camera.near,
            scene.camera.far,
            width as f32,
            height as f32,
        ],
        ambient_color: [
            scene.ambient_color.r,
            scene.ambient_color.g,
            scene.ambient_color.b,
            scene.ibl_intensity,
        ],
        sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, scene.sun.intensity],
        sun_color: [
            scene.sun.color.r,
            scene.sun.color.g,
            scene.sun.color.b,
            cascade_cfg.bias,
        ],
        cascade_splits: [
            cascades.splits[0],
            cascades.splits[1],
            cascades.splits[2],
            CASCADE_COUNT as f32,
        ],
        cascade_view_proj: [
            cascades.view_proj[0].to_cols_array_2d(),
            cascades.view_proj[1].to_cols_array_2d(),
            cascades.view_proj[2].to_cols_array_2d(),
        ],
        cluster_counts: [CLUSTER_X, CLUSTER_Y, CLUSTER_Z, light_count],
        cascade_texel_world: [
            texel_world(cascades.view_proj[0]),
            texel_world(cascades.view_proj[1]),
            texel_world(cascades.view_proj[2]),
            1.0 / res,
        ],
        cluster_params: [
            z_scale,
            z_bias,
            (CLUSTER_X as f32) / (width.max(1) as f32),
            (CLUSTER_Y as f32) / (height.max(1) as f32),
        ],
    }
}

fn create_frame_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let frame_size = NonZeroU64::new(u64::try_from(size_of::<FrameUniforms>()).unwrap_or(560));
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani_3d_frame_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: frame_size,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::Cube,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::Cube,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

fn create_frame_bind_group(
    ctx: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    frame_buffer: &wgpu::Buffer,
    shadow_maps: &ShadowMapResources,
    lighting: &ClusteredLightSystem,
    ibl: &IblEnv,
) -> wgpu::BindGroup {
    let shadow_sampler = ctx.sampler(SamplerKey::SHADOW_COMPARE);
    let ibl_sampler = ctx.sampler(SamplerKey::LINEAR_CLAMP);
    let frame_size = NonZeroU64::new(u64::try_from(size_of::<FrameUniforms>()).unwrap_or(560));

    ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_3d_frame_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: frame_buffer,
                    offset: 0,
                    size: frame_size,
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(shadow_maps.array_view()),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&shadow_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: lighting.lights_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: lighting.cluster_indices_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: lighting.cluster_counts_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(ibl.irradiance_view()),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(ibl.prefilter_view()),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(ibl.brdf_lut_view()),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::Sampler(&ibl_sampler),
            },
        ],
    })
}

fn create_shadow_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let size = NonZeroU64::new(u64::try_from(size_of::<ShadowCascadeUniforms>()).unwrap_or(64));
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani_shadow_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: size,
            },
            count: None,
        }],
    })
}

fn create_shadow_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let size = NonZeroU64::new(u64::try_from(size_of::<ShadowCascadeUniforms>()).unwrap_or(64));
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_shadow_bg"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: frame_buffer,
                offset: 0,
                size,
            }),
        }],
    })
}

fn create_skybox_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let frame_size = NonZeroU64::new(u64::try_from(size_of::<FrameUniforms>()).unwrap_or(560));
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani_skybox_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: frame_size,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::Cube,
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
    })
}

fn create_skybox_bind_group(
    ctx: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    frame_buffer: &wgpu::Buffer,
    ibl: &IblEnv,
) -> wgpu::BindGroup {
    let sampler = ctx.sampler(SamplerKey::LINEAR_CLAMP);
    let frame_size = NonZeroU64::new(u64::try_from(size_of::<FrameUniforms>()).unwrap_or(560));
    ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_skybox_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: frame_buffer,
                    offset: 0,
                    size: frame_size,
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(ibl.env_view()),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    })
}

fn create_skinning_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani_skinning_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(16),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

fn create_skinning_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    mesh: &GpuMesh,
    skin: &crate::mesh_store::GpuSkinData,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_skinning_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: skin.params_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: mesh.rest_vertex_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: skin.weights_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: skin.bone_matrices_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: skin.skinned_vertex_buffer().as_entire_binding(),
            },
        ],
    })
}

#[cfg(test)]
mod tests {
    use glam::{Vec2, Vec4};
    use mani_core::{MeshData, SkinWeights, StaticVertex, SubMesh};
    use mani_gpu::{GpuConfig, RenderTargetDesc};

    use crate::material_store::PbrMaterial;

    use super::*;

    #[test]
    fn render_view_dispatches_skinning_compute_after_update_bones() {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };
        let mut registry = ShaderRegistry::new();
        let mut renderer = Renderer3D::new(&ctx, &mut registry, CascadeConfig::default()).unwrap();
        let mut meshes = MeshStore::new();
        let mut materials = MaterialStore::new(&ctx, renderer.builtin_shaders().pbr).unwrap();

        let rest_vertices = vec![
            StaticVertex::new(Vec3::new(0.0, 0.0, 0.0), Vec3::Y, Vec2::ZERO, Vec4::X),
            StaticVertex::new(Vec3::new(1.0, 0.0, 0.0), Vec3::Y, Vec2::X, Vec4::X),
            StaticVertex::new(Vec3::new(0.0, 0.0, 1.0), Vec3::Y, Vec2::Y, Vec4::X),
        ];
        let mesh_data = MeshData {
            bounds: MeshData::compute_bounds(&rest_vertices),
            vertices: rest_vertices.clone(),
            skin: Some(vec![
                SkinWeights {
                    joints: [0, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                };
                3
            ]),
            indices: vec![0, 1, 2],
            submeshes: vec![SubMesh {
                index_range: 0..3,
                material_slot: 0,
            }],
        };

        let mesh_handle = meshes.upload_skinned(&ctx, &mesh_data, 1).unwrap();
        let mat_handle = materials.insert_pbr(&ctx, &PbrMaterial::default()).unwrap();

        let shift = Vec3::new(3.0, -2.0, 5.0);
        meshes
            .update_bones(&ctx, mesh_handle, &[Mat4::from_translation(shift)])
            .unwrap();

        let target = RenderTarget::new(
            &ctx,
            RenderTargetDesc {
                width: NonZeroU32::new(64).unwrap(),
                height: NonZeroU32::new(64).unwrap(),
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                msaa: MsaaSamples::Off,
                with_depth: true,
            },
        );
        let mut scene = SceneFrame::default();
        scene.draws.push(DrawItem {
            mesh: mesh_handle,
            submesh_index: 0,
            material: mat_handle,
            world_matrix: Mat4::IDENTITY,
            cast_shadows: false,
        });

        renderer.begin_frame();
        renderer
            .render_view(&ctx, &registry, &meshes, &materials, &scene, &target)
            .unwrap();

        let byte_len = u64::try_from(rest_vertices.len() * size_of::<StaticVertex>()).unwrap();
        let readback = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani_skinning_test_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let skinned_buf = meshes
            .get(mesh_handle)
            .unwrap()
            .skin()
            .unwrap()
            .skinned_vertex_buffer();
        encoder.copy_buffer_to_buffer(skinned_buf, 0, &readback, 0, byte_len);
        ctx.queue().submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        ctx.device().poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();

        let bytes = slice.get_mapped_range();
        let skinned: &[StaticVertex] = bytemuck::cast_slice(&bytes);
        for (rest, moved) in rest_vertices.iter().zip(skinned.iter()) {
            let expected = Vec3::from_array(rest.position) + shift;
            let actual = Vec3::from_array(moved.position);
            assert!(
                (actual - expected).length() < 1e-4,
                "expected skinned position {expected:?}, got {actual:?}"
            );
        }
    }

    #[test]
    fn render_view_redispatches_skinning_after_update_vertices() {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };
        let mut registry = ShaderRegistry::new();
        let mut renderer = Renderer3D::new(&ctx, &mut registry, CascadeConfig::default()).unwrap();
        let mut meshes = MeshStore::new();
        let mut materials = MaterialStore::new(&ctx, renderer.builtin_shaders().pbr).unwrap();

        let rest_vertices = vec![
            StaticVertex::new(Vec3::new(0.0, 0.0, 0.0), Vec3::Y, Vec2::ZERO, Vec4::X),
            StaticVertex::new(Vec3::new(1.0, 0.0, 0.0), Vec3::Y, Vec2::X, Vec4::X),
            StaticVertex::new(Vec3::new(0.0, 0.0, 1.0), Vec3::Y, Vec2::Y, Vec4::X),
        ];
        let mesh_data = MeshData {
            bounds: MeshData::compute_bounds(&rest_vertices),
            vertices: rest_vertices.clone(),
            skin: Some(vec![
                SkinWeights {
                    joints: [0, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                };
                3
            ]),
            indices: vec![0, 1, 2],
            submeshes: vec![SubMesh {
                index_range: 0..3,
                material_slot: 0,
            }],
        };

        let mesh_handle = meshes.upload_skinned(&ctx, &mesh_data, 1).unwrap();
        let mat_handle = materials.insert_pbr(&ctx, &PbrMaterial::default()).unwrap();

        let shift = Vec3::new(2.0, 1.0, -3.0);
        meshes
            .update_bones(&ctx, mesh_handle, &[Mat4::from_translation(shift)])
            .unwrap();

        let target = RenderTarget::new(
            &ctx,
            RenderTargetDesc {
                width: NonZeroU32::new(64).unwrap(),
                height: NonZeroU32::new(64).unwrap(),
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                msaa: MsaaSamples::Off,
                with_depth: true,
            },
        );
        let mut scene = SceneFrame::default();
        scene.draws.push(DrawItem {
            mesh: mesh_handle,
            submesh_index: 0,
            material: mat_handle,
            world_matrix: Mat4::IDENTITY,
            cast_shadows: false,
        });

        renderer.begin_frame();
        renderer
            .render_view(&ctx, &registry, &meshes, &materials, &scene, &target)
            .unwrap();

        // Update rest vertices (morph) without calling update_bones again.
        let morph_delta = Vec3::new(0.0, 1.5, 0.25);
        let morphed: Vec<StaticVertex> = rest_vertices
            .iter()
            .map(|v| {
                let mut m = *v;
                m.position = (Vec3::from_array(v.position) + morph_delta).to_array();
                m
            })
            .collect();
        meshes.update_vertices(&ctx, mesh_handle, &morphed).unwrap();

        renderer.begin_frame();
        renderer
            .render_view(&ctx, &registry, &meshes, &materials, &scene, &target)
            .unwrap();

        let byte_len = u64::try_from(rest_vertices.len() * size_of::<StaticVertex>()).unwrap();
        let readback = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani_morph_skinning_test_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let skinned_buf = meshes
            .get(mesh_handle)
            .unwrap()
            .skin()
            .unwrap()
            .skinned_vertex_buffer();
        encoder.copy_buffer_to_buffer(skinned_buf, 0, &readback, 0, byte_len);
        ctx.queue().submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        ctx.device().poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();

        let bytes = slice.get_mapped_range();
        let skinned: &[StaticVertex] = bytemuck::cast_slice(&bytes);
        for (rest, moved) in rest_vertices.iter().zip(skinned.iter()) {
            let expected = Vec3::from_array(rest.position) + morph_delta + shift;
            let actual = Vec3::from_array(moved.position);
            assert!(
                (actual - expected).length() < 1e-4,
                "expected morphed+skinned position {expected:?}, got {actual:?}"
            );
        }
    }
}
