use glam::Vec3;
use mani_core::LinearColor;
use mani_gpu::{DynamicBuffer, GpuContext};

use crate::error::RenderError;
use crate::uniforms::{ClusterCullUniforms, GpuLight};

/// Cluster grid X dimension shared with WGSL via `mani::cluster_config`.
pub const CLUSTER_X: u32 = 16;
/// Cluster grid Y dimension shared with WGSL via `mani::cluster_config`.
pub const CLUSTER_Y: u32 = 9;
/// Cluster grid Z (depth slice) dimension shared with WGSL via `mani::cluster_config`.
pub const CLUSTER_Z: u32 = 24;
/// Total number of frustum clusters.
pub const CLUSTER_COUNT: u32 = CLUSTER_X * CLUSTER_Y * CLUSTER_Z;
/// Maximum dynamic lights stored in a single cluster.
pub const MAX_LIGHTS_PER_CLUSTER: u32 = 64;
/// Maximum dynamic lights uploaded per frame.
pub const MAX_LIGHTS: u32 = 1024;

/// Generates the `mani::cluster_config` WGSL module directly from Rust constants
/// so CPU buffer sizing and WGSL indexing cannot drift apart.
pub fn cluster_wgsl_constants() -> String {
    format!(
        "const CLUSTER_X: u32 = {CLUSTER_X}u;\n\
         const CLUSTER_Y: u32 = {CLUSTER_Y}u;\n\
         const CLUSTER_Z: u32 = {CLUSTER_Z}u;\n\
         const CLUSTER_COUNT: u32 = {CLUSTER_COUNT}u;\n\
         const MAX_LIGHTS_PER_CLUSTER: u32 = {MAX_LIGHTS_PER_CLUSTER}u;\n"
    )
}

/// Directional sun light description.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectionalLight {
    /// Unit vector pointing toward the light source.
    pub direction: Vec3,
    pub color: LinearColor,
    pub intensity: f32,
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self {
            direction: Vec3::new(0.4, 0.85, 0.35).normalize(),
            color: LinearColor::WHITE,
            intensity: 3.0,
        }
    }
}

/// Dynamic punctual light type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LightKind {
    Point,
    Spot,
}

/// Dynamic point or spot light evaluated through the clustered forward grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Light {
    pub kind: LightKind,
    pub position: Vec3,
    pub direction: Vec3,
    pub color: LinearColor,
    pub intensity: f32,
    pub range: f32,
    /// Inner cone half-angle in radians (spot lights only).
    pub inner_cone_angle: f32,
    /// Outer cone half-angle in radians (spot lights only).
    pub outer_cone_angle: f32,
}

impl Light {
    pub fn point(position: Vec3, color: LinearColor, intensity: f32, range: f32) -> Self {
        Self {
            kind: LightKind::Point,
            position,
            direction: Vec3::NEG_Y,
            color,
            intensity,
            range: range.max(0.01),
            inner_cone_angle: 0.0,
            outer_cone_angle: 0.0,
        }
    }

    pub fn spot(
        position: Vec3,
        direction: Vec3,
        color: LinearColor,
        intensity: f32,
        range: f32,
        inner_cone_angle: f32,
        outer_cone_angle: f32,
    ) -> Self {
        let dir = if direction.length_squared() > 1e-8 {
            direction.normalize()
        } else {
            Vec3::NEG_Y
        };
        Self {
            kind: LightKind::Spot,
            position,
            direction: dir,
            color,
            intensity,
            range: range.max(0.01),
            inner_cone_angle,
            outer_cone_angle: outer_cone_angle.max(inner_cone_angle),
        }
    }

    pub fn to_gpu(&self) -> GpuLight {
        let kind_val = match self.kind {
            LightKind::Point => 0.0,
            LightKind::Spot => 1.0,
        };
        GpuLight {
            position_type: [self.position.x, self.position.y, self.position.z, kind_val],
            color_intensity: [self.color.r, self.color.g, self.color.b, self.intensity],
            direction_range: [
                self.direction.x,
                self.direction.y,
                self.direction.z,
                self.range.max(0.01),
            ],
            spot_angles: [
                self.inner_cone_angle.cos(),
                self.outer_cone_angle.cos(),
                0.0,
                0.0,
            ],
        }
    }
}

/// GPU buffers and bind groups for clustered forward light culling.
#[derive(Debug)]
pub struct ClusteredLightSystem {
    lights_buffer: DynamicBuffer<GpuLight>,
    cluster_indices: wgpu::Buffer,
    cluster_counts: wgpu::Buffer,
    cull_uniforms: wgpu::Buffer,
    cull_bgl: wgpu::BindGroupLayout,
    cull_bind_group: wgpu::BindGroup,
    scratch_lights: Vec<GpuLight>,
}

impl ClusteredLightSystem {
    pub fn new(ctx: &GpuContext) -> Result<Self, RenderError> {
        let lights_buffer = DynamicBuffer::new(
            ctx,
            64,
            wgpu::BufferUsages::STORAGE,
            "mani_clustered_lights",
        )?;

        let indices_bytes = u64::from(CLUSTER_COUNT) * u64::from(MAX_LIGHTS_PER_CLUSTER) * 4;
        let cluster_indices = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani_cluster_light_indices"),
            size: indices_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let counts_bytes = u64::from(CLUSTER_COUNT) * 4;
        let cluster_counts = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani_cluster_light_counts"),
            size: counts_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let cull_uniforms = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani_cluster_cull_uniforms"),
            size: u64::try_from(size_of::<ClusterCullUniforms>()).unwrap_or(160),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cull_bgl = create_cull_bgl(ctx.device());
        let cull_bind_group = create_cull_bind_group(
            ctx.device(),
            &cull_bgl,
            &cull_uniforms,
            lights_buffer.buffer(),
            &cluster_indices,
            &cluster_counts,
        );

        Ok(Self {
            lights_buffer,
            cluster_indices,
            cluster_counts,
            cull_uniforms,
            cull_bgl,
            cull_bind_group,
            scratch_lights: Vec::with_capacity(64),
        })
    }

    /// Uploads active lights into the GPU storage buffer and returns the clamped light count.
    ///
    /// Returns `(light_count, buffer_reallocated)` so callers can rebuild downstream bind groups
    /// if the light storage buffer grew.
    pub fn upload_lights(
        &mut self,
        ctx: &GpuContext,
        lights: &[Light],
    ) -> Result<(u32, bool), RenderError> {
        let max_count = usize::try_from(MAX_LIGHTS).unwrap_or(1024);
        let clamped_len = lights.len().min(max_count);
        if clamped_len == 0 {
            return Ok((0, false));
        }

        self.scratch_lights.clear();
        for light in &lights[..clamped_len] {
            self.scratch_lights.push(light.to_gpu());
        }

        let prev_cap = self.lights_buffer.capacity();
        let count = self.lights_buffer.upload(ctx, &self.scratch_lights)?;
        let grew = self.lights_buffer.capacity() != prev_cap;
        if grew {
            self.cull_bind_group = create_cull_bind_group(
                ctx.device(),
                &self.cull_bgl,
                &self.cull_uniforms,
                self.lights_buffer.buffer(),
                &self.cluster_indices,
                &self.cluster_counts,
            );
        }
        Ok((count, grew))
    }

    /// Writes view/projection culling uniforms and dispatches the compute pass.
    ///
    /// Skips both uniform upload and compute dispatch when `light_count == 0`.
    pub fn dispatch_cull(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        uniforms: &ClusterCullUniforms,
        light_count: u32,
    ) {
        if light_count == 0 {
            return;
        }
        ctx.queue()
            .write_buffer(&self.cull_uniforms, 0, bytemuck::bytes_of(uniforms));

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mani_cluster_light_cull"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.cull_bind_group, &[]);
        pass.dispatch_workgroups(
            CLUSTER_X.div_ceil(4),
            CLUSTER_Y.div_ceil(4),
            CLUSTER_Z.div_ceil(4),
        );
    }

    #[inline]
    pub fn cull_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.cull_bgl
    }

    #[inline]
    pub fn lights_buffer(&self) -> &wgpu::Buffer {
        self.lights_buffer.buffer()
    }

    #[inline]
    pub fn cluster_indices_buffer(&self) -> &wgpu::Buffer {
        &self.cluster_indices
    }

    #[inline]
    pub fn cluster_counts_buffer(&self) -> &wgpu::Buffer {
        &self.cluster_counts
    }
}

fn create_cull_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mani_cluster_cull_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(
                        u64::try_from(size_of::<ClusterCullUniforms>()).unwrap_or(160),
                    ),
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
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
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

fn create_cull_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniforms: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    indices: &wgpu::Buffer,
    counts: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mani_cluster_cull_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: lights.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: indices.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: counts.as_entire_binding(),
            },
        ],
    })
}
