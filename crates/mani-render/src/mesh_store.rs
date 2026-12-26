use glam::Mat4;
use mani_core::{Aabb, BoundingSphere, Handle, MeshData, Pool, SkinWeights, StaticVertex, SubMesh};
use mani_gpu::{DynamicBuffer, GpuContext};

use crate::error::RenderError;
use crate::uniforms::GpuInstance;

const STATIC_VERTEX_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    0 => Float32x3,
    1 => Float32x3,
    2 => Float32x2,
    3 => Float32x4,
];

const INSTANCE_ATTRS: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![
    4 => Float32x4,
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x4,
    8 => Float32x4,
    9 => Float32x4,
    10 => Float32x4,
];

/// Vertex buffer layout for the 48-byte `StaticVertex` stream.
pub const fn static_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<StaticVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &STATIC_VERTEX_ATTRS,
    }
}

/// Vertex buffer layout for per-instance `GpuInstance` transforms.
pub const fn instance_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<GpuInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRS,
    }
}

/// Buffer allocation plan derived from `MeshData`, ensuring static meshes allocate
/// zero skinning buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshBufferPlan {
    pub vertex_bytes: u64,
    pub index_bytes: u64,
    pub skin_weights_bytes: Option<u64>,
    pub skinned_vertex_bytes: Option<u64>,
    pub bone_count: u32,
}

impl MeshBufferPlan {
    /// Validates `data` and computes exact GPU buffer sizes.
    pub fn from_mesh_data(data: &MeshData, bone_count: Option<u32>) -> Result<Self, RenderError> {
        if data.vertices.is_empty() {
            return Err(RenderError::InvalidMeshData("mesh has no vertices"));
        }
        if data.indices.is_empty() {
            return Err(RenderError::InvalidMeshData("mesh has no indices"));
        }
        let vertex_bytes = u64::try_from(
            data.vertices
                .len()
                .checked_mul(size_of::<StaticVertex>())
                .ok_or(RenderError::InvalidMeshData("vertex buffer size overflow"))?,
        )
        .map_err(|_| RenderError::InvalidMeshData("vertex buffer size overflow"))?;

        let index_bytes = u64::try_from(
            data.indices
                .len()
                .checked_mul(size_of::<u32>())
                .ok_or(RenderError::InvalidMeshData("index buffer size overflow"))?,
        )
        .map_err(|_| RenderError::InvalidMeshData("index buffer size overflow"))?;

        match (&data.skin, bone_count) {
            (None, None) => Ok(Self {
                vertex_bytes,
                index_bytes,
                skin_weights_bytes: None,
                skinned_vertex_bytes: None,
                bone_count: 0,
            }),
            (None, Some(_)) => Err(RenderError::InvalidMeshData(
                "skinned upload requested but MeshData.skin is None",
            )),
            (Some(_), None) => Ok(Self {
                vertex_bytes,
                index_bytes,
                skin_weights_bytes: None,
                skinned_vertex_bytes: None,
                bone_count: 0,
            }),
            (Some(skin), Some(bones)) => {
                if skin.len() != data.vertices.len() {
                    return Err(RenderError::InvalidMeshData(
                        "skin weight count does not match vertex count",
                    ));
                }
                if bones == 0 {
                    return Err(RenderError::InvalidMeshData(
                        "skinned mesh must have at least one bone",
                    ));
                }
                let skin_weights_bytes = u64::try_from(
                    skin.len()
                        .checked_mul(size_of::<SkinWeights>())
                        .ok_or(RenderError::InvalidMeshData("skin buffer size overflow"))?,
                )
                .map_err(|_| RenderError::InvalidMeshData("skin buffer size overflow"))?;

                Ok(Self {
                    vertex_bytes,
                    index_bytes,
                    skin_weights_bytes: Some(skin_weights_bytes),
                    skinned_vertex_bytes: Some(vertex_bytes),
                    bone_count: bones,
                })
            }
        }
    }

    #[inline]
    pub const fn has_skinning(&self) -> bool {
        self.skin_weights_bytes.is_some()
    }
}

/// Optional GPU skinning resources attached only to skinned meshes.
#[derive(Debug)]
pub struct GpuSkinData {
    weights_buffer: wgpu::Buffer,
    bone_matrices: DynamicBuffer<[[f32; 4]; 4]>,
    skinned_vertex_buffer: wgpu::Buffer,
    bone_count: u32,
}

impl GpuSkinData {
    #[inline]
    pub fn weights_buffer(&self) -> &wgpu::Buffer {
        &self.weights_buffer
    }

    #[inline]
    pub fn bone_matrices_buffer(&self) -> &wgpu::Buffer {
        self.bone_matrices.buffer()
    }

    #[inline]
    pub fn skinned_vertex_buffer(&self) -> &wgpu::Buffer {
        &self.skinned_vertex_buffer
    }

    #[inline]
    pub const fn bone_count(&self) -> u32 {
        self.bone_count
    }
}

/// Uploaded GPU mesh with lean static vertex storage and opt-in skinning buffers.
#[derive(Debug)]
pub struct GpuMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    vertex_count: u32,
    index_count: u32,
    submeshes: Vec<SubMesh>,
    bounds: Aabb,
    bounding_sphere: BoundingSphere,
    skin: Option<GpuSkinData>,
}

impl GpuMesh {
    /// Returns the vertex buffer bound during drawing (skinned output when skinned, else static).
    #[inline]
    pub fn render_vertex_buffer(&self) -> &wgpu::Buffer {
        match &self.skin {
            Some(skin) => &skin.skinned_vertex_buffer,
            None => &self.vertex_buffer,
        }
    }

    #[inline]
    pub fn rest_vertex_buffer(&self) -> &wgpu::Buffer {
        &self.vertex_buffer
    }

    #[inline]
    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.index_buffer
    }

    #[inline]
    pub const fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    #[inline]
    pub const fn index_count(&self) -> u32 {
        self.index_count
    }

    #[inline]
    pub fn submeshes(&self) -> &[SubMesh] {
        &self.submeshes
    }

    #[inline]
    pub const fn bounds(&self) -> Aabb {
        self.bounds
    }

    #[inline]
    pub const fn bounding_sphere(&self) -> BoundingSphere {
        self.bounding_sphere
    }

    #[inline]
    pub const fn is_skinned(&self) -> bool {
        self.skin.is_some()
    }

    #[inline]
    pub fn skin(&self) -> Option<&GpuSkinData> {
        self.skin.as_ref()
    }
}

/// Generational store for static and skinned GPU meshes.
#[derive(Debug, Default)]
pub struct MeshStore {
    meshes: Pool<GpuMesh>,
    scratch_bones: Vec<[[f32; 4]; 4]>,
}

impl MeshStore {
    pub fn new() -> Self {
        Self {
            meshes: Pool::new(),
            scratch_bones: Vec::new(),
        }
    }

    /// Uploads a static mesh with only a 48-byte `StaticVertex` buffer and an index buffer.
    pub fn upload(
        &mut self,
        ctx: &GpuContext,
        data: &MeshData,
    ) -> Result<Handle<GpuMesh>, RenderError> {
        let plan = MeshBufferPlan::from_mesh_data(data, None)?;
        let gpu_mesh = create_gpu_mesh(ctx, data, &plan, None)?;
        Ok(self.meshes.insert(gpu_mesh)?)
    }

    /// Uploads a skinned mesh, allocating opt-in skin weight, bone matrix, and output buffers.
    pub fn upload_skinned(
        &mut self,
        ctx: &GpuContext,
        data: &MeshData,
        bone_count: u32,
    ) -> Result<Handle<GpuMesh>, RenderError> {
        let plan = MeshBufferPlan::from_mesh_data(data, Some(bone_count))?;
        let skin_slice = data
            .skin
            .as_deref()
            .ok_or(RenderError::InvalidMeshData("MeshData.skin is None"))?;
        let gpu_mesh = create_gpu_mesh(ctx, data, &plan, Some((skin_slice, bone_count)))?;
        Ok(self.meshes.insert(gpu_mesh)?)
    }

    /// Updates the bone palette for a skinned mesh without allocating.
    pub fn update_bones(
        &mut self,
        ctx: &GpuContext,
        handle: Handle<GpuMesh>,
        matrices: &[Mat4],
    ) -> Result<(), RenderError> {
        let mesh = self
            .meshes
            .get_mut(handle)
            .ok_or(RenderError::InvalidMeshHandle)?;
        let skin = mesh
            .skin
            .as_mut()
            .ok_or(RenderError::InvalidMeshData("mesh is not skinned"))?;

        self.scratch_bones.clear();
        for m in matrices {
            self.scratch_bones.push(m.to_cols_array_2d());
        }
        skin.bone_matrices.upload(ctx, &self.scratch_bones)?;
        Ok(())
    }

    #[inline]
    pub fn get(&self, handle: Handle<GpuMesh>) -> Option<&GpuMesh> {
        self.meshes.get(handle)
    }

    #[inline]
    pub fn remove(&mut self, handle: Handle<GpuMesh>) -> Option<GpuMesh> {
        self.meshes.remove(handle)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.meshes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty()
    }
}

fn create_gpu_mesh(
    ctx: &GpuContext,
    data: &MeshData,
    plan: &MeshBufferPlan,
    skin_input: Option<(&[SkinWeights], u32)>,
) -> Result<GpuMesh, RenderError> {
    let vertex_count = u32::try_from(data.vertices.len())
        .map_err(|_| RenderError::InvalidMeshData("vertex count exceeds u32::MAX"))?;
    let index_count = u32::try_from(data.indices.len())
        .map_err(|_| RenderError::InvalidMeshData("index count exceeds u32::MAX"))?;

    let vertex_usage = if skin_input.is_some() {
        wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
    } else {
        wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST
    };

    let vertex_buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("mani_mesh_vertices"),
        size: plan.vertex_bytes,
        usage: vertex_usage,
        mapped_at_creation: false,
    });
    ctx.queue()
        .write_buffer(&vertex_buffer, 0, bytemuck::cast_slice(&data.vertices));

    let index_buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("mani_mesh_indices"),
        size: plan.index_bytes,
        usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue()
        .write_buffer(&index_buffer, 0, bytemuck::cast_slice(&data.indices));

    let skin = if let Some((weights, bone_count)) = skin_input {
        let weights_bytes = plan
            .skin_weights_bytes
            .ok_or(RenderError::InvalidMeshData("missing skin weights size"))?;
        let skinned_bytes = plan
            .skinned_vertex_bytes
            .ok_or(RenderError::InvalidMeshData("missing skinned vertex size"))?;

        let weights_buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani_mesh_skin_weights"),
            size: weights_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue()
            .write_buffer(&weights_buffer, 0, bytemuck::cast_slice(weights));

        let bone_cap = usize::try_from(bone_count).unwrap_or(1);
        let bone_matrices = DynamicBuffer::new(
            ctx,
            bone_cap,
            wgpu::BufferUsages::STORAGE,
            "mani_mesh_bone_matrices",
        )?;

        let skinned_vertex_buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("mani_mesh_skinned_vertices"),
            size: skinned_bytes,
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue().write_buffer(
            &skinned_vertex_buffer,
            0,
            bytemuck::cast_slice(&data.vertices),
        );

        Some(GpuSkinData {
            weights_buffer,
            bone_matrices,
            skinned_vertex_buffer,
            bone_count,
        })
    } else {
        None
    };

    let submeshes = if data.submeshes.is_empty() {
        vec![SubMesh {
            index_range: 0..index_count,
            material_slot: 0,
        }]
    } else {
        data.submeshes.clone()
    };

    let bounds = data.bounds;
    Ok(GpuMesh {
        vertex_buffer,
        index_buffer,
        vertex_count,
        index_count,
        submeshes,
        bounds,
        bounding_sphere: bounds.bounding_sphere(),
        skin,
    })
}

#[cfg(test)]
mod tests {
    use glam::{Vec2, Vec3, Vec4};
    use mani_gpu::GpuConfig;

    use super::*;

    fn sample_triangle(with_skin: bool) -> MeshData {
        let vertices = vec![
            StaticVertex::new(Vec3::new(0.0, 0.0, 0.0), Vec3::Y, Vec2::ZERO, Vec4::X),
            StaticVertex::new(Vec3::new(1.0, 0.0, 0.0), Vec3::Y, Vec2::X, Vec4::X),
            StaticVertex::new(Vec3::new(0.0, 0.0, 1.0), Vec3::Y, Vec2::Y, Vec4::X),
        ];
        let skin = with_skin.then(|| {
            vec![
                SkinWeights {
                    joints: [0, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                };
                3
            ]
        });
        let bounds = MeshData::compute_bounds(&vertices);
        MeshData {
            vertices,
            skin,
            indices: vec![0, 1, 2],
            submeshes: vec![SubMesh {
                index_range: 0..3,
                material_slot: 0,
            }],
            bounds,
        }
    }

    #[test]
    fn static_mesh_plan_allocates_zero_skinning_buffers() {
        let mesh = sample_triangle(false);
        let plan = MeshBufferPlan::from_mesh_data(&mesh, None).unwrap();
        assert!(!plan.has_skinning());
        assert_eq!(plan.vertex_bytes, 3 * 48);
        assert_eq!(plan.index_bytes, 3 * 4);
        assert_eq!(plan.skin_weights_bytes, None);
        assert_eq!(plan.skinned_vertex_bytes, None);
    }

    #[test]
    fn skinned_mesh_plan_validates_skin_stream_and_bones() {
        let static_mesh = sample_triangle(false);
        assert!(MeshBufferPlan::from_mesh_data(&static_mesh, Some(8)).is_err());

        let skinned_mesh = sample_triangle(true);
        assert!(MeshBufferPlan::from_mesh_data(&skinned_mesh, Some(0)).is_err());

        let plan = MeshBufferPlan::from_mesh_data(&skinned_mesh, Some(8)).unwrap();
        assert!(plan.has_skinning());
        assert_eq!(plan.skin_weights_bytes, Some(3 * 24));
        assert_eq!(plan.skinned_vertex_bytes, Some(3 * 48));
        assert_eq!(plan.bone_count, 8);
    }

    #[test]
    fn mesh_store_separates_static_and_skinned_gpu_buffers() {
        let Ok(ctx) = GpuContext::new_headless(GpuConfig::default()) else {
            return;
        };
        let mut store = MeshStore::new();

        let static_handle = store.upload(&ctx, &sample_triangle(false)).unwrap();
        let skinned_handle = store
            .upload_skinned(&ctx, &sample_triangle(true), 4)
            .unwrap();

        let static_mesh = store.get(static_handle).unwrap();
        assert!(!static_mesh.is_skinned());
        assert!(static_mesh.skin().is_none());

        let skinned_mesh = store.get(skinned_handle).unwrap();
        assert!(skinned_mesh.is_skinned());
        assert_eq!(skinned_mesh.skin().unwrap().bone_count(), 4);

        // Updating bones on a static mesh is rejected; on a skinned mesh it succeeds.
        let bones = [Mat4::IDENTITY; 4];
        assert!(store.update_bones(&ctx, static_handle, &bones).is_err());
        assert!(store.update_bones(&ctx, skinned_handle, &bones).is_ok());

        // Removing invalidates the generational handle.
        assert!(store.remove(static_handle).is_some());
        assert!(store.get(static_handle).is_none());
    }
}
