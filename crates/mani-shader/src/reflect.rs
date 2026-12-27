use naga::valid::{Capabilities, ValidationFlags, Validator};

use crate::error::ShaderError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryPointInfo {
    pub name: String,
    pub stage: wgpu::ShaderStages,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindingKind {
    UniformBuffer {
        min_size: u64,
    },
    StorageBuffer {
        read_only: bool,
    },
    Texture2D {
        sample_type: wgpu::TextureSampleType,
        multisampled: bool,
    },
    TextureCube,
    TextureDepth {
        multisampled: bool,
    },
    Sampler {
        comparison: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingInfo {
    pub group: u32,
    pub binding: u32,
    pub name: Option<String>,
    pub kind: BindingKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderReflection {
    pub entry_points: Vec<EntryPointInfo>,
    pub bindings: Vec<BindingInfo>,
}

impl ShaderReflection {
    /// Builds `wgpu::BindGroupLayoutEntry` items for a given bind group from reflected WGSL globals.
    pub fn layout_entries_for_group(
        &self,
        group: u32,
        visibility: wgpu::ShaderStages,
    ) -> Vec<wgpu::BindGroupLayoutEntry> {
        self.bindings
            .iter()
            .filter(|b| b.group == group)
            .map(|b| wgpu::BindGroupLayoutEntry {
                binding: b.binding,
                visibility,
                ty: match b.kind {
                    BindingKind::UniformBuffer { min_size } => wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(min_size),
                    },
                    BindingKind::StorageBuffer { read_only } => wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    BindingKind::Texture2D {
                        sample_type,
                        multisampled,
                    } => wgpu::BindingType::Texture {
                        sample_type,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled,
                    },
                    BindingKind::TextureCube => wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    BindingKind::TextureDepth { multisampled } => wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled,
                    },
                    BindingKind::Sampler { comparison } => {
                        wgpu::BindingType::Sampler(if comparison {
                            wgpu::SamplerBindingType::Comparison
                        } else {
                            wgpu::SamplerBindingType::Filtering
                        })
                    }
                },
                count: None,
            })
            .collect()
    }
}

/// Parses, validates, and reflects WGSL on the CPU using `naga` without stalling the GPU.
pub fn validate_and_reflect(wgsl: &str) -> Result<ShaderReflection, ShaderError> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|err| ShaderError::WgslParse {
        message: err.emit_to_string(wgsl),
    })?;

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::default());
    validator
        .validate(&module)
        .map_err(|err| ShaderError::WgslValidation {
            message: err.emit_to_string(wgsl),
        })?;

    let entry_points = module
        .entry_points
        .iter()
        .map(|ep| EntryPointInfo {
            name: ep.name.clone(),
            stage: match ep.stage {
                naga::ShaderStage::Vertex => wgpu::ShaderStages::VERTEX,
                naga::ShaderStage::Task => wgpu::ShaderStages::TASK,
                naga::ShaderStage::Mesh => wgpu::ShaderStages::MESH,
                naga::ShaderStage::Fragment => wgpu::ShaderStages::FRAGMENT,
                naga::ShaderStage::Compute => wgpu::ShaderStages::COMPUTE,
                naga::ShaderStage::RayGeneration
                | naga::ShaderStage::Miss
                | naga::ShaderStage::AnyHit
                | naga::ShaderStage::ClosestHit => wgpu::ShaderStages::NONE,
            },
        })
        .collect();

    let mut bindings = Vec::new();
    for (_, global) in module.global_variables.iter() {
        let Some(ref rb) = global.binding else {
            continue;
        };
        let ty = &module.types[global.ty];
        let kind = match global.space {
            naga::AddressSpace::Uniform => {
                let min_size = u64::from(ty.inner.size(module.to_ctx()));
                BindingKind::UniformBuffer { min_size }
            }
            naga::AddressSpace::Storage { access } => BindingKind::StorageBuffer {
                read_only: !access.contains(naga::StorageAccess::STORE),
            },
            naga::AddressSpace::Handle => reflect_handle_type(&ty.inner),
            _ => continue,
        };
        bindings.push(BindingInfo {
            group: rb.group,
            binding: rb.binding,
            name: global.name.clone(),
            kind,
        });
    }

    bindings.sort_by_key(|b| (b.group, b.binding));
    Ok(ShaderReflection {
        entry_points,
        bindings,
    })
}

fn reflect_handle_type(inner: &naga::TypeInner) -> BindingKind {
    match *inner {
        naga::TypeInner::Sampler { comparison } => BindingKind::Sampler { comparison },
        naga::TypeInner::Image {
            dim,
            arrayed: _,
            class,
        } => match class {
            naga::ImageClass::Depth { multi } => BindingKind::TextureDepth {
                multisampled: multi,
            },
            naga::ImageClass::Sampled { kind, multi } => {
                if dim == naga::ImageDimension::Cube {
                    return BindingKind::TextureCube;
                }
                let sample_type = match kind {
                    naga::ScalarKind::Sint => wgpu::TextureSampleType::Sint,
                    naga::ScalarKind::Uint => wgpu::TextureSampleType::Uint,
                    _ => wgpu::TextureSampleType::Float { filterable: !multi },
                };
                BindingKind::Texture2D {
                    sample_type,
                    multisampled: multi,
                }
            }
            naga::ImageClass::Storage { .. } => BindingKind::StorageBuffer { read_only: false },
            naga::ImageClass::External => BindingKind::Texture2D {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                multisampled: false,
            },
        },
        _ => BindingKind::UniformBuffer { min_size: 0 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_extracts_entry_points_and_bindings() {
        let src = r#"
            struct Params {
                tint: vec4<f32>,
                time: f32,
            };
            @group(1) @binding(0) var<uniform> params: Params;
            @group(1) @binding(1) var tex: texture_2d<f32>;
            @group(1) @binding(2) var samp: sampler;

            @fragment
            fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
                return textureSample(tex, samp, uv) * params.tint;
            }
        "#;

        let info = validate_and_reflect(src).unwrap();
        assert_eq!(info.entry_points.len(), 1);
        assert_eq!(info.entry_points[0].name, "fs_main");
        assert_eq!(info.entry_points[0].stage, wgpu::ShaderStages::FRAGMENT);
        assert_eq!(info.bindings.len(), 3);
        assert_eq!(info.bindings[0].binding, 0);
        assert!(matches!(
            info.bindings[0].kind,
            BindingKind::UniformBuffer { min_size } if min_size >= 20
        ));

        let entries = info.layout_entries_for_group(1, wgpu::ShaderStages::FRAGMENT);
        assert_eq!(entries.len(), 3);
    }

    #[test]
    fn reflect_rejects_invalid_wgsl_without_gpu() {
        let bad = "@fragment fn fs_main() -> @location(0) vec4<f32> { return unknown_var; }";
        assert!(validate_and_reflect(bad).is_err());
    }
}
