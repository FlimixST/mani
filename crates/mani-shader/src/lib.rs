pub mod builtin;
pub mod error;
pub mod material;
pub mod reflect;
pub mod registry;

pub use error::ShaderError;
pub use material::{DynamicMaterial, Material, TextureSlot};
pub use reflect::{
    BindingInfo, BindingKind, EntryPointInfo, ShaderReflection, validate_and_reflect,
};
pub use registry::{CompiledShader, ShaderId, ShaderRegistry};
