use thiserror::Error;

/// Errors returned by animation, morph target, and glTF loading operations.
#[derive(Debug, Error)]
pub enum AnimError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("core error: {0}")]
    Core(#[from] mani_core::CoreError),

    #[error("gltf error: {0}")]
    Gltf(#[from] gltf::Error),

    #[error("invalid gltf data: {detail}")]
    InvalidGltf { detail: String },

    #[error("invalid buffer index {index} (available {count})")]
    InvalidBufferIndex { index: usize, count: usize },

    #[error("invalid image index {index} (available {count})")]
    InvalidImageIndex { index: usize, count: usize },

    #[error("invalid bone index {index} (bone count {count})")]
    InvalidBoneIndex { index: u32, count: usize },

    #[error("invalid morph target index {index} (target count {count})")]
    InvalidMorphTarget { index: usize, count: usize },

    #[error("index overflow while processing {context}")]
    IndexOverflow { context: &'static str },

    #[error("unsupported image format: {format}")]
    UnsupportedImageFormat { format: String },
}
