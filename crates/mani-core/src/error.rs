use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },

    #[error("invalid pixel buffer size: expected {expected} bytes, got {actual}")]
    InvalidBufferSize { expected: usize, actual: usize },

    #[error("image decode failed: {0}")]
    ImageDecode(#[from] image::ImageError),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("pool capacity exceeded (max {max})")]
    PoolCapacityExceeded { max: u32 },
}
