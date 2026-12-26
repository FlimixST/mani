use thiserror::Error;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no compatible GPU adapter found")]
    AdapterNotFound,

    #[error("failed to request GPU device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),

    #[error("failed to create window surface: {0}")]
    SurfaceCreation(#[from] wgpu::CreateSurfaceError),

    #[error("surface has no supported formats on this adapter")]
    SurfaceUnsupported,

    #[error("failed to acquire surface texture: {0}")]
    SurfaceAcquire(#[from] wgpu::SurfaceError),

    #[error("invalid GPU dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },

    #[error("buffer size overflow: {bytes} bytes")]
    BufferOverflow { bytes: usize },

    #[error("core error: {0}")]
    Core(#[from] mani_core::CoreError),
}
