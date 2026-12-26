use thiserror::Error;

#[derive(Debug, Error)]
pub enum AppError {
    #[error("event loop error: {0}")]
    EventLoop(#[from] winit::error::EventLoopError),

    #[error("window creation failed: {0}")]
    WindowCreation(#[from] winit::error::OsError),

    #[error("gpu error: {0}")]
    Gpu(#[from] mani_gpu::GpuError),

    #[error("{0}")]
    Custom(String),
}
