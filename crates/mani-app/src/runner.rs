use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use mani_core::{InputEvent, InputState};
use mani_gpu::{GpuConfig, GpuContext, SurfaceConfig, SurfaceTarget};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::error::AppError;
use crate::input_map::translate_window_event;

/// Controls when the runner requests a redraw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RedrawMode {
    /// Requests a redraw every frame (standard for real-time 3D/action games).
    #[default]
    Continuous,
    /// Redraws only on window events or when the app calls `request_redraw()`.
    OnDemand,
}

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub resizable: bool,
    pub transparent: bool,
    pub present_mode: wgpu::PresentMode,
    pub srgb: bool,
    pub redraw_mode: RedrawMode,
    pub gpu: GpuConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            title: "mani".to_owned(),
            width: 1280,
            height: 720,
            resizable: true,
            transparent: false,
            present_mode: wgpu::PresentMode::Fifo,
            srgb: true,
            redraw_mode: RedrawMode::Continuous,
            gpu: GpuConfig::default(),
        }
    }
}

/// Context passed once when the window and GPU surface become ready.
#[derive(Debug)]
pub struct InitContext<'a> {
    pub gpu: &'a GpuContext,
    pub surface: &'a SurfaceTarget<'static>,
    pub window: &'a Window,
}

/// Context passed each frame before rendering.
#[derive(Debug)]
pub struct FrameContext<'a> {
    pub gpu: &'a GpuContext,
    pub surface: &'a SurfaceTarget<'static>,
    pub window: &'a Window,
    pub input: &'a InputState,
    pub dt: f32,
    pub elapsed: f32,
    pub frame_index: u64,
    exit_requested: &'a mut bool,
    redraw_requested: &'a mut bool,
}

impl FrameContext<'_> {
    pub fn request_exit(&mut self) {
        *self.exit_requested = true;
    }

    pub fn request_redraw(&mut self) {
        *self.redraw_requested = true;
    }
}

/// Trait implemented by applications hosted inside `mani-app`.
pub trait App: Sized + 'static {
    fn init(ctx: &mut InitContext<'_>) -> Result<Self, AppError>;

    fn on_event(&mut self, _event: &InputEvent) {}

    fn on_resize(&mut self, _gpu: &GpuContext, _width: u32, _height: u32) {}

    fn update(&mut self, _ctx: &mut FrameContext<'_>) {}

    fn render(
        &mut self,
        ctx: &mut FrameContext<'_>,
        frame: &wgpu::SurfaceTexture,
    ) -> Result<(), AppError>;
}

/// Starts a `winit` event loop and drives `A`.
pub fn run<A: App>(config: AppConfig) -> Result<(), AppError> {
    let event_loop = EventLoop::new()?;
    // Wait avoids 100% CPU busy-spinning; Continuous mode chains request_redraw() per frame.
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut runner = Runner::<A>::new(config);
    event_loop.run_app(&mut runner)?;
    if let Some(err) = runner.fatal_error {
        return Err(err);
    }
    Ok(())
}

struct ActiveState<A> {
    window: Arc<Window>,
    gpu: GpuContext,
    surface: SurfaceTarget<'static>,
    app: A,
    input: InputState,
    event_scratch: Vec<InputEvent>,
    start_time: Instant,
    last_frame: Instant,
    frame_index: u64,
    occluded: bool,
    pending_resize: Option<(u32, u32)>,
    needs_reconfigure: bool,
}

struct Runner<A> {
    config: AppConfig,
    state: Option<ActiveState<A>>,
    fatal_error: Option<AppError>,
}

impl<A> fmt::Debug for Runner<A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runner")
            .field("config", &self.config)
            .field("initialized", &self.state.is_some())
            .finish()
    }
}

impl<A: App> Runner<A> {
    fn new(config: AppConfig) -> Self {
        Self {
            config,
            state: None,
            fatal_error: None,
        }
    }

    fn init_active(&mut self, event_loop: &ActiveEventLoop) -> Result<(), AppError> {
        let attrs = WindowAttributes::default()
            .with_title(self.config.title.clone())
            .with_inner_size(LogicalSize::new(self.config.width, self.config.height))
            .with_resizable(self.config.resizable)
            .with_transparent(self.config.transparent);
        let window = Arc::new(event_loop.create_window(attrs)?);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: self.config.gpu.backends,
            ..wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
                event_loop.owned_display_handle(),
            ))
        });
        let raw_surface = instance
            .create_surface(Arc::clone(&window))
            .map_err(mani_gpu::GpuError::from)?;
        let gpu = GpuContext::from_instance(instance, Some(&raw_surface), self.config.gpu.clone())?;

        let phys = window.inner_size();
        let width = phys.width.max(1);
        let height = phys.height.max(1);
        let mut surface_cfg = SurfaceConfig::new(width, height)?;
        surface_cfg.present_mode = self.config.present_mode;
        surface_cfg.srgb = self.config.srgb;
        if self.config.transparent {
            surface_cfg.alpha_mode = wgpu::CompositeAlphaMode::PreMultiplied;
        }
        let surface = SurfaceTarget::from_surface(&gpu, raw_surface, surface_cfg)?;

        let mut init_ctx = InitContext {
            gpu: &gpu,
            surface: &surface,
            window: &window,
        };
        let app = A::init(&mut init_ctx)?;

        let now = Instant::now();
        window.request_redraw();
        self.state = Some(ActiveState {
            window,
            gpu,
            surface,
            app,
            input: InputState::new(),
            event_scratch: Vec::with_capacity(8),
            start_time: now,
            last_frame: now,
            frame_index: 0,
            occluded: false,
            pending_resize: None,
            needs_reconfigure: false,
        });
        Ok(())
    }
}

impl<A: App> ApplicationHandler for Runner<A> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        if let Err(err) = self.init_active(event_loop) {
            log::error!("failed to initialize app: {err}");
            self.fatal_error = Some(err);
            event_loop.exit();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Occluded(occluded) => {
                state.occluded = occluded;
                if !occluded && self.config.redraw_mode == RedrawMode::Continuous {
                    state.window.request_redraw();
                }
            }
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    state.pending_resize = Some((size.width, size.height));
                    if !state.occluded {
                        state.window.request_redraw();
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if state.occluded {
                    return;
                }

                if let Some((width, height)) = state.pending_resize.take() {
                    if let Err(err) = state.surface.resize(&state.gpu, width, height) {
                        log::error!("surface resize failed: {err}");
                    } else {
                        state.needs_reconfigure = false;
                        state.app.on_resize(&state.gpu, width, height);
                    }
                } else if state.needs_reconfigure {
                    state.surface.reconfigure(&state.gpu);
                    state.needs_reconfigure = false;
                }

                let now = Instant::now();
                let dt = (now - state.last_frame).as_secs_f32().min(0.25);
                let elapsed = (now - state.start_time).as_secs_f32();
                state.last_frame = now;

                let mut exit_requested = false;
                let mut redraw_requested = self.config.redraw_mode == RedrawMode::Continuous;
                {
                    let mut ctx = FrameContext {
                        gpu: &state.gpu,
                        surface: &state.surface,
                        window: &state.window,
                        input: &state.input,
                        dt,
                        elapsed,
                        frame_index: state.frame_index,
                        exit_requested: &mut exit_requested,
                        redraw_requested: &mut redraw_requested,
                    };
                    state.app.update(&mut ctx);
                    if !*ctx.exit_requested {
                        match state.surface.acquire_frame(&state.gpu) {
                            Ok(frame) => {
                                if frame.is_suboptimal() {
                                    state.needs_reconfigure = true;
                                }
                                if let Err(err) = state.app.render(&mut ctx, frame.texture()) {
                                    log::error!("render error: {err}");
                                    self.fatal_error = Some(err);
                                    *ctx.exit_requested = true;
                                } else {
                                    frame.present();
                                }
                            }
                            Err(err) => {
                                log::warn!("surface acquire skipped frame: {err}");
                            }
                        }
                    }
                }

                state.input.begin_frame();
                state.frame_index = state.frame_index.wrapping_add(1);

                if exit_requested {
                    event_loop.exit();
                } else if redraw_requested && !state.occluded {
                    state.window.request_redraw();
                }
            }
            other => {
                state.event_scratch.clear();
                translate_window_event(&other, &mut state.event_scratch);
                let had_events = !state.event_scratch.is_empty();
                for ev in state.event_scratch.drain(..) {
                    state.app.on_event(&ev);
                    state.input.push_event(ev);
                }
                if had_events && !state.occluded && self.config.redraw_mode == RedrawMode::OnDemand
                {
                    state.window.request_redraw();
                }
            }
        }
    }
}
