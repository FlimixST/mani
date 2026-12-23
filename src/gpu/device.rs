use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use thiserror::Error;

use crate::core::surface::{AlphaMode, NativeSurface, PresentMode, SurfaceConfig};

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no compatible GPU adapter found")]
    NoAdapter,
    #[error("failed to request GPU device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    #[error("failed to create surface: {0}")]
    CreateSurface(#[from] wgpu::CreateSurfaceError),
    #[error("invalid native window handle: {0}")]
    Handle(#[from] raw_window_handle::HandleError),
    #[error("surface acquisition failed: {0}")]
    Surface(#[from] wgpu::SurfaceError),
}

fn to_wgpu_present_mode(mode: PresentMode) -> wgpu::PresentMode {
    match mode {
        PresentMode::Fifo => wgpu::PresentMode::Fifo,
        PresentMode::Mailbox => wgpu::PresentMode::Mailbox,
        PresentMode::Immediate => wgpu::PresentMode::Immediate,
    }
}

#[cfg(target_os = "linux")]
fn request_device_with_dmabuf(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue), GpuError> {
    use ash::vk;
    use std::ffi::CStr;

    let open_res: Option<wgpu::hal::OpenDevice<wgpu::hal::api::Vulkan>> = unsafe {
        adapter.as_hal::<wgpu::hal::api::Vulkan, _, _>(|hal_adapter| {
            let hal_adapter = hal_adapter?;
            let raw_instance = hal_adapter.shared_instance().raw_instance();
            let phys = hal_adapter.raw_physical_device();
            let avail = raw_instance
                .enumerate_device_extension_properties(phys)
                .ok()?;
            let has_ext = |target: &CStr| {
                avail.iter().any(|prop| {
                    CStr::from_ptr(prop.extension_name.as_ptr()) == target
                })
            };

            let want = [
                ash::khr::external_memory_fd::NAME,
                ash::ext::external_memory_dma_buf::NAME,
                ash::ext::image_drm_format_modifier::NAME,
            ];
            if !want.iter().all(|&e| has_ext(e)) {
                return None;
            }

            let mut exts = hal_adapter.required_device_extensions(desc.required_features);
            for ext in want {
                if !exts.contains(&ext) {
                    exts.push(ext);
                }
            }
            for dep in [
                ash::khr::external_memory::NAME,
                ash::khr::bind_memory2::NAME,
                ash::khr::image_format_list::NAME,
                ash::khr::sampler_ycbcr_conversion::NAME,
            ] {
                if has_ext(dep) && !exts.contains(&dep) {
                    exts.push(dep);
                }
            }

            let mut enabled_features =
                hal_adapter.physical_device_features(&exts, desc.required_features);
            let family_index = 0u32;
            let priorities = [1.0f32];
            let family_infos = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family_index)
                .queue_priorities(&priorities)];
            let ext_ptrs: Vec<*const std::ffi::c_char> =
                exts.iter().map(|s| s.as_ptr()).collect();
            let pre_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&family_infos)
                .enabled_extension_names(&ext_ptrs);
            let create_info = enabled_features.add_to_device_create(pre_info);

            let raw_device = raw_instance.create_device(phys, &create_info, None).ok()?;
            hal_adapter
                .device_from_raw(
                    raw_device,
                    None,
                    &exts,
                    desc.required_features,
                    &desc.memory_hints,
                    family_index,
                    0,
                )
                .ok()
        })
    };

    if let Some(open_dev) = open_res {
        // SAFETY: open_dev was created from this adapter's Vulkan physical device.
        if let Ok(pair) = unsafe { adapter.create_device_from_hal(open_dev, desc, None) } {
            return Ok(pair);
        }
    }

    Ok(pollster::block_on(adapter.request_device(desc, None))?)
}

#[cfg(not(target_os = "linux"))]
fn request_device_with_dmabuf(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue), GpuError> {
    Ok(pollster::block_on(adapter.request_device(desc, None))?)
}

/// Shared WebGPU device created headless. Windows and offscreen targets attach to a Device.
pub struct Device {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    lost: Arc<AtomicBool>,
}

impl Device {
    pub const SWAPCHAIN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8Unorm;

    pub fn new() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .ok_or(GpuError::NoAdapter)?;

        let desc = wgpu::DeviceDescriptor {
            label: Some("mani-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        };

        let (device, queue) = request_device_with_dmabuf(&adapter, &desc)?;

        let lost = Arc::new(AtomicBool::new(false));
        let lost_flag = Arc::clone(&lost);
        device.set_device_lost_callback(move |reason, message| {
            lost_flag.store(true, Ordering::Release);
            if reason != wgpu::DeviceLostReason::Destroyed {
                log::error!("GPU device lost ({reason:?}): {message}");
            }
        });

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            lost,
        })
    }

    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    pub fn tick(&self) {
        self.device.poll(wgpu::Maintain::Poll);
    }

    pub fn wait_idle(&self) {
        self.device.poll(wgpu::Maintain::Wait);
    }

    pub const fn swapchain_format() -> wgpu::TextureFormat {
        Self::SWAPCHAIN_FORMAT
    }
}

/// Per-window presentation surface backed by a shared Device.
pub struct SurfaceTarget {
    surface: wgpu::Surface<'static>,
    pub width_px: u32,
    pub height_px: u32,
    pub present_mode: wgpu::PresentMode,
    pub alpha_mode: AlphaMode,
    pub format: wgpu::TextureFormat,
}

impl SurfaceTarget {
    /// Creates and configures a presentation surface for a native window handle.
    ///
    /// # Safety
    /// The caller must keep the native display and window valid until this `SurfaceTarget` is dropped.
    pub unsafe fn new(
        device: &Device,
        native_surface: NativeSurface,
        config: SurfaceConfig,
    ) -> Result<Self, GpuError> {
        config.validate();
        let raw_display_handle = native_surface.display_handle()?.as_raw();
        let raw_window_handle = native_surface.window_handle()?.as_raw();

        let target = wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle,
            raw_window_handle,
        };
        // SAFETY: Caller upholds the native handle lifetime contract.
        let surface = unsafe { device.instance.create_surface_unsafe(target)? };

        let caps = surface.get_capabilities(&device.adapter);
        let format = if caps.formats.contains(&Device::SWAPCHAIN_FORMAT) {
            Device::SWAPCHAIN_FORMAT
        } else {
            caps.formats
                .first()
                .copied()
                .unwrap_or(Device::SWAPCHAIN_FORMAT)
        };

        let surface_target = Self {
            surface,
            width_px: config.width_px,
            height_px: config.height_px,
            present_mode: to_wgpu_present_mode(config.present_mode),
            alpha_mode: config.alpha_mode,
            format,
        };
        surface_target.configure(device);
        Ok(surface_target)
    }

    pub fn resize(&mut self, device: &Device, width_px: u32, height_px: u32) {
        if width_px == 0 || height_px == 0 {
            return;
        }
        if self.width_px == width_px && self.height_px == height_px {
            return;
        }
        self.width_px = width_px;
        self.height_px = height_px;
        self.configure(device);
    }

    pub fn set_present_mode(&mut self, device: &Device, mode: PresentMode) {
        let wgpu_mode = to_wgpu_present_mode(mode);
        if self.present_mode == wgpu_mode {
            return;
        }
        self.present_mode = wgpu_mode;
        device.wait_idle();
        self.configure(device);
    }

    pub fn acquire_frame(&mut self, device: &Device) -> Result<wgpu::SurfaceTexture, GpuError> {
        match self.surface.get_current_texture() {
            Ok(frame) => Ok(frame),
            Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
                self.configure(device);
                Ok(self.surface.get_current_texture()?)
            }
            Err(err) => Err(GpuError::Surface(err)),
        }
    }

    fn configure(&self, device: &Device) {
        let alpha_mode = match self.alpha_mode {
            AlphaMode::Opaque => wgpu::CompositeAlphaMode::Opaque,
            AlphaMode::Premultiplied => wgpu::CompositeAlphaMode::PreMultiplied,
        };
        self.surface.configure(
            &device.device,
            &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: self.format,
                width: self.width_px,
                height: self.height_px,
                present_mode: self.present_mode,
                desired_maximum_frame_latency: 2,
                alpha_mode,
                view_formats: vec![],
            },
        );
    }
}

/// Offscreen HDR scene color, optional MSAA color, and depth attachments.
pub struct RenderTarget {
    pub width_px: u32,
    pub height_px: u32,
    pub msaa_samples: u8,
    pub generation: u64,
    pub color_tex: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub msaa_tex: Option<wgpu::Texture>,
    pub msaa_view: Option<wgpu::TextureView>,
    pub depth_tex: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
}

impl RenderTarget {
    pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
    pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

    pub fn new(device: &Device, width_px: u32, height_px: u32, msaa_samples: u8) -> Self {
        assert!(width_px > 0 && height_px > 0);
        assert!(msaa_samples == 1 || msaa_samples == 4);
        let (color_tex, color_view, msaa_tex, msaa_view, depth_tex, depth_view) =
            create_attachments(&device.device, width_px, height_px, msaa_samples);
        Self {
            width_px,
            height_px,
            msaa_samples,
            generation: 1,
            color_tex,
            color_view,
            msaa_tex,
            msaa_view,
            depth_tex,
            depth_view,
        }
    }

    pub fn resize(&mut self, device: &Device, width_px: u32, height_px: u32) {
        if width_px == 0 || height_px == 0 {
            return;
        }
        if self.width_px == width_px && self.height_px == height_px {
            return;
        }
        device.wait_idle();
        self.width_px = width_px;
        self.height_px = height_px;
        self.recreate(device);
    }

    pub fn set_msaa_samples(&mut self, device: &Device, msaa_samples: u8) {
        assert!(msaa_samples == 1 || msaa_samples == 4);
        if self.msaa_samples == msaa_samples {
            return;
        }
        device.wait_idle();
        self.msaa_samples = msaa_samples;
        self.recreate(device);
    }

    fn recreate(&mut self, device: &Device) {
        let (color_tex, color_view, msaa_tex, msaa_view, depth_tex, depth_view) =
            create_attachments(
                &device.device,
                self.width_px,
                self.height_px,
                self.msaa_samples,
            );
        self.color_tex = color_tex;
        self.color_view = color_view;
        self.msaa_tex = msaa_tex;
        self.msaa_view = msaa_view;
        self.depth_tex = depth_tex;
        self.depth_view = depth_view;
        self.generation = self.generation.wrapping_add(1);
    }
}

fn create_attachments(
    device: &wgpu::Device,
    width_px: u32,
    height_px: u32,
    msaa_samples: u8,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    Option<wgpu::Texture>,
    Option<wgpu::TextureView>,
    wgpu::Texture,
    wgpu::TextureView,
) {
    let size = wgpu::Extent3d {
        width: width_px,
        height: height_px,
        depth_or_array_layers: 1,
    };

    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mani-hdr-color"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: RenderTarget::HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let (msaa_tex, msaa_view) = if msaa_samples > 1 {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mani-hdr-msaa"),
            size,
            mip_level_count: 1,
            sample_count: u32::from(msaa_samples),
            dimension: wgpu::TextureDimension::D2,
            format: RenderTarget::HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (Some(tex), Some(view))
    } else {
        (None, None)
    };

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mani-depth"),
        size,
        mip_level_count: 1,
        sample_count: u32::from(msaa_samples),
        dimension: wgpu::TextureDimension::D2,
        format: RenderTarget::DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor {
        aspect: wgpu::TextureAspect::DepthOnly,
        ..Default::default()
    });

    (color_tex, color_view, msaa_tex, msaa_view, depth_tex, depth_view)
}
