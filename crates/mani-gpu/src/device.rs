use std::sync::{Arc, Mutex};

use rustc_hash::FxHashMap;

use crate::error::GpuError;
use crate::texture::SamplerKey;

#[derive(Debug, Clone)]
pub struct GpuConfig {
    pub power_preference: wgpu::PowerPreference,
    pub required_features: wgpu::Features,
    pub required_limits: wgpu::Limits,
    pub backends: wgpu::Backends,
    pub memory_hints: wgpu::MemoryHints,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            power_preference: wgpu::PowerPreference::HighPerformance,
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            backends: wgpu::Backends::PRIMARY,
            memory_hints: wgpu::MemoryHints::Performance,
        }
    }
}

/// Headless-first WebGPU context that can drive zero, one, or many surfaces.
#[derive(Debug)]
pub struct GpuContext {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    sampler_linear_clamp: Arc<wgpu::Sampler>,
    sampler_linear_repeat: Arc<wgpu::Sampler>,
    sampler_nearest_clamp: Arc<wgpu::Sampler>,
    sampler_shadow_compare: Arc<wgpu::Sampler>,
    samplers: Mutex<FxHashMap<SamplerKey, Arc<wgpu::Sampler>>>,
    limits: wgpu::Limits,
}

impl GpuContext {
    pub fn new_headless(config: GpuConfig) -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: config.backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        Self::from_instance(instance, None, config)
    }

    /// Creates a context compatible with an existing `wgpu::Instance` and optional surface.
    pub fn from_instance(
        instance: wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
        config: GpuConfig,
    ) -> Result<Self, GpuError> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: config.power_preference,
            compatible_surface,
            force_fallback_adapter: false,
        }))
        .map_err(|_| GpuError::AdapterNotFound)?;

        let mut effective_config = config;
        let adapter_alignment = adapter.limits().min_uniform_buffer_offset_alignment;
        effective_config
            .required_limits
            .min_uniform_buffer_offset_alignment = effective_config
            .required_limits
            .min_uniform_buffer_offset_alignment
            .min(adapter_alignment);

        let (device, queue) = request_device(&adapter, &effective_config)?;
        let limits = device.limits();
        let sampler_linear_clamp = create_sampler(&device, SamplerKey::LINEAR_CLAMP);
        let sampler_linear_repeat = create_sampler(&device, SamplerKey::LINEAR_REPEAT);
        let sampler_nearest_clamp = create_sampler(&device, SamplerKey::NEAREST_CLAMP);
        let sampler_shadow_compare = create_sampler(&device, SamplerKey::SHADOW_COMPARE);

        Ok(Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue: Arc::new(queue),
            sampler_linear_clamp,
            sampler_linear_repeat,
            sampler_nearest_clamp,
            sampler_shadow_compare,
            samplers: Mutex::new(FxHashMap::default()),
            limits,
        })
    }

    #[inline]
    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }

    #[inline]
    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }

    #[inline]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    #[inline]
    pub fn device_arc(&self) -> Arc<wgpu::Device> {
        Arc::clone(&self.device)
    }

    #[inline]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    #[inline]
    pub fn queue_arc(&self) -> Arc<wgpu::Queue> {
        Arc::clone(&self.queue)
    }

    #[inline]
    pub fn limits(&self) -> &wgpu::Limits {
        &self.limits
    }

    /// Returns a cached sampler for `key`, creating it once on first request.
    pub fn sampler(&self, key: SamplerKey) -> Arc<wgpu::Sampler> {
        match key {
            SamplerKey::LINEAR_CLAMP => return Arc::clone(&self.sampler_linear_clamp),
            SamplerKey::LINEAR_REPEAT => return Arc::clone(&self.sampler_linear_repeat),
            SamplerKey::NEAREST_CLAMP => return Arc::clone(&self.sampler_nearest_clamp),
            SamplerKey::SHADOW_COMPARE => return Arc::clone(&self.sampler_shadow_compare),
            _ => {}
        }
        let mut cache = self
            .samplers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = cache.get(&key) {
            return Arc::clone(existing);
        }
        let sampler = create_sampler(&self.device, key);
        cache.insert(key, Arc::clone(&sampler));
        sampler
    }
}

fn create_sampler(device: &wgpu::Device, key: SamplerKey) -> Arc<wgpu::Sampler> {
    Arc::new(device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("mani_cached_sampler"),
        address_mode_u: key.address_u,
        address_mode_v: key.address_v,
        address_mode_w: key.address_w,
        mag_filter: key.mag_filter,
        min_filter: key.min_filter,
        mipmap_filter: key.mipmap_filter,
        compare: key.compare,
        ..Default::default()
    }))
}

fn request_device(
    adapter: &wgpu::Adapter,
    config: &GpuConfig,
) -> Result<(wgpu::Device, wgpu::Queue), GpuError> {
    #[cfg(all(target_os = "linux", feature = "vulkan-dmabuf"))]
    if let Some(pair) = try_request_vulkan_dmabuf(adapter, config) {
        return Ok(pair);
    }

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("mani_device"),
        required_features: config.required_features,
        required_limits: config.required_limits.clone(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: config.memory_hints.clone(),
        trace: wgpu::Trace::Off,
    }))?;
    Ok((device, queue))
}

#[cfg(all(target_os = "linux", feature = "vulkan-dmabuf"))]
fn try_request_vulkan_dmabuf(
    adapter: &wgpu::Adapter,
    config: &GpuConfig,
) -> Option<(wgpu::Device, wgpu::Queue)> {
    use ash::vk;
    use std::ffi::{CStr, c_char};
    use wgpu::hal::api::Vulkan;

    let required_exts: &[&CStr] = &[
        ash::khr::external_memory::NAME,
        ash::khr::external_memory_fd::NAME,
        ash::ext::external_memory_dma_buf::NAME,
        ash::ext::image_drm_format_modifier::NAME,
    ];

    // SAFETY: We only inspect the underlying Vulkan hal adapter and create a compatible
    // Vulkan device with the same enabled extensions wgpu expects, destroying it on failure.
    let hal_open = unsafe {
        let hal_adapter = adapter.as_hal::<Vulkan>()?;
        let raw_instance = hal_adapter.shared_instance().raw_instance();
        let raw_phys = hal_adapter.raw_physical_device();

        let available = raw_instance
            .enumerate_device_extension_properties(raw_phys)
            .ok()?;
        let has_ext = |target: &CStr| {
            available
                .iter()
                .any(|prop| CStr::from_ptr(prop.extension_name.as_ptr()) == target)
        };
        if !required_exts.iter().all(|ext| has_ext(ext)) {
            return None;
        }

        let queue_families = raw_instance.get_physical_device_queue_family_properties(raw_phys);
        let family_index = queue_families
            .iter()
            .position(|props| {
                props
                    .queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                    && props.queue_count > 0
            })
            .and_then(|idx| u32::try_from(idx).ok())?;

        let mut enabled_exts = hal_adapter.required_device_extensions(config.required_features);
        for ext in required_exts {
            if !enabled_exts.contains(ext) {
                enabled_exts.push(ext);
            }
        }
        let ext_ptrs: Vec<*const c_char> = enabled_exts.iter().map(|ext| ext.as_ptr()).collect();

        let mut features =
            hal_adapter.physical_device_features(&enabled_exts, config.required_features);
        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family_index)
            .queue_priorities(&priorities);
        let create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .enabled_extension_names(&ext_ptrs);
        let create_info = features.add_to_device_create(create_info);

        let raw_device = raw_instance
            .create_device(raw_phys, &create_info, None)
            .ok()?;

        match hal_adapter.device_from_raw(
            raw_device.clone(),
            None,
            &enabled_exts,
            config.required_features,
            &config.required_limits,
            &wgpu::MemoryHints::Performance,
            family_index,
            0,
        ) {
            Ok(open) => Some(open),
            Err(_) => {
                raw_device.destroy_device(None);
                None
            }
        }
    }?;

    let desc = wgpu::DeviceDescriptor {
        label: Some("mani_vulkan_dmabuf_device"),
        required_features: config.required_features,
        required_limits: config.required_limits.clone(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: config.memory_hints.clone(),
        trace: wgpu::Trace::Off,
    };

    // SAFETY: `hal_open` was created directly from `adapter`'s Vulkan physical device.
    unsafe { adapter.create_device_from_hal::<Vulkan>(hal_open, &desc) }.ok()
}
