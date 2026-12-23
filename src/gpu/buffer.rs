use std::marker::PhantomData;

use bytemuck::Pod;

use crate::gpu::device::Device;

/// Dynamically growing GPU buffer for per-frame vertex, instance, or storage uploads.
pub struct DynamicBuffer<T: Pod> {
    buffer: Option<wgpu::Buffer>,
    capacity: u32,
    usage: wgpu::BufferUsages,
    label: Option<&'static str>,
    _marker: PhantomData<T>,
}

impl<T: Pod> DynamicBuffer<T> {
    pub fn new(usage: wgpu::BufferUsages, label: Option<&'static str>) -> Self {
        Self {
            buffer: None,
            capacity: 0,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            label,
            _marker: PhantomData,
        }
    }

    pub fn buffer(&self) -> Option<&wgpu::Buffer> {
        self.buffer.as_ref()
    }

    pub const fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Ensures capacity for at least `min_count` elements. Returns true if reallocated.
    pub fn ensure_capacity(&mut self, device: &Device, min_count: u32) -> bool {
        let target_min = min_count.max(1);
        if self.capacity >= target_min && self.buffer.is_some() {
            return false;
        }

        let mut new_cap = if self.capacity == 0 {
            64
        } else {
            self.capacity
        };
        while new_cap < target_min {
            new_cap = new_cap.saturating_mul(2);
            if new_cap == u32::MAX {
                break;
            }
        }

        let size = (new_cap as u64) * (std::mem::size_of::<T>() as u64);
        self.buffer = Some(device.device.create_buffer(&wgpu::BufferDescriptor {
            label: self.label,
            size,
            usage: self.usage,
            mapped_at_creation: false,
        }));
        self.capacity = new_cap;
        true
    }

    /// Uploads items starting at element 0, growing the GPU buffer if needed.
    /// Returns true if the underlying buffer was reallocated.
    pub fn upload(&mut self, device: &Device, items: &[T]) -> bool {
        if items.is_empty() {
            return false;
        }
        let count = items.len() as u32;
        let reallocated = self.ensure_capacity(device, count);
        if let Some(buf) = &self.buffer {
            device.queue.write_buffer(buf, 0, bytemuck::cast_slice(items));
        }
        reallocated
    }
}
