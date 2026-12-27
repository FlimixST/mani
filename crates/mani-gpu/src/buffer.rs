use std::marker::PhantomData;

use bytemuck::Pod;

use crate::device::GpuContext;
use crate::error::GpuError;

/// Growable typed GPU buffer for vertex, index, instance, or storage uploads.
#[derive(Debug)]
pub struct DynamicBuffer<T: Pod> {
    buffer: wgpu::Buffer,
    capacity: usize,
    usage: wgpu::BufferUsages,
    label: &'static str,
    _marker: PhantomData<T>,
}

impl<T: Pod> DynamicBuffer<T> {
    pub fn new(
        ctx: &GpuContext,
        initial_capacity: usize,
        usage: wgpu::BufferUsages,
        label: &'static str,
    ) -> Result<Self, GpuError> {
        let cap = initial_capacity.max(1);
        let byte_size = checked_byte_size::<T>(cap)?;
        let usage = usage | wgpu::BufferUsages::COPY_DST;
        let buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: byte_size,
            usage,
            mapped_at_creation: false,
        });
        Ok(Self {
            buffer,
            capacity: cap,
            usage,
            label,
            _marker: PhantomData,
        })
    }

    pub fn upload(&mut self, ctx: &GpuContext, items: &[T]) -> Result<u32, GpuError> {
        let count = u32::try_from(items.len()).map_err(|_| GpuError::BufferOverflow {
            bytes: items.len().saturating_mul(size_of::<T>()),
        })?;
        if items.is_empty() {
            return Ok(0);
        }
        if items.len() > self.capacity {
            let next_cap = items.len().next_power_of_two().max(self.capacity * 2);
            let byte_size = checked_byte_size::<T>(next_cap)?;
            let bytes = bytemuck::cast_slice(items);
            let buffer = ctx.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: byte_size,
                usage: self.usage,
                mapped_at_creation: true,
            });
            {
                let mut mapped = buffer.slice(..).get_mapped_range_mut();
                mapped.slice(..bytes.len()).copy_from_slice(bytes);
            }
            buffer.unmap();
            self.buffer = buffer;
            self.capacity = next_cap;
            return Ok(count);
        }
        ctx.queue()
            .write_buffer(&self.buffer, 0, bytemuck::cast_slice(items));
        Ok(count)
    }

    #[inline]
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

/// Per-frame dynamic uniform ring allocator.
///
/// Supports arbitrary multi-view / multi-pass draws in a single submission without
/// clobbering earlier uniform writes. Call [`Self::reset`] once at frame start.
#[derive(Debug)]
pub struct FrameUniformRing {
    buffer: wgpu::Buffer,
    alignment: u64,
    capacity_bytes: u64,
    cursor_bytes: u64,
    flushed_bytes: usize,
    staging: Vec<u8>,
}

impl FrameUniformRing {
    pub fn new(ctx: &GpuContext, initial_bytes: u64) -> Self {
        let alignment = u64::from(ctx.limits().min_uniform_buffer_offset_alignment).max(1);
        let capacity_bytes = align_up(initial_bytes.max(alignment), alignment);
        let buffer = create_uniform_buffer(ctx.device(), capacity_bytes, false);
        Self {
            buffer,
            alignment,
            capacity_bytes,
            cursor_bytes: 0,
            flushed_bytes: 0,
            staging: Vec::with_capacity(usize::try_from(capacity_bytes).unwrap_or(65536)),
        }
    }

    /// Resets the write cursor for a new frame.
    pub fn reset(&mut self) {
        self.cursor_bytes = 0;
        self.flushed_bytes = 0;
        self.staging.clear();
    }

    /// Appends uniform bytes into the CPU staging slice and returns the dynamic offset.
    pub fn push_bytes(&mut self, data: &[u8]) -> Result<u32, GpuError> {
        let aligned_len = align_up(data.len() as u64, self.alignment);
        let offset = self.cursor_bytes;
        let offset_u32 = u32::try_from(offset).map_err(|_| GpuError::BufferOverflow {
            bytes: usize::try_from(offset).unwrap_or(usize::MAX),
        })?;

        let new_end = offset
            .checked_add(aligned_len)
            .ok_or(GpuError::BufferOverflow { bytes: usize::MAX })?;
        let new_end_usize =
            usize::try_from(new_end).map_err(|_| GpuError::BufferOverflow { bytes: usize::MAX })?;

        self.staging.extend_from_slice(data);
        self.staging.resize(new_end_usize, 0);
        self.cursor_bytes = new_end;
        Ok(offset_u32)
    }

    pub fn push<T: Pod>(&mut self, value: &T) -> Result<u32, GpuError> {
        self.push_bytes(bytemuck::bytes_of(value))
    }

    /// Uploads newly staged uniforms for this frame.
    /// Returns `true` if the underlying GPU buffer grew and bind groups must be recreated.
    pub fn flush(&mut self, ctx: &GpuContext) -> bool {
        if self.staging.is_empty() {
            return false;
        }
        if self.cursor_bytes > self.capacity_bytes {
            let next_cap = align_up(
                self.cursor_bytes
                    .next_power_of_two()
                    .max(self.capacity_bytes * 2),
                self.alignment,
            );
            let buffer = create_uniform_buffer(ctx.device(), next_cap, true);
            {
                let mut mapped = buffer.slice(..).get_mapped_range_mut();
                mapped
                    .slice(..self.staging.len())
                    .copy_from_slice(&self.staging);
            }
            buffer.unmap();
            self.buffer = buffer;
            self.capacity_bytes = next_cap;
            self.flushed_bytes = self.staging.len();
            return true;
        }
        if self.flushed_bytes < self.staging.len() {
            ctx.queue().write_buffer(
                &self.buffer,
                self.flushed_bytes as u64,
                &self.staging[self.flushed_bytes..],
            );
            self.flushed_bytes = self.staging.len();
        }
        false
    }

    #[inline]
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    #[inline]
    pub const fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Returns a `BufferBinding` sized to one alignment slot for dynamic-offset bind groups.
    #[inline]
    pub fn dynamic_binding(&self, slot_size: u64) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: 0,
            size: std::num::NonZeroU64::new(slot_size.max(1)),
        })
    }
}

fn create_uniform_buffer(
    device: &wgpu::Device,
    size: u64,
    mapped_at_creation: bool,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mani_frame_uniform_ring"),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation,
    })
}

fn checked_byte_size<T: Pod>(count: usize) -> Result<u64, GpuError> {
    let bytes = count
        .checked_mul(size_of::<T>())
        .ok_or(GpuError::BufferOverflow { bytes: usize::MAX })?;
    u64::try_from(bytes.max(4)).map_err(|_| GpuError::BufferOverflow { bytes })
}

#[inline]
pub const fn align_up(value: u64, alignment: u64) -> u64 {
    debug_assert!(alignment > 0 && alignment.is_power_of_two());
    (value + alignment - 1) & !(alignment - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_rounds_to_power_of_two() {
        assert_eq!(align_up(0, 256), 0);
        assert_eq!(align_up(1, 256), 256);
        assert_eq!(align_up(256, 256), 256);
        assert_eq!(align_up(257, 256), 512);
    }
}
