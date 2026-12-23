use std::ffi::c_void;
use std::num::NonZeroIsize;
use std::ptr::NonNull;

use raw_window_handle::{
    AppKitWindowHandle, DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle,
    RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle,
    Win32WindowHandle, WindowsDisplayHandle, WindowHandle, XlibDisplayHandle, XlibWindowHandle,
};

#[derive(Copy, Clone, Debug)]
pub enum NativeSurface {
    Wayland {
        display: *mut c_void,
        surface: *mut c_void,
    },
    X11 {
        display: *mut c_void,
        window: u32,
    },
    Win32 {
        hinstance: *mut c_void,
        hwnd: *mut c_void,
    },
    Metal {
        layer: *mut c_void,
    },
}

// SAFETY: NativeSurface carries opaque platform handles whose lifetimes are
// guaranteed by the caller for the duration of the GPU surface.
unsafe impl Send for NativeSurface {}
unsafe impl Sync for NativeSurface {}

impl HasDisplayHandle for NativeSurface {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        let raw = match *self {
            Self::Wayland { display, .. } => {
                let ptr = NonNull::new(display).ok_or(HandleError::Unavailable)?;
                RawDisplayHandle::Wayland(WaylandDisplayHandle::new(ptr))
            }
            Self::X11 { display, .. } => {
                RawDisplayHandle::Xlib(XlibDisplayHandle::new(NonNull::new(display), 0))
            }
            Self::Win32 { .. } => RawDisplayHandle::Windows(WindowsDisplayHandle::new()),
            Self::Metal { .. } => RawDisplayHandle::AppKit(raw_window_handle::AppKitDisplayHandle::new()),
        };
        // SAFETY: The caller ensures the native display outlives the handle.
        Ok(unsafe { DisplayHandle::borrow_raw(raw) })
    }
}

impl HasWindowHandle for NativeSurface {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let raw = match *self {
            Self::Wayland { surface, .. } => {
                let ptr = NonNull::new(surface).ok_or(HandleError::Unavailable)?;
                RawWindowHandle::Wayland(WaylandWindowHandle::new(ptr))
            }
            Self::X11 { window, .. } => {
                RawWindowHandle::Xlib(XlibWindowHandle::new(u64::from(window)))
            }
            Self::Win32 { hinstance, hwnd } => {
                let hwnd = NonZeroIsize::new(hwnd as isize).ok_or(HandleError::Unavailable)?;
                let mut handle = Win32WindowHandle::new(hwnd);
                handle.hinstance = NonZeroIsize::new(hinstance as isize);
                RawWindowHandle::Win32(handle)
            }
            Self::Metal { layer } => {
                let ptr = NonNull::new(layer).ok_or(HandleError::Unavailable)?;
                RawWindowHandle::AppKit(AppKitWindowHandle::new(ptr))
            }
        };
        // SAFETY: The caller ensures the native window outlives the handle.
        Ok(unsafe { WindowHandle::borrow_raw(raw) })
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum AlphaMode {
    #[default]
    Opaque,
    Premultiplied,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum PresentMode {
    Fifo,
    #[default]
    Mailbox,
    Immediate,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SurfaceConfig {
    pub width_px: u32,
    pub height_px: u32,
    pub alpha_mode: AlphaMode,
    pub present_mode: PresentMode,
    pub msaa_samples: u8,
}

impl SurfaceConfig {
    pub fn validate(&self) {
        assert!(self.width_px > 0);
        assert!(self.height_px > 0);
        assert!(self.msaa_samples == 1 || self.msaa_samples == 4);
    }
}

impl Default for SurfaceConfig {
    fn default() -> Self {
        Self {
            width_px: 1280,
            height_px: 720,
            alpha_mode: AlphaMode::Opaque,
            present_mode: PresentMode::Mailbox,
            msaa_samples: 4,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_config_validates_dimensions_and_msaa() {
        let cfg = SurfaceConfig {
            width_px: 1280,
            height_px: 720,
            alpha_mode: AlphaMode::Opaque,
            present_mode: PresentMode::Fifo,
            msaa_samples: 4,
        };
        cfg.validate();
        assert_eq!(cfg.width_px, 1280);
    }
}
