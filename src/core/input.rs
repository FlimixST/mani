use super::surface::NativeSurface;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    Unknown = 0,
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
    Num0,
    Num1,
    Num2,
    Num3,
    Num4,
    Num5,
    Num6,
    Num7,
    Num8,
    Num9,
    Escape,
    Enter,
    Tab,
    Backspace,
    Space,
    Left,
    Right,
    Up,
    Down,
    LeftShift,
    RightShift,
    LeftCtrl,
    RightCtrl,
    LeftAlt,
    RightAlt,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
}

impl Key {
    pub const COUNT: usize = Self::F12 as usize + 1;
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left = 0,
    Right = 1,
    Middle = 2,
    X1 = 3,
    X2 = 4,
}

impl MouseButton {
    pub const COUNT: usize = Self::X2 as usize + 1;
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Modifiers {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub super_key: bool,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Event {
    Key {
        key: Key,
        pressed: bool,
        repeat: bool,
        mods: Modifiers,
    },
    MouseMove {
        x: f32,
        y: f32,
    },
    MouseButton {
        button: MouseButton,
        pressed: bool,
        mods: Modifiers,
    },
    MouseScroll {
        dx: f32,
        dy: f32,
    },
    TextCodepoint(char),
    WindowResize {
        width_px: u32,
        height_px: u32,
    },
    WindowFocus(bool),
    WindowClose,
}

pub const MAX_TEXT_CODEPOINTS_PER_FRAME: usize = 64;

/// Windowing-agnostic input state fed by any host event loop via `push_event`.
#[derive(Clone, Debug)]
pub struct InputState {
    keys_down: [bool; Key::COUNT],
    keys_pressed: [bool; Key::COUNT],
    keys_released: [bool; Key::COUNT],
    mouse_down: [bool; MouseButton::COUNT],
    mouse_pressed: [bool; MouseButton::COUNT],
    mouse_released: [bool; MouseButton::COUNT],
    pub mouse_pos: [f32; 2],
    pub mouse_delta: [f32; 2],
    has_mouse_pos: bool,
    pub scroll_delta: [f32; 2],
    pub mods: Modifiers,
    pub focused: bool,
    pub close_requested: bool,
    pub resized_px: Option<[u32; 2]>,
    text_buf: Vec<char>,
}

impl Default for InputState {
    fn default() -> Self {
        Self::new()
    }
}

impl InputState {
    pub fn new() -> Self {
        Self {
            keys_down: [false; Key::COUNT],
            keys_pressed: [false; Key::COUNT],
            keys_released: [false; Key::COUNT],
            mouse_down: [false; MouseButton::COUNT],
            mouse_pressed: [false; MouseButton::COUNT],
            mouse_released: [false; MouseButton::COUNT],
            mouse_pos: [0.0, 0.0],
            mouse_delta: [0.0, 0.0],
            has_mouse_pos: false,
            scroll_delta: [0.0, 0.0],
            mods: Modifiers::default(),
            focused: true,
            close_requested: false,
            resized_px: None,
            text_buf: Vec::with_capacity(MAX_TEXT_CODEPOINTS_PER_FRAME),
        }
    }

    pub fn begin_frame(&mut self) {
        self.keys_pressed.fill(false);
        self.keys_released.fill(false);
        self.mouse_pressed.fill(false);
        self.mouse_released.fill(false);
        self.mouse_delta = [0.0, 0.0];
        self.scroll_delta = [0.0, 0.0];
        self.resized_px = None;
        self.text_buf.clear();
    }

    pub fn push_event(&mut self, event: Event) {
        match event {
            Event::Key {
                key,
                pressed,
                mods,
                ..
            } => {
                let idx = key as usize;
                self.mods = mods;
                if pressed {
                    if !self.keys_down[idx] {
                        self.keys_pressed[idx] = true;
                    }
                    self.keys_down[idx] = true;
                } else {
                    if self.keys_down[idx] {
                        self.keys_released[idx] = true;
                    }
                    self.keys_down[idx] = false;
                }
            }
            Event::MouseMove { x, y } => {
                if self.has_mouse_pos {
                    self.mouse_delta[0] += x - self.mouse_pos[0];
                    self.mouse_delta[1] += y - self.mouse_pos[1];
                }
                self.mouse_pos = [x, y];
                self.has_mouse_pos = true;
            }
            Event::MouseButton {
                button,
                pressed,
                mods,
            } => {
                let idx = button as usize;
                self.mods = mods;
                if pressed {
                    if !self.mouse_down[idx] {
                        self.mouse_pressed[idx] = true;
                    }
                    self.mouse_down[idx] = true;
                } else {
                    if self.mouse_down[idx] {
                        self.mouse_released[idx] = true;
                    }
                    self.mouse_down[idx] = false;
                }
            }
            Event::MouseScroll { dx, dy } => {
                self.scroll_delta[0] += dx;
                self.scroll_delta[1] += dy;
            }
            Event::TextCodepoint(cp) => {
                if self.text_buf.len() < MAX_TEXT_CODEPOINTS_PER_FRAME {
                    self.text_buf.push(cp);
                }
            }
            Event::WindowResize {
                width_px,
                height_px,
            } => {
                self.resized_px = Some([width_px, height_px]);
            }
            Event::WindowFocus(focused) => {
                self.focused = focused;
                if !focused {
                    self.keys_down.fill(false);
                    self.mouse_down.fill(false);
                }
            }
            Event::WindowClose => {
                self.close_requested = true;
            }
        }
    }

    pub fn is_key_down(&self, key: Key) -> bool {
        self.keys_down[key as usize]
    }

    pub fn is_key_pressed(&self, key: Key) -> bool {
        self.keys_pressed[key as usize]
    }

    pub fn is_key_released(&self, key: Key) -> bool {
        self.keys_released[key as usize]
    }

    pub fn is_mouse_down(&self, button: MouseButton) -> bool {
        self.mouse_down[button as usize]
    }

    pub fn is_mouse_pressed(&self, button: MouseButton) -> bool {
        self.mouse_pressed[button as usize]
    }

    pub fn is_mouse_released(&self, button: MouseButton) -> bool {
        self.mouse_released[button as usize]
    }

    pub fn text_input(&self) -> &[char] {
        &self.text_buf
    }
}

/// Optional host window interface for adapters (winit, Wayland shell, etc.).
pub trait WindowHost {
    fn native_surface(&self) -> NativeSurface;
    fn framebuffer_size(&self) -> [u32; 2];
    fn poll_events(&mut self, input: &mut InputState);
    fn should_close(&self) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_state_tracks_edges_mouse_delta_and_focus_loss() {
        let mut input = InputState::new();
        input.begin_frame();
        input.push_event(Event::Key {
            key: Key::W,
            pressed: true,
            repeat: false,
            mods: Modifiers::default(),
        });
        input.push_event(Event::MouseMove { x: 10.0, y: 20.0 });
        input.push_event(Event::MouseMove { x: 15.0, y: 25.0 });

        assert!(input.is_key_down(Key::W));
        assert!(input.is_key_pressed(Key::W));
        assert!((input.mouse_delta[0] - 5.0).abs() < 1e-5);
        assert!((input.mouse_delta[1] - 5.0).abs() < 1e-5);

        input.begin_frame();
        assert!(input.is_key_down(Key::W));
        assert!(!input.is_key_pressed(Key::W));
        assert!(input.mouse_delta[0].abs() < 1e-5);

        input.push_event(Event::WindowFocus(false));
        assert!(!input.is_key_down(Key::W));
    }
}
