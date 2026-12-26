use std::collections::HashSet;

use glam::Vec2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Key {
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
    Digit0,
    Digit1,
    Digit2,
    Digit3,
    Digit4,
    Digit5,
    Digit6,
    Digit7,
    Digit8,
    Digit9,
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
    Escape,
    Enter,
    Tab,
    Backspace,
    Space,
    Delete,
    Insert,
    Home,
    End,
    PageUp,
    PageDown,
    Left,
    Right,
    Up,
    Down,
    LShift,
    RShift,
    LCtrl,
    RCtrl,
    LAlt,
    RAlt,
    LSuper,
    RSuper,
    Minus,
    Equal,
    BracketLeft,
    BracketRight,
    Backslash,
    Semicolon,
    Quote,
    Comma,
    Period,
    Slash,
    Grave,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
    Back,
    Forward,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Modifiers {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub super_key: bool,
}

#[derive(Debug, Clone)]
pub enum InputEvent {
    KeyDown { key: Key, repeat: bool },
    KeyUp { key: Key },
    MouseMove { position: Vec2 },
    MouseDelta { delta: Vec2 },
    MouseDown { button: MouseButton },
    MouseUp { button: MouseButton },
    MouseScroll { delta: Vec2 },
    TextInput(String),
    ModifiersChanged(Modifiers),
    FocusChanged(bool),
}

/// Host-agnostic input state updated by pushing [`InputEvent`]s from any window backend.
#[derive(Debug, Default)]
pub struct InputState {
    keys_down: HashSet<Key>,
    keys_pressed: HashSet<Key>,
    keys_released: HashSet<Key>,
    mouse_down: HashSet<MouseButton>,
    mouse_pressed: HashSet<MouseButton>,
    mouse_released: HashSet<MouseButton>,
    mouse_position: Vec2,
    mouse_delta: Vec2,
    scroll_delta: Vec2,
    text_buffer: String,
    modifiers: Modifiers,
    focused: bool,
}

impl InputState {
    pub fn new() -> Self {
        Self {
            focused: true,
            ..Self::default()
        }
    }

    /// Clears per-frame edge states and deltas. Call once at the start of each frame.
    pub fn begin_frame(&mut self) {
        self.keys_pressed.clear();
        self.keys_released.clear();
        self.mouse_pressed.clear();
        self.mouse_released.clear();
        self.mouse_delta = Vec2::ZERO;
        self.scroll_delta = Vec2::ZERO;
        self.text_buffer.clear();
    }

    pub fn push_event(&mut self, event: InputEvent) {
        match event {
            InputEvent::KeyDown { key, repeat } => {
                if !repeat && self.keys_down.insert(key) {
                    self.keys_pressed.insert(key);
                }
            }
            InputEvent::KeyUp { key } => {
                if self.keys_down.remove(&key) {
                    self.keys_released.insert(key);
                }
            }
            InputEvent::MouseMove { position } => {
                self.mouse_delta += position - self.mouse_position;
                self.mouse_position = position;
            }
            InputEvent::MouseDelta { delta } => {
                self.mouse_delta += delta;
            }
            InputEvent::MouseDown { button } => {
                if self.mouse_down.insert(button) {
                    self.mouse_pressed.insert(button);
                }
            }
            InputEvent::MouseUp { button } => {
                if self.mouse_down.remove(&button) {
                    self.mouse_released.insert(button);
                }
            }
            InputEvent::MouseScroll { delta } => {
                self.scroll_delta += delta;
            }
            InputEvent::TextInput(text) => {
                self.text_buffer.push_str(&text);
            }
            InputEvent::ModifiersChanged(mods) => {
                self.modifiers = mods;
            }
            InputEvent::FocusChanged(focused) => {
                self.focused = focused;
                if !focused {
                    self.keys_released.extend(self.keys_down.drain());
                    self.mouse_released.extend(self.mouse_down.drain());
                    self.modifiers = Modifiers::default();
                }
            }
        }
    }

    #[inline]
    pub fn is_key_down(&self, key: Key) -> bool {
        self.keys_down.contains(&key)
    }

    #[inline]
    pub fn is_key_pressed(&self, key: Key) -> bool {
        self.keys_pressed.contains(&key)
    }

    #[inline]
    pub fn is_key_released(&self, key: Key) -> bool {
        self.keys_released.contains(&key)
    }

    #[inline]
    pub fn is_mouse_down(&self, button: MouseButton) -> bool {
        self.mouse_down.contains(&button)
    }

    #[inline]
    pub fn is_mouse_pressed(&self, button: MouseButton) -> bool {
        self.mouse_pressed.contains(&button)
    }

    #[inline]
    pub fn is_mouse_released(&self, button: MouseButton) -> bool {
        self.mouse_released.contains(&button)
    }

    #[inline]
    pub const fn mouse_position(&self) -> Vec2 {
        self.mouse_position
    }

    #[inline]
    pub const fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
    }

    #[inline]
    pub const fn scroll_delta(&self) -> Vec2 {
        self.scroll_delta
    }

    #[inline]
    pub fn text(&self) -> &str {
        &self.text_buffer
    }

    #[inline]
    pub const fn modifiers(&self) -> Modifiers {
        self.modifiers
    }

    #[inline]
    pub const fn is_focused(&self) -> bool {
        self.focused
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focus_loss_clears_modifiers_and_emits_release_edges() {
        let mut input = InputState::new();
        input.push_event(InputEvent::ModifiersChanged(Modifiers {
            shift: true,
            ctrl: true,
            ..Modifiers::default()
        }));
        input.push_event(InputEvent::KeyDown {
            key: Key::W,
            repeat: false,
        });
        input.push_event(InputEvent::MouseDown {
            button: MouseButton::Left,
        });
        input.begin_frame();

        input.push_event(InputEvent::FocusChanged(false));
        assert!(!input.is_focused());
        assert!(!input.is_key_down(Key::W));
        assert!(input.is_key_released(Key::W));
        assert!(!input.is_mouse_down(MouseButton::Left));
        assert!(input.is_mouse_released(MouseButton::Left));
        assert_eq!(input.modifiers(), Modifiers::default());
    }
}
