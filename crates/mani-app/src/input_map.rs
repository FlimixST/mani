use glam::Vec2;
use mani_core::{InputEvent, Key, Modifiers, MouseButton};
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};

/// Translates a `winit::event::WindowEvent` into zero, one, or two `mani_core::InputEvent`s.
pub fn translate_window_event(event: &WindowEvent, out: &mut Vec<InputEvent>) {
    match event {
        WindowEvent::KeyboardInput { event, .. } => {
            if let PhysicalKey::Code(code) = event.physical_key
                && let Some(key) = map_key_code(code)
            {
                match event.state {
                    ElementState::Pressed => out.push(InputEvent::KeyDown {
                        key,
                        repeat: event.repeat,
                    }),
                    ElementState::Released => out.push(InputEvent::KeyUp { key }),
                }
            }
            if event.state == ElementState::Pressed
                && let Some(text) = event.text.as_deref()
                && !text.is_empty()
                && !text.chars().all(char::is_control)
            {
                out.push(InputEvent::TextInput(text.to_owned()));
            }
        }
        WindowEvent::CursorMoved { position, .. } => {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "cursor coordinates fit in f32 pixel space"
            )]
            let pos = Vec2::new(position.x as f32, position.y as f32);
            out.push(InputEvent::MouseMove { position: pos });
        }
        WindowEvent::MouseInput { state, button, .. } => {
            if let Some(btn) = map_mouse_button(*button) {
                match state {
                    ElementState::Pressed => out.push(InputEvent::MouseDown { button: btn }),
                    ElementState::Released => out.push(InputEvent::MouseUp { button: btn }),
                }
            }
        }
        WindowEvent::MouseWheel { delta, .. } => {
            let v = match *delta {
                MouseScrollDelta::LineDelta(x, y) => Vec2::new(x, y),
                MouseScrollDelta::PixelDelta(pos) =>
                {
                    #[expect(clippy::cast_possible_truncation, reason = "scroll delta fits in f32")]
                    Vec2::new(pos.x as f32, pos.y as f32)
                }
            };
            out.push(InputEvent::MouseScroll { delta: v });
        }
        WindowEvent::ModifiersChanged(mods) => {
            out.push(InputEvent::ModifiersChanged(map_modifiers(mods.state())));
        }
        WindowEvent::Focused(focused) => {
            out.push(InputEvent::FocusChanged(*focused));
        }
        _ => {}
    }
}

pub fn map_modifiers(state: ModifiersState) -> Modifiers {
    Modifiers {
        shift: state.shift_key(),
        ctrl: state.control_key(),
        alt: state.alt_key(),
        super_key: state.super_key(),
    }
}

pub fn map_mouse_button(button: winit::event::MouseButton) -> Option<MouseButton> {
    match button {
        winit::event::MouseButton::Left => Some(MouseButton::Left),
        winit::event::MouseButton::Right => Some(MouseButton::Right),
        winit::event::MouseButton::Middle => Some(MouseButton::Middle),
        winit::event::MouseButton::Back => Some(MouseButton::Back),
        winit::event::MouseButton::Forward => Some(MouseButton::Forward),
        winit::event::MouseButton::Other(_) => None,
    }
}

pub fn map_key_code(code: KeyCode) -> Option<Key> {
    let key = match code {
        KeyCode::KeyA => Key::A,
        KeyCode::KeyB => Key::B,
        KeyCode::KeyC => Key::C,
        KeyCode::KeyD => Key::D,
        KeyCode::KeyE => Key::E,
        KeyCode::KeyF => Key::F,
        KeyCode::KeyG => Key::G,
        KeyCode::KeyH => Key::H,
        KeyCode::KeyI => Key::I,
        KeyCode::KeyJ => Key::J,
        KeyCode::KeyK => Key::K,
        KeyCode::KeyL => Key::L,
        KeyCode::KeyM => Key::M,
        KeyCode::KeyN => Key::N,
        KeyCode::KeyO => Key::O,
        KeyCode::KeyP => Key::P,
        KeyCode::KeyQ => Key::Q,
        KeyCode::KeyR => Key::R,
        KeyCode::KeyS => Key::S,
        KeyCode::KeyT => Key::T,
        KeyCode::KeyU => Key::U,
        KeyCode::KeyV => Key::V,
        KeyCode::KeyW => Key::W,
        KeyCode::KeyX => Key::X,
        KeyCode::KeyY => Key::Y,
        KeyCode::KeyZ => Key::Z,
        KeyCode::Digit0 => Key::Digit0,
        KeyCode::Digit1 => Key::Digit1,
        KeyCode::Digit2 => Key::Digit2,
        KeyCode::Digit3 => Key::Digit3,
        KeyCode::Digit4 => Key::Digit4,
        KeyCode::Digit5 => Key::Digit5,
        KeyCode::Digit6 => Key::Digit6,
        KeyCode::Digit7 => Key::Digit7,
        KeyCode::Digit8 => Key::Digit8,
        KeyCode::Digit9 => Key::Digit9,
        KeyCode::F1 => Key::F1,
        KeyCode::F2 => Key::F2,
        KeyCode::F3 => Key::F3,
        KeyCode::F4 => Key::F4,
        KeyCode::F5 => Key::F5,
        KeyCode::F6 => Key::F6,
        KeyCode::F7 => Key::F7,
        KeyCode::F8 => Key::F8,
        KeyCode::F9 => Key::F9,
        KeyCode::F10 => Key::F10,
        KeyCode::F11 => Key::F11,
        KeyCode::F12 => Key::F12,
        KeyCode::Escape => Key::Escape,
        KeyCode::Enter => Key::Enter,
        KeyCode::Tab => Key::Tab,
        KeyCode::Backspace => Key::Backspace,
        KeyCode::Space => Key::Space,
        KeyCode::Delete => Key::Delete,
        KeyCode::Insert => Key::Insert,
        KeyCode::Home => Key::Home,
        KeyCode::End => Key::End,
        KeyCode::PageUp => Key::PageUp,
        KeyCode::PageDown => Key::PageDown,
        KeyCode::ArrowLeft => Key::Left,
        KeyCode::ArrowRight => Key::Right,
        KeyCode::ArrowUp => Key::Up,
        KeyCode::ArrowDown => Key::Down,
        KeyCode::ShiftLeft => Key::LShift,
        KeyCode::ShiftRight => Key::RShift,
        KeyCode::ControlLeft => Key::LCtrl,
        KeyCode::ControlRight => Key::RCtrl,
        KeyCode::AltLeft => Key::LAlt,
        KeyCode::AltRight => Key::RAlt,
        KeyCode::SuperLeft => Key::LSuper,
        KeyCode::SuperRight => Key::RSuper,
        KeyCode::Minus => Key::Minus,
        KeyCode::Equal => Key::Equal,
        KeyCode::BracketLeft => Key::BracketLeft,
        KeyCode::BracketRight => Key::BracketRight,
        KeyCode::Backslash => Key::Backslash,
        KeyCode::Semicolon => Key::Semicolon,
        KeyCode::Quote => Key::Quote,
        KeyCode::Comma => Key::Comma,
        KeyCode::Period => Key::Period,
        KeyCode::Slash => Key::Slash,
        KeyCode::Backquote => Key::Grave,
        _ => return None,
    };
    Some(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_and_mouse_mapping_handles_common_inputs() {
        assert_eq!(map_key_code(KeyCode::KeyW), Some(Key::W));
        assert_eq!(map_key_code(KeyCode::Escape), Some(Key::Escape));
        assert_eq!(map_key_code(KeyCode::SuperLeft), Some(Key::LSuper));
        assert_eq!(
            map_mouse_button(winit::event::MouseButton::Left),
            Some(MouseButton::Left)
        );
        assert_eq!(map_mouse_button(winit::event::MouseButton::Other(9)), None);

        let mods = map_modifiers(ModifiersState::SHIFT | ModifiersState::CONTROL);
        assert!(mods.shift && mods.ctrl && !mods.alt && !mods.super_key);
    }
}
