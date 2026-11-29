#include "platform/Platform.h"

#include <SDL3/SDL.h>

#include <algorithm>

#include "core/EventDispatcher.h"
#include "core/Log.h"
#include "platform/Events.h"
#include "platform/Input.h"
#include "platform/Window.h"

namespace engine {
namespace {

// SDL scancodes follow the USB HID usage table, so the letter, digit, F-key and
// keypad ranges are contiguous there and in Key.
Key translate_scancode(SDL_Scancode sc) {
    if (sc >= SDL_SCANCODE_A && sc <= SDL_SCANCODE_Z) {
        return static_cast<Key>(static_cast<int>(Key::A) + (sc - SDL_SCANCODE_A));
    }
    if (sc >= SDL_SCANCODE_1 && sc <= SDL_SCANCODE_9) {
        return static_cast<Key>(static_cast<int>(Key::Num1) + (sc - SDL_SCANCODE_1));
    }
    if (sc >= SDL_SCANCODE_F1 && sc <= SDL_SCANCODE_F12) {
        return static_cast<Key>(static_cast<int>(Key::F1) + (sc - SDL_SCANCODE_F1));
    }
    if (sc >= SDL_SCANCODE_KP_1 && sc <= SDL_SCANCODE_KP_9) {
        return static_cast<Key>(static_cast<int>(Key::Keypad1) + (sc - SDL_SCANCODE_KP_1));
    }
    switch (sc) {
        case SDL_SCANCODE_0: return Key::Num0;
        case SDL_SCANCODE_RETURN: return Key::Enter;
        case SDL_SCANCODE_ESCAPE: return Key::Escape;
        case SDL_SCANCODE_BACKSPACE: return Key::Backspace;
        case SDL_SCANCODE_TAB: return Key::Tab;
        case SDL_SCANCODE_SPACE: return Key::Space;
        case SDL_SCANCODE_MINUS: return Key::Minus;
        case SDL_SCANCODE_EQUALS: return Key::Equals;
        case SDL_SCANCODE_LEFTBRACKET: return Key::LeftBracket;
        case SDL_SCANCODE_RIGHTBRACKET: return Key::RightBracket;
        case SDL_SCANCODE_BACKSLASH: return Key::Backslash;
        case SDL_SCANCODE_NONUSHASH: return Key::Backslash;
        case SDL_SCANCODE_SEMICOLON: return Key::Semicolon;
        case SDL_SCANCODE_APOSTROPHE: return Key::Apostrophe;
        case SDL_SCANCODE_GRAVE: return Key::Grave;
        case SDL_SCANCODE_COMMA: return Key::Comma;
        case SDL_SCANCODE_PERIOD: return Key::Period;
        case SDL_SCANCODE_SLASH: return Key::Slash;
        case SDL_SCANCODE_CAPSLOCK: return Key::CapsLock;
        case SDL_SCANCODE_PRINTSCREEN: return Key::PrintScreen;
        case SDL_SCANCODE_SCROLLLOCK: return Key::ScrollLock;
        case SDL_SCANCODE_PAUSE: return Key::Pause;
        case SDL_SCANCODE_INSERT: return Key::Insert;
        case SDL_SCANCODE_HOME: return Key::Home;
        case SDL_SCANCODE_PAGEUP: return Key::PageUp;
        case SDL_SCANCODE_DELETE: return Key::Delete;
        case SDL_SCANCODE_END: return Key::End;
        case SDL_SCANCODE_PAGEDOWN: return Key::PageDown;
        case SDL_SCANCODE_RIGHT: return Key::Right;
        case SDL_SCANCODE_LEFT: return Key::Left;
        case SDL_SCANCODE_DOWN: return Key::Down;
        case SDL_SCANCODE_UP: return Key::Up;
        case SDL_SCANCODE_NUMLOCKCLEAR: return Key::NumLock;
        case SDL_SCANCODE_KP_DIVIDE: return Key::KeypadDivide;
        case SDL_SCANCODE_KP_MULTIPLY: return Key::KeypadMultiply;
        case SDL_SCANCODE_KP_MINUS: return Key::KeypadMinus;
        case SDL_SCANCODE_KP_PLUS: return Key::KeypadPlus;
        case SDL_SCANCODE_KP_ENTER: return Key::KeypadEnter;
        case SDL_SCANCODE_KP_PERIOD: return Key::KeypadPeriod;
        case SDL_SCANCODE_KP_0: return Key::Keypad0;
        case SDL_SCANCODE_LCTRL: return Key::LeftCtrl;
        case SDL_SCANCODE_LSHIFT: return Key::LeftShift;
        case SDL_SCANCODE_LALT: return Key::LeftAlt;
        case SDL_SCANCODE_LGUI: return Key::LeftSuper;
        case SDL_SCANCODE_RCTRL: return Key::RightCtrl;
        case SDL_SCANCODE_RSHIFT: return Key::RightShift;
        case SDL_SCANCODE_RALT: return Key::RightAlt;
        case SDL_SCANCODE_RGUI: return Key::RightSuper;
        default: return Key::Unknown;
    }
}

KeyMod translate_mods(SDL_Keymod m) {
    KeyMod out = KeyMod::None;
    if (m & SDL_KMOD_SHIFT) out = out | KeyMod::Shift;
    if (m & SDL_KMOD_CTRL) out = out | KeyMod::Ctrl;
    if (m & SDL_KMOD_ALT) out = out | KeyMod::Alt;
    if (m & SDL_KMOD_GUI) out = out | KeyMod::Super;
    return out;
}

bool translate_mouse_button(Uint8 b, MouseButton& out) {
    switch (b) {
        case SDL_BUTTON_LEFT: out = MouseButton::Left; return true;
        case SDL_BUTTON_MIDDLE: out = MouseButton::Middle; return true;
        case SDL_BUTTON_RIGHT: out = MouseButton::Right; return true;
        case SDL_BUTTON_X1: out = MouseButton::X1; return true;
        case SDL_BUTTON_X2: out = MouseButton::X2; return true;
        default: return false;
    }
}

bool translate_gamepad_button(Uint8 b, GamepadButton& out) {
    switch (static_cast<SDL_GamepadButton>(b)) {
        case SDL_GAMEPAD_BUTTON_SOUTH: out = GamepadButton::South; return true;
        case SDL_GAMEPAD_BUTTON_EAST: out = GamepadButton::East; return true;
        case SDL_GAMEPAD_BUTTON_WEST: out = GamepadButton::West; return true;
        case SDL_GAMEPAD_BUTTON_NORTH: out = GamepadButton::North; return true;
        case SDL_GAMEPAD_BUTTON_BACK: out = GamepadButton::Back; return true;
        case SDL_GAMEPAD_BUTTON_GUIDE: out = GamepadButton::Guide; return true;
        case SDL_GAMEPAD_BUTTON_START: out = GamepadButton::Start; return true;
        case SDL_GAMEPAD_BUTTON_LEFT_STICK: out = GamepadButton::LeftStick; return true;
        case SDL_GAMEPAD_BUTTON_RIGHT_STICK: out = GamepadButton::RightStick; return true;
        case SDL_GAMEPAD_BUTTON_LEFT_SHOULDER: out = GamepadButton::LeftShoulder; return true;
        case SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER: out = GamepadButton::RightShoulder; return true;
        case SDL_GAMEPAD_BUTTON_DPAD_UP: out = GamepadButton::DpadUp; return true;
        case SDL_GAMEPAD_BUTTON_DPAD_DOWN: out = GamepadButton::DpadDown; return true;
        case SDL_GAMEPAD_BUTTON_DPAD_LEFT: out = GamepadButton::DpadLeft; return true;
        case SDL_GAMEPAD_BUTTON_DPAD_RIGHT: out = GamepadButton::DpadRight; return true;
        case SDL_GAMEPAD_BUTTON_MISC1: out = GamepadButton::Misc1; return true;
        case SDL_GAMEPAD_BUTTON_TOUCHPAD: out = GamepadButton::Touchpad; return true;
        default: return false;  // paddles and extra misc buttons are not mapped yet
    }
}

bool translate_gamepad_axis(Uint8 a, Sint16 raw, GamepadAxis& axis, float& value) {
    // Sticks span [-32768, 32767] and triggers [0, 32767]; both normalize by 32767.
    value = std::clamp(static_cast<float>(raw) / 32767.0f, -1.0f, 1.0f);
    switch (static_cast<SDL_GamepadAxis>(a)) {
        case SDL_GAMEPAD_AXIS_LEFTX: axis = GamepadAxis::LeftX; return true;
        case SDL_GAMEPAD_AXIS_LEFTY: axis = GamepadAxis::LeftY; return true;
        case SDL_GAMEPAD_AXIS_RIGHTX: axis = GamepadAxis::RightX; return true;
        case SDL_GAMEPAD_AXIS_RIGHTY: axis = GamepadAxis::RightY; return true;
        case SDL_GAMEPAD_AXIS_LEFT_TRIGGER: axis = GamepadAxis::LeftTrigger; value = std::max(0.0f, value); return true;
        case SDL_GAMEPAD_AXIS_RIGHT_TRIGGER: axis = GamepadAxis::RightTrigger; value = std::max(0.0f, value); return true;
        default: return false;
    }
}

template <typename E>
void deliver(const E& e, Input& input, EventDispatcher& events) {
    input.handle(e);
    events.publish(e);
}

}  // namespace

Platform::~Platform() { shutdown(); }

bool Platform::init() {
    if (initialized_) return true;
    SDL_SetAppMetadata("Engine", nullptr, nullptr);
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD)) {
        ENGINE_LOG_CRITICAL("SDL initialization failed: {}", SDL_GetError());
        return false;
    }
    initialized_ = true;
    const int v = SDL_GetVersion();
    ENGINE_LOG_INFO("Platform: SDL {}.{}.{}, video driver '{}'", SDL_VERSIONNUM_MAJOR(v), SDL_VERSIONNUM_MINOR(v),
                    SDL_VERSIONNUM_MICRO(v), SDL_GetCurrentVideoDriver() ? SDL_GetCurrentVideoDriver() : "none");
    return true;
}

void Platform::shutdown() {
    if (!initialized_) return;
    for (auto& slot : gamepads_) {
        if (slot.handle != nullptr) SDL_CloseGamepad(static_cast<SDL_Gamepad*>(slot.handle));
        slot = GamepadSlot{};
    }
    SDL_Quit();
    initialized_ = false;
}

std::uint32_t Platform::slot_for_instance(std::uint32_t instance_id) const {
    for (std::uint32_t i = 0; i < kMaxGamepads; ++i) {
        if (gamepads_[i].instance_id == instance_id && instance_id != 0) return i;
    }
    return kMaxGamepads;
}

std::uint32_t Platform::open_gamepad(std::uint32_t instance_id) {
    if (slot_for_instance(instance_id) != kMaxGamepads) return kMaxGamepads;  // already open
    for (std::uint32_t i = 0; i < kMaxGamepads; ++i) {
        if (gamepads_[i].instance_id != 0) continue;
        SDL_Gamepad* pad = SDL_OpenGamepad(instance_id);
        if (pad == nullptr) {
            ENGINE_LOG_WARN("Could not open gamepad {}: {}", instance_id, SDL_GetError());
            return kMaxGamepads;
        }
        gamepads_[i] = GamepadSlot{pad, instance_id};
        ENGINE_LOG_INFO("Gamepad connected in slot {}: {}", i, gamepad_name(i));
        return i;
    }
    ENGINE_LOG_WARN("Gamepad ignored: all {} slots are in use", kMaxGamepads);
    return kMaxGamepads;
}

std::uint32_t Platform::close_gamepad(std::uint32_t instance_id) {
    const std::uint32_t slot = slot_for_instance(instance_id);
    if (slot == kMaxGamepads) return slot;
    ENGINE_LOG_INFO("Gamepad disconnected from slot {}: {}", slot, gamepad_name(slot));
    SDL_CloseGamepad(static_cast<SDL_Gamepad*>(gamepads_[slot].handle));
    gamepads_[slot] = GamepadSlot{};
    return slot;
}

std::string_view Platform::gamepad_name(std::uint32_t slot) const {
    if (slot >= kMaxGamepads || gamepads_[slot].handle == nullptr) return {};
    const char* name = SDL_GetGamepadName(static_cast<SDL_Gamepad*>(gamepads_[slot].handle));
    return name != nullptr ? std::string_view{name} : std::string_view{"unnamed gamepad"};
}

void Platform::sleep_precise(std::int64_t ns) {
    if (ns > 0) SDL_DelayPrecise(static_cast<Uint64>(ns));
}

void Platform::pump_events(const Window& window, Input& input, EventDispatcher& events) {
    const SDL_WindowID window_id = window.id();
    bool resized = false;
    bool scale_changed = false;

    SDL_Event e;
    while (SDL_PollEvent(&e)) {
        // Window events carry a window id; drop those meant for other windows.
        if (e.type >= SDL_EVENT_WINDOW_FIRST && e.type <= SDL_EVENT_WINDOW_LAST && e.window.windowID != window_id) {
            continue;
        }
        switch (e.type) {
            case SDL_EVENT_QUIT: events.publish(QuitRequestedEvent{}); break;
            case SDL_EVENT_WINDOW_CLOSE_REQUESTED: events.publish(WindowCloseRequestedEvent{}); break;
            case SDL_EVENT_WINDOW_RESIZED:
            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED: resized = true; break;
            case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED: scale_changed = true; break;
            case SDL_EVENT_WINDOW_EXPOSED: window_exposed_ = true; break;
            case SDL_EVENT_WINDOW_HIDDEN: window_exposed_ = false; break;
            case SDL_EVENT_WINDOW_FOCUS_GAINED: deliver(WindowFocusChangedEvent{true}, input, events); break;
            case SDL_EVENT_WINDOW_FOCUS_LOST: deliver(WindowFocusChangedEvent{false}, input, events); break;
            case SDL_EVENT_WINDOW_MINIMIZED:
                if (!minimized_) {
                    minimized_ = true;
                    events.publish(WindowMinimizedChangedEvent{true});
                }
                break;
            case SDL_EVENT_WINDOW_RESTORED:
            case SDL_EVENT_WINDOW_MAXIMIZED:
                if (minimized_) {
                    minimized_ = false;
                    events.publish(WindowMinimizedChangedEvent{false});
                }
                break;

            case SDL_EVENT_KEY_DOWN:
            case SDL_EVENT_KEY_UP: {
                KeyEvent k;
                k.key = translate_scancode(e.key.scancode);
                k.mods = translate_mods(e.key.mod);
                k.down = e.key.down;
                k.repeat = e.key.repeat;
                deliver(k, input, events);
                break;
            }

            case SDL_EVENT_MOUSE_MOTION:
                deliver(MouseMoveEvent{e.motion.x, e.motion.y, e.motion.xrel, e.motion.yrel}, input, events);
                break;
            case SDL_EVENT_MOUSE_BUTTON_DOWN:
            case SDL_EVENT_MOUSE_BUTTON_UP: {
                MouseButtonEvent m;
                if (!translate_mouse_button(e.button.button, m.button)) break;
                m.down = e.button.down;
                m.x = e.button.x;
                m.y = e.button.y;
                m.clicks = e.button.clicks;
                deliver(m, input, events);
                break;
            }
            case SDL_EVENT_MOUSE_WHEEL:
                deliver(MouseWheelEvent{e.wheel.x, e.wheel.y}, input, events);
                break;

            case SDL_EVENT_GAMEPAD_ADDED: {
                const std::uint32_t slot = open_gamepad(e.gdevice.which);
                if (slot != kMaxGamepads) deliver(GamepadConnectedEvent{slot}, input, events);
                break;
            }
            case SDL_EVENT_GAMEPAD_REMOVED: {
                const std::uint32_t slot = close_gamepad(e.gdevice.which);
                if (slot != kMaxGamepads) deliver(GamepadDisconnectedEvent{slot}, input, events);
                break;
            }
            case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
            case SDL_EVENT_GAMEPAD_BUTTON_UP: {
                const std::uint32_t slot = slot_for_instance(e.gbutton.which);
                GamepadButton button;
                if (slot == kMaxGamepads || !translate_gamepad_button(e.gbutton.button, button)) break;
                deliver(GamepadButtonEvent{slot, button, e.gbutton.down}, input, events);
                break;
            }
            case SDL_EVENT_GAMEPAD_AXIS_MOTION: {
                const std::uint32_t slot = slot_for_instance(e.gaxis.which);
                GamepadAxis axis;
                float value = 0.0f;
                if (slot == kMaxGamepads || !translate_gamepad_axis(e.gaxis.axis, e.gaxis.value, axis, value)) break;
                deliver(GamepadAxisEvent{slot, axis, value}, input, events);
                break;
            }
            default: break;
        }
    }

    if (resized) {
        const Extent2D s = window.size();
        const Extent2D p = window.pixel_size();
        events.publish(WindowResizedEvent{s.width, s.height, p.width, p.height});
    }
    if (scale_changed) {
        events.publish(WindowDisplayScaleChangedEvent{window.display_scale()});
    }
}

}  // namespace engine
