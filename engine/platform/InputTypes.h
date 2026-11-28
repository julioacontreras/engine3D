#pragma once

#include <cstdint>
#include <string_view>

// Engine-level input identifiers. These are what gameplay code, scripts and the
// editor see; the SDL translation lives in platform/Platform.cpp only.
namespace engine {

// A physical key position, named after the US layout (so Key::W is the key that
// sits where W is on a US keyboard, whatever the active layout prints on it).
// Physical positions are what movement bindings (WASD) need. Text input, which
// depends on the layout, is a separate concern and is not part of Phase 1.
enum class Key : std::uint16_t {
    Unknown = 0,
    A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
    Num0, Num1, Num2, Num3, Num4, Num5, Num6, Num7, Num8, Num9,
    F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12,
    Escape, Enter, Tab, Backspace, Space,
    Minus, Equals, LeftBracket, RightBracket, Backslash, Semicolon, Apostrophe, Grave,
    Comma, Period, Slash, CapsLock,
    PrintScreen, ScrollLock, Pause, Insert, Home, PageUp, Delete, End, PageDown,
    Right, Left, Down, Up,
    NumLock, KeypadDivide, KeypadMultiply, KeypadMinus, KeypadPlus, KeypadEnter, KeypadPeriod,
    Keypad0, Keypad1, Keypad2, Keypad3, Keypad4, Keypad5, Keypad6, Keypad7, Keypad8, Keypad9,
    LeftCtrl, LeftShift, LeftAlt, LeftSuper, RightCtrl, RightShift, RightAlt, RightSuper,
    Count
};

inline constexpr std::size_t kKeyCount = static_cast<std::size_t>(Key::Count);

// Modifier state attached to key events. Bit flags; combine with |.
enum class KeyMod : std::uint8_t {
    None = 0,
    Shift = 1 << 0,
    Ctrl = 1 << 1,
    Alt = 1 << 2,
    Super = 1 << 3,  // Command on macOS, Windows key elsewhere
};

constexpr KeyMod operator|(KeyMod a, KeyMod b) {
    return static_cast<KeyMod>(static_cast<std::uint8_t>(a) | static_cast<std::uint8_t>(b));
}
constexpr KeyMod operator&(KeyMod a, KeyMod b) {
    return static_cast<KeyMod>(static_cast<std::uint8_t>(a) & static_cast<std::uint8_t>(b));
}
constexpr bool has_mod(KeyMod set, KeyMod flag) { return (set & flag) != KeyMod::None; }

enum class MouseButton : std::uint8_t { Left, Middle, Right, X1, X2, Count };
inline constexpr std::size_t kMouseButtonCount = static_cast<std::size_t>(MouseButton::Count);

// Positional gamepad buttons (South is A on Xbox, Cross on PlayStation).
enum class GamepadButton : std::uint8_t {
    South, East, West, North,
    Back, Guide, Start,
    LeftStick, RightStick, LeftShoulder, RightShoulder,
    DpadUp, DpadDown, DpadLeft, DpadRight,
    Misc1, Touchpad,
    Count
};
inline constexpr std::size_t kGamepadButtonCount = static_cast<std::size_t>(GamepadButton::Count);

// Sticks are normalized to [-1, 1] (+Y is down, as reported by SDL), triggers to [0, 1].
// No dead zone is applied; that is a gameplay decision.
enum class GamepadAxis : std::uint8_t { LeftX, LeftY, RightX, RightY, LeftTrigger, RightTrigger, Count };
inline constexpr std::size_t kGamepadAxisCount = static_cast<std::size_t>(GamepadAxis::Count);

// Gamepads are addressed by a stable slot in [0, kMaxGamepads). A slot is assigned
// when a controller connects and freed when it disconnects.
inline constexpr std::uint32_t kMaxGamepads = 4;

// Human-readable names, for logs and (later) binding files. Never allocate.
std::string_view to_string(Key key);
std::string_view to_string(MouseButton button);
std::string_view to_string(GamepadButton button);
std::string_view to_string(GamepadAxis axis);

}  // namespace engine
