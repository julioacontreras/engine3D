#include "platform/InputTypes.h"

#include <array>

namespace engine {
namespace {

// Order must match the enums in InputTypes.h; the static_asserts catch size drift.
constexpr std::array<std::string_view, kKeyCount> kKeyNames = {
    "Unknown",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R",
    "S", "T", "U", "V", "W", "X", "Y", "Z",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12",
    "Escape", "Enter", "Tab", "Backspace", "Space",
    "Minus", "Equals", "LeftBracket", "RightBracket", "Backslash", "Semicolon", "Apostrophe", "Grave",
    "Comma", "Period", "Slash", "CapsLock",
    "PrintScreen", "ScrollLock", "Pause", "Insert", "Home", "PageUp", "Delete", "End", "PageDown",
    "Right", "Left", "Down", "Up",
    "NumLock", "KeypadDivide", "KeypadMultiply", "KeypadMinus", "KeypadPlus", "KeypadEnter", "KeypadPeriod",
    "Keypad0", "Keypad1", "Keypad2", "Keypad3", "Keypad4", "Keypad5", "Keypad6", "Keypad7", "Keypad8", "Keypad9",
    "LeftCtrl", "LeftShift", "LeftAlt", "LeftSuper", "RightCtrl", "RightShift", "RightAlt", "RightSuper",
};
static_assert(kKeyNames.back() == "RightSuper", "kKeyNames out of sync with Key");

constexpr std::array<std::string_view, kMouseButtonCount> kMouseNames = {"Left", "Middle", "Right", "X1",
                                                                         "X2"};

constexpr std::array<std::string_view, kGamepadButtonCount> kGamepadButtonNames = {
    "South", "East", "West", "North", "Back", "Guide", "Start", "LeftStick", "RightStick",
    "LeftShoulder", "RightShoulder", "DpadUp", "DpadDown", "DpadLeft", "DpadRight", "Misc1", "Touchpad",
};
static_assert(kGamepadButtonNames.back() == "Touchpad", "kGamepadButtonNames out of sync");

constexpr std::array<std::string_view, kGamepadAxisCount> kGamepadAxisNames = {
    "LeftX", "LeftY", "RightX", "RightY", "LeftTrigger", "RightTrigger",
};

template <typename Array, typename Enum>
std::string_view lookup(const Array& names, Enum e) {
    const auto i = static_cast<std::size_t>(e);
    return i < names.size() ? names[i] : std::string_view{"Invalid"};
}

}  // namespace

std::string_view to_string(Key key) { return lookup(kKeyNames, key); }
std::string_view to_string(MouseButton button) { return lookup(kMouseNames, button); }
std::string_view to_string(GamepadButton button) { return lookup(kGamepadButtonNames, button); }
std::string_view to_string(GamepadAxis axis) { return lookup(kGamepadAxisNames, axis); }

}  // namespace engine
