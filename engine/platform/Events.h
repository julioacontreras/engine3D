#pragma once

#include <cstdint>

#include "platform/InputTypes.h"

// Engine events produced by the platform layer. They are small trivially-copyable
// structs: the platform publishes them through core/EventDispatcher.h and feeds
// them to platform/Input.h. Sizes are in window coordinates (logical points) unless
// the field says pixels; on a Retina display pixels = points * display scale.
namespace engine {

// The OS asked the application to quit (Cmd+Q, last window closed, SIGTERM).
struct QuitRequestedEvent {};

// The user clicked the window's close button.
struct WindowCloseRequestedEvent {};

// The window changed size. Renderers resize the swapchain from pixel_width/height.
struct WindowResizedEvent {
    std::int32_t width = 0;
    std::int32_t height = 0;
    std::int32_t pixel_width = 0;
    std::int32_t pixel_height = 0;
};

// The window moved to a display with a different scale (or the scale changed).
struct WindowDisplayScaleChangedEvent {
    float scale = 1.0f;
};

struct WindowFocusChangedEvent {
    bool focused = false;
};

// Minimized windows should skip rendering; the loop keeps pumping events.
struct WindowMinimizedChangedEvent {
    bool minimized = false;
};

struct KeyEvent {
    Key key = Key::Unknown;
    KeyMod mods = KeyMod::None;
    bool down = false;
    bool repeat = false;  // OS auto-repeat; Input ignores repeats for edge detection
};

struct MouseButtonEvent {
    MouseButton button = MouseButton::Left;
    bool down = false;
    float x = 0.0f;
    float y = 0.0f;
    std::uint8_t clicks = 1;  // 2 for double click
};

// Position is absolute in window points; dx/dy is the relative motion, which keeps
// reporting while relative mouse mode is on (camera look).
struct MouseMoveEvent {
    float x = 0.0f;
    float y = 0.0f;
    float dx = 0.0f;
    float dy = 0.0f;
};

// Scroll amount in wheel notches (fractional on trackpads). Values are as the OS
// reports them, so they follow the user's "natural scrolling" preference: positive y
// means the content should move up/away, positive x to the right.
struct MouseWheelEvent {
    float dx = 0.0f;
    float dy = 0.0f;
};

// Typed text (UTF-8), delivered only while Window::set_text_input(true) is on (the editor's
// chat). One event carries a few characters (an IME commit can carry a whole word).
struct TextInputEvent {
    char text[32] = {};  // NUL-terminated, truncated at a character boundary
};

struct GamepadConnectedEvent {
    std::uint32_t slot = 0;
};

struct GamepadDisconnectedEvent {
    std::uint32_t slot = 0;
};

struct GamepadButtonEvent {
    std::uint32_t slot = 0;
    GamepadButton button = GamepadButton::South;
    bool down = false;
};

struct GamepadAxisEvent {
    std::uint32_t slot = 0;
    GamepadAxis axis = GamepadAxis::LeftX;
    float value = 0.0f;  // normalized, see GamepadAxis
};

}  // namespace engine
