#pragma once

#include <array>
#include <cstdint>
#include <string_view>

#include "platform/Events.h"
#include "platform/InputTypes.h"

namespace engine {

struct Vec2f {
    float x = 0.0f;
    float y = 0.0f;
};

// Polled input state for keyboard, mouse and gamepads.
//
// Frame protocol (the Application does this):
//   input.begin_frame();          // clears per-frame edges, mouse delta and wheel
//   platform.pump_events(...);    // calls input.handle(event) for every OS event
//   ... gameplay reads input ...
//
// "pressed" / "released" are true during the frame in which the transition was
// seen. A press and release inside one frame reports pressed and released both,
// with down() false, so short taps are never lost. Key repeats do not create new
// presses. Input never allocates and holds no SDL state, so tests can drive it with
// synthetic events.
class Input {
public:
    void begin_frame();

    void handle(const KeyEvent& e);
    void handle(const MouseButtonEvent& e);
    void handle(const MouseMoveEvent& e);
    void handle(const MouseWheelEvent& e);
    void handle(const TextInputEvent& e);
    void handle(const GamepadConnectedEvent& e);
    void handle(const GamepadDisconnectedEvent& e);
    void handle(const GamepadButtonEvent& e);
    void handle(const GamepadAxisEvent& e);
    // Losing focus releases everything that is held: the OS will not send the
    // key-up events for keys released while another window has focus.
    void handle(const WindowFocusChangedEvent& e);

    bool key_down(Key key) const;
    bool key_pressed(Key key) const;
    bool key_released(Key key) const;
    KeyMod mods() const { return mods_; }

    bool mouse_down(MouseButton button) const;
    bool mouse_pressed(MouseButton button) const;
    bool mouse_released(MouseButton button) const;
    Vec2f mouse_position() const { return mouse_position_; }  // window points
    Vec2f mouse_delta() const { return mouse_delta_; }        // accumulated this frame
    Vec2f mouse_wheel() const { return mouse_wheel_; }        // accumulated this frame

    // UTF-8 text typed this frame (empty unless text input is on, see Window::set_text_input).
    std::string_view text_input() const { return {text_.data(), text_size_}; }

    // For routing input to a sub-view (the editor's game panel): drops everything held and
    // every edge of this frame, keeping the mouse position; the keyboard, mouse buttons,
    // wheel, gamepads and text of a view without focus.
    void suppress();
    // Moves the mouse position into a sub-view's coordinates (points).
    void offset_mouse(Vec2f origin) {
        mouse_position_.x -= origin.x;
        mouse_position_.y -= origin.y;
    }

    bool gamepad_connected(std::uint32_t slot) const;
    bool gamepad_down(std::uint32_t slot, GamepadButton button) const;
    bool gamepad_pressed(std::uint32_t slot, GamepadButton button) const;
    bool gamepad_released(std::uint32_t slot, GamepadButton button) const;
    float gamepad_axis(std::uint32_t slot, GamepadAxis axis) const;

    // Releases every held key and button (also used on focus loss).
    void release_all();

private:
    // Per-button state bits.
    static constexpr std::uint8_t kDown = 1 << 0;
    static constexpr std::uint8_t kPressed = 1 << 1;
    static constexpr std::uint8_t kReleased = 1 << 2;

    static void apply(std::uint8_t& state, bool down);
    static void clear_edges(std::uint8_t& state) {
        state = static_cast<std::uint8_t>(state & kDown);
    }

    struct Gamepad {
        bool connected = false;
        std::array<std::uint8_t, kGamepadButtonCount> buttons{};
        std::array<float, kGamepadAxisCount> axes{};
    };

    std::array<std::uint8_t, kKeyCount> keys_{};
    std::array<std::uint8_t, kMouseButtonCount> mouse_buttons_{};
    std::array<Gamepad, kMaxGamepads> gamepads_{};
    KeyMod mods_ = KeyMod::None;
    Vec2f mouse_position_{};
    Vec2f mouse_delta_{};
    Vec2f mouse_wheel_{};
    std::array<char, 256> text_{};
    std::size_t text_size_ = 0;
};

}  // namespace engine
