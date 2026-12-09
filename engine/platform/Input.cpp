#include "platform/Input.h"

namespace engine {
namespace {

template <typename Enum>
constexpr std::size_t index(Enum e) {
    return static_cast<std::size_t>(e);
}

}  // namespace

void Input::apply(std::uint8_t& state, bool down) {
    const bool was_down = (state & kDown) != 0;
    if (down && !was_down) {
        state = static_cast<std::uint8_t>(state | kDown | kPressed);
    } else if (!down && was_down) {
        state = static_cast<std::uint8_t>((state & ~kDown) | kReleased);
    }
}

void Input::begin_frame() {
    for (auto& k : keys_) clear_edges(k);
    for (auto& b : mouse_buttons_) clear_edges(b);
    for (auto& pad : gamepads_) {
        for (auto& b : pad.buttons) clear_edges(b);
    }
    mouse_delta_ = {};
    mouse_wheel_ = {};
    text_size_ = 0;
}

void Input::handle(const TextInputEvent& e) {
    std::size_t n = 0;
    while (n < sizeof(e.text) && e.text[n] != '\0') ++n;
    if (text_size_ + n > text_.size()) return;  // a burst beyond a frame's worth: dropped
    for (std::size_t i = 0; i < n; ++i) text_[text_size_ + i] = e.text[i];
    text_size_ += n;
}

void Input::suppress() {
    keys_.fill(0);
    mouse_buttons_.fill(0);
    for (auto& pad : gamepads_) pad = Gamepad{};
    mouse_delta_ = {};
    mouse_wheel_ = {};
    text_size_ = 0;
    mods_ = KeyMod::None;
}

void Input::handle(const KeyEvent& e) {
    mods_ = e.mods;
    if (e.repeat || e.key == Key::Unknown || index(e.key) >= kKeyCount) return;
    apply(keys_[index(e.key)], e.down);
}

void Input::handle(const MouseButtonEvent& e) {
    mouse_position_ = {e.x, e.y};
    if (index(e.button) >= kMouseButtonCount) return;
    apply(mouse_buttons_[index(e.button)], e.down);
}

void Input::handle(const MouseMoveEvent& e) {
    mouse_position_ = {e.x, e.y};
    mouse_delta_.x += e.dx;
    mouse_delta_.y += e.dy;
}

void Input::handle(const MouseWheelEvent& e) {
    mouse_wheel_.x += e.dx;
    mouse_wheel_.y += e.dy;
}

void Input::handle(const GamepadConnectedEvent& e) {
    if (e.slot >= kMaxGamepads) return;
    gamepads_[e.slot] = Gamepad{};
    gamepads_[e.slot].connected = true;
}

void Input::handle(const GamepadDisconnectedEvent& e) {
    if (e.slot >= kMaxGamepads) return;
    Gamepad& pad = gamepads_[e.slot];
    // Report held buttons as released this frame so gameplay sees the edge.
    for (auto& b : pad.buttons) apply(b, false);
    pad.axes = {};
    pad.connected = false;
}

void Input::handle(const GamepadButtonEvent& e) {
    if (e.slot >= kMaxGamepads || index(e.button) >= kGamepadButtonCount) return;
    Gamepad& pad = gamepads_[e.slot];
    if (!pad.connected) return;
    apply(pad.buttons[index(e.button)], e.down);
}

void Input::handle(const GamepadAxisEvent& e) {
    if (e.slot >= kMaxGamepads || index(e.axis) >= kGamepadAxisCount) return;
    Gamepad& pad = gamepads_[e.slot];
    if (!pad.connected) return;
    pad.axes[index(e.axis)] = e.value;
}

void Input::handle(const WindowFocusChangedEvent& e) {
    if (!e.focused) release_all();
}

void Input::release_all() {
    for (auto& k : keys_) apply(k, false);
    for (auto& b : mouse_buttons_) apply(b, false);
    mods_ = KeyMod::None;
    // Gamepads keep working without focus on most platforms; leave them alone.
}

bool Input::key_down(Key key) const {
    return index(key) < kKeyCount && (keys_[index(key)] & kDown) != 0;
}
bool Input::key_pressed(Key key) const {
    return index(key) < kKeyCount && (keys_[index(key)] & kPressed) != 0;
}
bool Input::key_released(Key key) const {
    return index(key) < kKeyCount && (keys_[index(key)] & kReleased) != 0;
}

bool Input::mouse_down(MouseButton b) const {
    return index(b) < kMouseButtonCount && (mouse_buttons_[index(b)] & kDown) != 0;
}
bool Input::mouse_pressed(MouseButton b) const {
    return index(b) < kMouseButtonCount && (mouse_buttons_[index(b)] & kPressed) != 0;
}
bool Input::mouse_released(MouseButton b) const {
    return index(b) < kMouseButtonCount && (mouse_buttons_[index(b)] & kReleased) != 0;
}

bool Input::gamepad_connected(std::uint32_t slot) const {
    return slot < kMaxGamepads && gamepads_[slot].connected;
}
bool Input::gamepad_down(std::uint32_t slot, GamepadButton b) const {
    return slot < kMaxGamepads && index(b) < kGamepadButtonCount &&
           (gamepads_[slot].buttons[index(b)] & kDown) != 0;
}
bool Input::gamepad_pressed(std::uint32_t slot, GamepadButton b) const {
    return slot < kMaxGamepads && index(b) < kGamepadButtonCount &&
           (gamepads_[slot].buttons[index(b)] & kPressed) != 0;
}
bool Input::gamepad_released(std::uint32_t slot, GamepadButton b) const {
    return slot < kMaxGamepads && index(b) < kGamepadButtonCount &&
           (gamepads_[slot].buttons[index(b)] & kReleased) != 0;
}
float Input::gamepad_axis(std::uint32_t slot, GamepadAxis axis) const {
    if (slot >= kMaxGamepads || index(axis) >= kGamepadAxisCount) return 0.0f;
    return gamepads_[slot].axes[index(axis)];
}

}  // namespace engine
