#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "platform/Input.h"

using namespace engine;

namespace {
KeyEvent key(Key k, bool down, bool repeat = false) {
    KeyEvent e;
    e.key = k;
    e.down = down;
    e.repeat = repeat;
    return e;
}
MouseButtonEvent mouse(MouseButton b, bool down) {
    MouseButtonEvent e;
    e.button = b;
    e.down = down;
    e.x = 10.0f;
    e.y = 20.0f;
    return e;
}
}  // namespace

TEST_CASE("Key press, hold and release across frames", "[input]") {
    Input input;
    input.begin_frame();
    input.handle(key(Key::W, true));
    REQUIRE(input.key_down(Key::W));
    REQUIRE(input.key_pressed(Key::W));
    REQUIRE_FALSE(input.key_released(Key::W));

    input.begin_frame();  // held
    REQUIRE(input.key_down(Key::W));
    REQUIRE_FALSE(input.key_pressed(Key::W));

    input.begin_frame();
    input.handle(key(Key::W, false));
    REQUIRE_FALSE(input.key_down(Key::W));
    REQUIRE(input.key_released(Key::W));

    input.begin_frame();
    REQUIRE_FALSE(input.key_released(Key::W));
    REQUIRE_FALSE(input.key_down(Key::A));
}

TEST_CASE("A tap within one frame reports both edges", "[input]") {
    Input input;
    input.begin_frame();
    input.handle(key(Key::Space, true));
    input.handle(key(Key::Space, false));
    REQUIRE(input.key_pressed(Key::Space));
    REQUIRE(input.key_released(Key::Space));
    REQUIRE_FALSE(input.key_down(Key::Space));
}

TEST_CASE("Repeats and duplicate downs do not create new presses", "[input]") {
    Input input;
    input.begin_frame();
    input.handle(key(Key::A, true));
    input.begin_frame();
    input.handle(key(Key::A, true, true));  // OS repeat
    input.handle(key(Key::A, true));        // duplicate
    REQUIRE(input.key_down(Key::A));
    REQUIRE_FALSE(input.key_pressed(Key::A));
}

TEST_CASE("Modifiers follow the latest key event", "[input]") {
    Input input;
    KeyEvent e = key(Key::LeftShift, true);
    e.mods = KeyMod::Shift | KeyMod::Ctrl;
    input.handle(e);
    REQUIRE(has_mod(input.mods(), KeyMod::Shift));
    REQUIRE(has_mod(input.mods(), KeyMod::Ctrl));
    REQUIRE_FALSE(has_mod(input.mods(), KeyMod::Alt));
}

TEST_CASE("Unknown and out-of-range keys are ignored", "[input]") {
    Input input;
    input.handle(key(Key::Unknown, true));
    input.handle(key(static_cast<Key>(9999), true));
    REQUIRE_FALSE(input.key_down(Key::Unknown));
    REQUIRE_FALSE(input.key_down(static_cast<Key>(9999)));
}

TEST_CASE("Mouse buttons, position, delta and wheel", "[input]") {
    Input input;
    input.begin_frame();
    input.handle(mouse(MouseButton::Right, true));
    REQUIRE(input.mouse_pressed(MouseButton::Right));
    REQUIRE(input.mouse_down(MouseButton::Right));
    REQUIRE(input.mouse_position().x == 10.0f);

    input.handle(MouseMoveEvent{100.0f, 50.0f, 3.0f, -2.0f});
    input.handle(MouseMoveEvent{104.0f, 49.0f, 4.0f, -1.0f});
    input.handle(MouseWheelEvent{0.0f, 1.0f});
    input.handle(MouseWheelEvent{0.5f, 2.0f});
    REQUIRE(input.mouse_position().x == 104.0f);
    REQUIRE(input.mouse_position().y == 49.0f);
    REQUIRE(input.mouse_delta().x == 7.0f);
    REQUIRE(input.mouse_delta().y == -3.0f);
    REQUIRE(input.mouse_wheel().y == 3.0f);
    REQUIRE(input.mouse_wheel().x == 0.5f);

    input.begin_frame();  // per-frame accumulators reset, position persists
    REQUIRE(input.mouse_delta().x == 0.0f);
    REQUIRE(input.mouse_wheel().y == 0.0f);
    REQUIRE(input.mouse_position().x == 104.0f);
    REQUIRE(input.mouse_down(MouseButton::Right));
    REQUIRE_FALSE(input.mouse_pressed(MouseButton::Right));

    input.handle(mouse(MouseButton::Right, false));
    REQUIRE(input.mouse_released(MouseButton::Right));
}

TEST_CASE("Losing focus releases held keys and buttons", "[input]") {
    Input input;
    input.begin_frame();
    input.handle(key(Key::D, true));
    input.handle(mouse(MouseButton::Left, true));
    input.begin_frame();
    input.handle(WindowFocusChangedEvent{false});
    REQUIRE_FALSE(input.key_down(Key::D));
    REQUIRE(input.key_released(Key::D));
    REQUIRE_FALSE(input.mouse_down(MouseButton::Left));
    REQUIRE(input.mouse_released(MouseButton::Left));

    input.handle(WindowFocusChangedEvent{true});  // gaining focus changes nothing
    REQUIRE_FALSE(input.key_down(Key::D));
}

TEST_CASE("Gamepad connection, buttons and axes", "[input]") {
    Input input;
    input.begin_frame();
    REQUIRE_FALSE(input.gamepad_connected(1));
    input.handle(GamepadButtonEvent{1, GamepadButton::South, true});  // before connect: ignored
    REQUIRE_FALSE(input.gamepad_down(1, GamepadButton::South));

    input.handle(GamepadConnectedEvent{1});
    REQUIRE(input.gamepad_connected(1));
    REQUIRE_FALSE(input.gamepad_connected(0));

    input.handle(GamepadButtonEvent{1, GamepadButton::South, true});
    input.handle(GamepadAxisEvent{1, GamepadAxis::LeftX, -0.75f});
    input.handle(GamepadAxisEvent{1, GamepadAxis::RightTrigger, 0.5f});
    REQUIRE(input.gamepad_pressed(1, GamepadButton::South));
    REQUIRE(input.gamepad_down(1, GamepadButton::South));
    REQUIRE(input.gamepad_axis(1, GamepadAxis::LeftX) == Catch::Approx(-0.75f));
    REQUIRE(input.gamepad_axis(1, GamepadAxis::RightTrigger) == Catch::Approx(0.5f));

    input.begin_frame();
    REQUIRE_FALSE(input.gamepad_pressed(1, GamepadButton::South));
    REQUIRE(input.gamepad_down(1, GamepadButton::South));
    REQUIRE(input.gamepad_axis(1, GamepadAxis::LeftX) == Catch::Approx(-0.75f));  // axes persist

    input.handle(GamepadDisconnectedEvent{1});
    REQUIRE_FALSE(input.gamepad_connected(1));
    REQUIRE(input.gamepad_released(1, GamepadButton::South));  // edge seen on disconnect
    REQUIRE(input.gamepad_axis(1, GamepadAxis::LeftX) == 0.0f);

    // Out-of-range slots are safe.
    input.handle(GamepadConnectedEvent{kMaxGamepads});
    REQUIRE_FALSE(input.gamepad_connected(kMaxGamepads));
    REQUIRE(input.gamepad_axis(kMaxGamepads, GamepadAxis::LeftX) == 0.0f);
}

TEST_CASE("Input names are available for logs", "[input]") {
    REQUIRE(to_string(Key::A) == "A");
    REQUIRE(to_string(Key::Escape) == "Escape");
    REQUIRE(to_string(Key::RightSuper) == "RightSuper");
    REQUIRE(to_string(MouseButton::X2) == "X2");
    REQUIRE(to_string(GamepadButton::Touchpad) == "Touchpad");
    REQUIRE(to_string(GamepadAxis::RightTrigger) == "RightTrigger");
    REQUIRE(to_string(static_cast<Key>(9999)) == "Invalid");
}
