// Input state for this frame (engine Input; physical US-layout key positions).
//   input.key_down(name)      held          input.key_pressed(name)   went down this frame
//   input.key_released(name)  went up this frame
//   input.mouse_down(button), input.mouse_pressed(button), input.mouse_released(button)
//       buttons: "left", "middle", "right", "x1", "x2"
//   input.mouse_position() -> x, y (window points)   input.mouse_delta() -> dx, dy
//   input.mouse_wheel() -> x, y (this frame)
//   input.set_mouse_captured(on) -> bool   hide the cursor and keep it in the window, with
//       relative motion in mouse_delta() (mouse look); input.mouse_captured() -> bool
//   input.gamepad_connected([slot])
//   input.gamepad_down(button, [slot]), input.gamepad_pressed(...), input.gamepad_released(...)
//       buttons: "south" (A / Cross), "east", "west", "north", "back", "guide", "start",
//       "left_stick", "right_stick", "left_shoulder", "right_shoulder", "dpad_up", ...
//   input.gamepad_axis(axis, [slot]) -> [-1, 1] sticks, [0, 1] triggers
//       axes: "left_x", "left_y", "right_x", "right_y", "left_trigger", "right_trigger"
// Names are case-insensitive and ignore '_' and spaces ("LeftShift" = "left_shift").
// Key names: "a".."z", "0".."9", "f1".."f12", "space", "enter", "escape", "tab",
// "backspace", "left", "right", "up", "down", "left_shift", "left_ctrl", "left_alt", ...
// (the names of platform/InputTypes.cpp). An unknown name is a Lua error.

#include <array>
#include <format>
#include <string>
#include <unordered_map>

#include "platform/Input.h"
#include "ui/UiContext.h"
#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

std::string normalize(std::string_view name) {
    std::string out;
    out.reserve(name.size());
    for (char c : name) {
        if (c == '_' || c == ' ' || c == '-') continue;
        out += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    }
    return out;
}

template <typename Enum, std::size_t Count>
std::unordered_map<std::string, Enum> make_names(std::size_t first = 0) {
    std::unordered_map<std::string, Enum> names;
    for (std::size_t i = first; i < Count; ++i) names.emplace(normalize(to_string(static_cast<Enum>(i))), static_cast<Enum>(i));
    return names;
}

struct Names {
    std::unordered_map<std::string, Key> keys = make_names<Key, kKeyCount>(1);  // skip Unknown
    std::unordered_map<std::string, MouseButton> mouse = make_names<MouseButton, kMouseButtonCount>();
    std::unordered_map<std::string, GamepadButton> buttons = make_names<GamepadButton, kGamepadButtonCount>();
    std::unordered_map<std::string, GamepadAxis> axes = make_names<GamepadAxis, kGamepadAxisCount>();
};

const Names& names() {
    static const Names n = [] {
        Names m;
        // Friendlier aliases.
        m.keys.emplace("return", Key::Enter);
        m.keys.emplace("esc", Key::Escape);
        m.keys.emplace("shift", Key::LeftShift);
        m.keys.emplace("ctrl", Key::LeftCtrl);
        m.keys.emplace("alt", Key::LeftAlt);
        m.buttons.emplace("a", GamepadButton::South);
        m.buttons.emplace("b", GamepadButton::East);
        m.buttons.emplace("x", GamepadButton::West);
        m.buttons.emplace("y", GamepadButton::North);
        return m;
    }();
    return n;
}

template <typename Map>
auto lookup(const Map& map, std::string_view name, const char* kind) {
    // The common case (an exact lower-case name) does not allocate.
    if (const auto it = map.find(std::string(name)); it != map.end()) return it->second;
    if (const auto it = map.find(normalize(name)); it != map.end()) return it->second;
    throw sol::error(std::format("unknown {} name \"{}\" (see engine/scripting/README.md for the names)", kind, name));
}

std::uint32_t slot_of(sol::optional<int> slot) {
    const int s = slot.value_or(0);
    if (s < 0 || s >= static_cast<int>(kMaxGamepads)) {
        throw sol::error(std::format("gamepad slot {} is out of range [0, {}]", s, kMaxGamepads - 1));
    }
    return static_cast<std::uint32_t>(s);
}

}  // namespace

void bind_input(ScriptHost::Impl& host) {
    sol::table input = host.lua.create_named_table("input");
    const Input* in = host.context.input;
    const Names& n = names();

    input["key_down"] = [in, &n](std::string_view k) { return in && in->key_down(lookup(n.keys, k, "key")); };
    input["key_pressed"] = [in, &n](std::string_view k) { return in && in->key_pressed(lookup(n.keys, k, "key")); };
    input["key_released"] = [in, &n](std::string_view k) { return in && in->key_released(lookup(n.keys, k, "key")); };

    input["mouse_down"] = [in, &n](std::string_view b) {
        return in && in->mouse_down(lookup(n.mouse, b, "mouse button"));
    };
    input["mouse_pressed"] = [in, &n](std::string_view b) {
        return in && in->mouse_pressed(lookup(n.mouse, b, "mouse button"));
    };
    input["mouse_released"] = [in, &n](std::string_view b) {
        return in && in->mouse_released(lookup(n.mouse, b, "mouse button"));
    };
    input["mouse_position"] = [in] {
        const Vec2f p = in ? in->mouse_position() : Vec2f{};
        return std::make_tuple(p.x, p.y);
    };
    // The game view's size in the same points as mouse_position (the window, or the editor's
    // game view), so a script can turn the cursor into a camera ray at any window size.
    input["view_size"] = [&host] {
        const ui::UiContext* ctx = host.context.ui;
        if (ctx == nullptr) return std::make_tuple(static_cast<double>(ui::kReferenceWidth), static_cast<double>(ui::kReferenceHeight));
        return std::make_tuple(static_cast<double>(ctx->width_units() * ctx->scale()),
                               static_cast<double>(ctx->height_units() * ctx->scale()));
    };
    input["mouse_delta"] = [in] {
        const Vec2f p = in ? in->mouse_delta() : Vec2f{};
        return std::make_tuple(p.x, p.y);
    };
    input["mouse_wheel"] = [in] {
        const Vec2f p = in ? in->mouse_wheel() : Vec2f{};
        return std::make_tuple(p.x, p.y);
    };

    input["set_mouse_captured"] = [&host](bool on) {
        if (!host.context.set_mouse_captured) return false;
        const bool ok = host.context.set_mouse_captured(on);
        if (ok) host.mouse_captured = on;
        return ok;
    };
    input["mouse_captured"] = [&host] { return host.mouse_captured; };

    input["gamepad_connected"] = [in](sol::optional<int> slot) { return in && in->gamepad_connected(slot_of(slot)); };
    input["gamepad_down"] = [in, &n](std::string_view b, sol::optional<int> slot) {
        return in && in->gamepad_down(slot_of(slot), lookup(n.buttons, b, "gamepad button"));
    };
    input["gamepad_pressed"] = [in, &n](std::string_view b, sol::optional<int> slot) {
        return in && in->gamepad_pressed(slot_of(slot), lookup(n.buttons, b, "gamepad button"));
    };
    input["gamepad_released"] = [in, &n](std::string_view b, sol::optional<int> slot) {
        return in && in->gamepad_released(slot_of(slot), lookup(n.buttons, b, "gamepad button"));
    };
    input["gamepad_axis"] = [in, &n](std::string_view a, sol::optional<int> slot) {
        return in ? in->gamepad_axis(slot_of(slot), lookup(n.axes, a, "gamepad axis")) : 0.0f;
    };
}

}  // namespace engine::bindings
