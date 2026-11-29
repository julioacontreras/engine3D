#pragma once

#include <array>
#include <cstdint>
#include <string_view>

#include "platform/InputTypes.h"

namespace engine {

class EventDispatcher;
class Input;
class Window;

// Owns the OS/SDL session: subsystem init and shutdown, the event pump and the
// gamepad connections. One instance per process, created before any Window and
// shut down after the last one is destroyed.
class Platform {
public:
    Platform() = default;
    ~Platform();
    Platform(const Platform&) = delete;
    Platform& operator=(const Platform&) = delete;

    // Starts video and gamepad support. Returns false (and logs why) on failure.
    bool init();
    void shutdown();
    bool is_initialized() const { return initialized_; }

    // Drains the OS event queue. Each event is translated to an engine event
    // (platform/Events.h), handed to `input` first and then published on `events`,
    // so listeners already see the updated input state. Window events for other
    // windows are ignored. Several resize notifications in one pump are coalesced
    // into a single WindowResizedEvent, published after the queue is drained.
    // Does not allocate, except when a gamepad connects or disconnects.
    void pump_events(const Window& window, Input& input, EventDispatcher& events);

    // True once the OS has reported the window on screen (SDL "exposed" event), until it
    // is hidden again. After showing the window, Application waits for it before the first
    // timed frame.
    bool window_exposed() const { return window_exposed_; }

    // Name of the controller in `slot`, or empty. Valid until it disconnects.
    std::string_view gamepad_name(std::uint32_t slot) const;

    // Sleeps for `ns` nanoseconds with sub-millisecond accuracy (spins for the last
    // part). Used by the frame limiter until a presenting renderer paces frames.
    static void sleep_precise(std::int64_t ns);

private:
    struct GamepadSlot {
        void* handle = nullptr;        // SDL_Gamepad*
        std::uint32_t instance_id = 0; // SDL_JoystickID, 0 = free slot
    };

    std::uint32_t slot_for_instance(std::uint32_t instance_id) const;  // kMaxGamepads if none
    std::uint32_t open_gamepad(std::uint32_t instance_id);             // kMaxGamepads if full
    std::uint32_t close_gamepad(std::uint32_t instance_id);

    std::array<GamepadSlot, kMaxGamepads> gamepads_{};
    bool initialized_ = false;
    bool minimized_ = false;
    bool window_exposed_ = false;
    bool relative_motion_seen_ = false;  // a relative-mode motion arrived since it turned on
};

}  // namespace engine
