#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "platform/InputTypes.h"

namespace engine {

class EventDispatcher;
class Input;
class Window;

// How the process presents itself to the user (see Application.h, "Run modes").
enum class RunMode : std::uint8_t {
    Interactive,  // a normal window: activates the app, takes focus, delivers input
    Background,   // quiet window for automated runs: the app does not activate (macOS:
                  // accessory activation policy, no Dock icon), the window never takes
                  // focus, no keyboard, mouse or gamepad input is delivered
    Headless,     // no window and no video subsystem; only OS events (quit) are pumped
};

// Owns the OS/SDL session: subsystem init and shutdown, the event pump and the
// gamepad connections. One instance per process, created before any Window and
// shut down after the last one is destroyed.
class Platform {
public:
    Platform() = default;
    ~Platform();
    Platform(const Platform&) = delete;
    Platform& operator=(const Platform&) = delete;

    // Starts video and gamepad support (Interactive), video only (Background) or only the
    // event subsystem (Headless). Returns false (and logs why) on failure.
    bool init(RunMode mode = RunMode::Interactive);
    RunMode mode() const { return mode_; }
    void shutdown();
    bool is_initialized() const { return initialized_; }

    // Drains the OS event queue. Each event is translated to an engine event
    // (platform/Events.h), handed to `input` first and then published on `events`,
    // so listeners already see the updated input state. Background and Headless modes
    // deliver no keyboard, mouse or gamepad events. Window events for other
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

    // System clipboard text (UTF-8); needs the video subsystem (Interactive or Background).
    static std::string clipboard_text();
    static void set_clipboard_text(const std::string& text);

    // What a paste would attach instead of text (the editor's chat): files copied in the file
    // manager (their paths), or else an image (a screenshot, "Copy image" in a browser) as
    // encoded bytes, PNG on macOS. Both empty when the clipboard holds text to paste as text
    // (text that comes with a picture of itself, as from a word processor, stays text).
    struct ClipboardAttachment {
        std::vector<std::string> files;
        std::vector<std::uint8_t> image;  // PNG, JPEG, GIF or BMP bytes
        bool empty() const { return files.empty() && image.empty(); }
    };
    static ClipboardAttachment clipboard_attachment();

    // Opens the system's "open file" dialog for images (png, jpg, webp, gif, bmp, tga) and returns
    // at once. `done` gets the chosen paths (empty when cancelled or on error); it may be called on
    // another thread, during a later pump_events. Needs the video subsystem.
    static void show_open_image_dialog(std::function<void(std::vector<std::string>)> done, bool allow_many = true);
    // The system's "save file" dialog for an image (PNG or JPEG), starting at `default_path`
    // (a folder or a suggested file; may be empty). `done` gets the chosen path (empty when
    // cancelled), maybe on another thread, during a later pump_events.
    static void show_save_image_dialog(std::function<void(std::string)> done, const std::string& default_path = {});

    // macOS: adds an item at the top of the application menu (the one named after the app, next
    // to the Apple menu). Choosing it calls `on_choose` on the main thread, during pump_events.
    // Adding a title that is already there replaces its action. Elsewhere, and without a menu
    // bar (Background, Headless), it does nothing.
    // Opens a file in the program the system uses for it (an image in Preview on macOS).
    static void open_file(const std::string& path);
    static void add_app_menu_item(const std::string& title, std::function<void()> on_choose);
    static void remove_app_menu_item(const std::string& title);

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
    RunMode mode_ = RunMode::Interactive;
    bool minimized_ = false;
    bool window_exposed_ = false;
    bool relative_motion_seen_ = false;  // a relative-mode motion arrived since it turned on
};

}  // namespace engine
