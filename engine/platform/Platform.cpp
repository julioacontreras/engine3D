#include "platform/Platform.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string_view>

#if defined(__APPLE__)
#include <objc/message.h>
#include <objc/runtime.h>
#endif
#if !defined(NDEBUG) && defined(__APPLE__)
#include <dlfcn.h>
#include <mach/mach.h>
#include <pthread.h>

#include <chrono>
#include <cstring>
#include <thread>
#endif

#include "core/EventDispatcher.h"
#include "core/Log.h"
#include "core/Time.h"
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

// Keyboard, mouse and gamepad events (ignored by automated runs).
bool is_input_event(Uint32 type) {
    switch (type) {
        case SDL_EVENT_KEY_DOWN:
        case SDL_EVENT_KEY_UP:
        case SDL_EVENT_TEXT_EDITING:
        case SDL_EVENT_TEXT_INPUT:
        case SDL_EVENT_MOUSE_MOTION:
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        case SDL_EVENT_MOUSE_BUTTON_UP:
        case SDL_EVENT_MOUSE_WHEEL:
        case SDL_EVENT_GAMEPAD_ADDED:
        case SDL_EVENT_GAMEPAD_REMOVED:
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
        case SDL_EVENT_GAMEPAD_BUTTON_UP:
        case SDL_EVENT_GAMEPAD_AXIS_MOTION: return true;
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

#ifndef NDEBUG
namespace {
// Debug builds: timing of each pump_events call, to find which OS input path stalls. SDL
// turns each OS event into SDL events while it pumps; an event watch timestamps every SDL
// event as it is produced, so a slow pump shows the gap before each event. No allocation.
struct PushRecord {
    std::int64_t ns;
    std::uint32_t type;
};
constexpr int kMaxPushes = 24;
PushRecord g_pushes[kMaxPushes];
std::atomic<int> g_push_count{0};

bool SDLCALL record_push(void*, SDL_Event* e) {
    const int i = g_push_count.fetch_add(1, std::memory_order_relaxed);
    if (i < kMaxPushes) g_pushes[i] = {Clock::now_ns(), e->type};
    return true;
}

#if defined(__APPLE__)
// A watchdog thread samples the main thread's call stack when a pump has been running for
// more than kSampleAfterNs: it suspends the thread, walks its frame pointers (Apple's
// libraries keep them) and resumes it. The stack is symbolized and logged after the pump.
// No allocation and no locks while the main thread is suspended.
constexpr std::int64_t kSampleEveryNs = 25'000'000;  // samples at 25, 50 and 75 ms into a pump
constexpr int kMaxSamples = 3;
constexpr int kMaxFrames = 40;
mach_port_t g_main_thread = MACH_PORT_NULL;
std::uintptr_t g_stack_lo = 0, g_stack_hi = 0;  // the main thread's stack: frame pointers must lie inside
std::atomic<std::int64_t> g_pump_start{0};  // 0: not pumping
struct StackSample {
    std::uintptr_t frames[kMaxFrames];
    int count;
    std::int64_t at_ns;  // into the pump
};
StackSample g_samples[kMaxSamples];
std::atomic<int> g_sample_count{0};  // samples of the current pump (written by the watchdog only)
std::atomic<bool> g_watchdog_stop{false};
std::thread g_watchdog;

std::uintptr_t strip(std::uint64_t p) { return static_cast<std::uintptr_t>(p & 0x0000'000F'FFFF'FFFFull); }

void sample_main_thread(StackSample& out) {
    out.count = 0;
    if (thread_suspend(g_main_thread) != KERN_SUCCESS) return;
    std::uintptr_t* frames = out.frames;
    arm_thread_state64_t st{};
    mach_msg_type_number_t n = ARM_THREAD_STATE64_COUNT;
    int count = 0;
    if (thread_get_state(g_main_thread, ARM_THREAD_STATE64, reinterpret_cast<thread_state_t>(&st), &n) ==
        KERN_SUCCESS) {
        frames[count++] = strip(arm_thread_state64_get_pc(st));
        frames[count++] = strip(arm_thread_state64_get_lr(st));
        std::uintptr_t fp = strip(arm_thread_state64_get_fp(st));
        while (fp >= g_stack_lo && fp + 16 <= g_stack_hi && (fp & 7u) == 0 && count < kMaxFrames) {
            const auto* frame = reinterpret_cast<const std::uint64_t*>(fp);
            const std::uintptr_t next = strip(frame[0]);
            const std::uintptr_t ret = strip(frame[1]);
            if (ret == 0) break;
            frames[count++] = ret;
            if (next <= fp) break;  // the stack grows down: caller frames are higher
            fp = next;
        }
    }
    thread_resume(g_main_thread);
    out.count = count;
}

void watchdog_loop() {
    while (!g_watchdog_stop.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        const std::int64_t start = g_pump_start.load(std::memory_order_acquire);
        if (start == 0) continue;
        const int taken = g_sample_count.load(std::memory_order_relaxed);
        const std::int64_t now = Clock::now_ns();
        if (taken >= kMaxSamples || now - start < kSampleEveryNs * (taken + 1)) continue;
        StackSample& sample = g_samples[taken];
        sample_main_thread(sample);
        sample.at_ns = now - start;
        // Published only if the pump that was sampled is still the current one.
        std::int64_t expected = start;
        if (g_pump_start.compare_exchange_strong(expected, start, std::memory_order_acq_rel)) {
            g_sample_count.store(taken + 1, std::memory_order_release);
        }
    }
}

void log_samples(int samples) {
    for (int k = 0; k < samples; ++k) {
        const StackSample& sample = g_samples[k];
        ENGINE_LOG_DEBUG("Event pump: main thread stack {:.1f} ms into the pump:", ns_to_ms(sample.at_ns));
        for (int i = 0; i < sample.count; ++i) {
            const std::uintptr_t pc = sample.frames[i];
            Dl_info info{};
            const bool found = dladdr(reinterpret_cast<const void*>(pc), &info) != 0;
            const char* lib = found && info.dli_fname ? std::strrchr(info.dli_fname, '/') : nullptr;
            ENGINE_LOG_DEBUG("  #{:<2} {} + {} ({})", i, found && info.dli_sname ? info.dli_sname : "?",
                             found && info.dli_saddr ? pc - reinterpret_cast<std::uintptr_t>(info.dli_saddr) : 0,
                             lib ? lib + 1 : "?");
        }
    }
}
#endif

struct PumpTrace {
    static constexpr std::int64_t kReportNs = 4'000'000;
    std::int64_t start = 0;

    void begin() {
        g_push_count.store(0, std::memory_order_relaxed);
        start = Clock::now_ns();
#if defined(__APPLE__)
        g_sample_count.store(0, std::memory_order_relaxed);
        g_pump_start.store(start, std::memory_order_release);
#endif
    }
    void end() const {
#if defined(__APPLE__)
        // The watchdog only publishes a sample while this pump is current; after this store
        // it may still be walking the stack into a slot, but never publishes it.
        g_pump_start.store(0, std::memory_order_release);
        const int samples = g_sample_count.load(std::memory_order_acquire);
#endif
        const std::int64_t total = Clock::now_ns() - start;
        if (total < kReportNs) return;
        // "+gap>0xTYPE": milliseconds since the previous event (or the pump's start), then the
        // SDL event type; the OS work that produced an event happens in the gap before it.
        char list[kMaxPushes * 20 + 8] = {};
        int n = 0;
        const int count = g_push_count.load(std::memory_order_relaxed);
        std::int64_t prev = start;
        for (int i = 0; i < count && i < kMaxPushes; ++i) {
            n += std::snprintf(list + n, sizeof(list) - static_cast<std::size_t>(n), "%s+%.2f>0x%x", i ? " " : "",
                               ns_to_ms(g_pushes[i].ns - prev), static_cast<unsigned>(g_pushes[i].type));
            prev = g_pushes[i].ns;
        }
        ENGINE_LOG_DEBUG("Event pump took {:.2f} ms ({:.2f} ms after the last event): {} events: {}{}", ns_to_ms(total),
                         ns_to_ms(Clock::now_ns() - prev), count, std::string_view(list, static_cast<std::size_t>(n)),
                         count > kMaxPushes ? " ..." : "");
#if defined(__APPLE__)
        log_samples(samples);
#endif
    }
};
}  // namespace
#endif

#if defined(__APPLE__)
namespace {
// AppKit fills parts of the menu bar lazily, on the first key equivalent search: to look
// for a key equivalent, -[NSApplication sendEvent:] populates the menus SDL created. Two
// of them are slow, and the work happens inside the event pump: the Services submenu waits
// for the pasteboard server's list of services (about 40 ms measured), and the Window menu,
// registered with -setWindowsMenu:, gets the "Move & Resize" items whose symbol images
// load from the system asset catalog (60-100 ms). A synthetic key event does not trigger
// the population, so it cannot be done ahead of time; a game needs neither menu, so they
// are detached: the Services item is removed and the Window menu stays as a plain menu
// (Minimize, Zoom, Full Screen and their shortcuts still work) that AppKit does not manage.
// The root cause: for every key press AppKit asks the menu bar for a matching key
// equivalent, and the first time it does it populates every menu, including the system
// Apple menu (symbol images loaded from the asset catalog: 50-75 ms measured in play
// sessions). Menu key equivalents need Command or Control, and a game's keys never have
// them, so plain key presses skip the menu search: -[NSMenu performKeyEquivalent:] answers
// NO for them without looking. Cmd+Q, Cmd+M, Cmd+H and Ctrl+Cmd+F still go to the menus.
using PerformKeyEquivalent = signed char (*)(id, SEL, id);
PerformKeyEquivalent g_menu_perform_key_equivalent = nullptr;

signed char menu_perform_key_equivalent(id self, SEL cmd, id event) {
    constexpr unsigned long kControl = 1ul << 18;  // NSEventModifierFlagControl
    constexpr unsigned long kCommand = 1ul << 20;  // NSEventModifierFlagCommand
    const unsigned long flags =
        reinterpret_cast<unsigned long (*)(id, SEL)>(objc_msgSend)(event, sel_registerName("modifierFlags"));
    if ((flags & (kControl | kCommand)) == 0) return 0;
    return g_menu_perform_key_equivalent(self, cmd, event);
}

void skip_menu_search_for_plain_keys() {
    Method m = class_getInstanceMethod(objc_getClass("NSMenu"), sel_registerName("performKeyEquivalent:"));
    if (m == nullptr || g_menu_perform_key_equivalent != nullptr) return;
    g_menu_perform_key_equivalent = reinterpret_cast<PerformKeyEquivalent>(
        method_setImplementation(m, reinterpret_cast<IMP>(menu_perform_key_equivalent)));
}

void detach_lazy_menus() {
    using Id = id;
    const auto sel = [](const char* name) { return sel_registerName(name); };
    const auto send = reinterpret_cast<Id (*)(Id, SEL)>(objc_msgSend);
    const auto send_obj = reinterpret_cast<void (*)(Id, SEL, Id)>(objc_msgSend);
    Id app = send(reinterpret_cast<Id>(objc_getClass("NSApplication")), sel("sharedApplication"));
    if (app == nullptr) return;
    if (Id services = send(app, sel("servicesMenu")); services != nullptr) {
        Id main_menu = send(app, sel("mainMenu"));
        Id items = main_menu != nullptr ? send(main_menu, sel("itemArray")) : nullptr;
        const auto count = items != nullptr ? reinterpret_cast<unsigned long (*)(Id, SEL)>(objc_msgSend)(items, sel("count")) : 0ul;
        const auto at = reinterpret_cast<Id (*)(Id, SEL, unsigned long)>(objc_msgSend);
        for (unsigned long i = 0; i < count; ++i) {  // the item that holds the Services menu, in any top menu
            Id submenu = send(at(items, sel("objectAtIndex:"), i), sel("submenu"));
            if (submenu == nullptr) continue;
            const long index = reinterpret_cast<long (*)(Id, SEL, Id)>(objc_msgSend)(submenu, sel("indexOfItemWithSubmenu:"), services);
            if (index >= 0) {
                reinterpret_cast<void (*)(Id, SEL, long)>(objc_msgSend)(submenu, sel("removeItemAtIndex:"), index);
                break;
            }
        }
        send_obj(app, sel("setServicesMenu:"), nullptr);
    }
    // The Window menu: its items move to a new menu that was never registered with
    // -setWindowsMenu: (the registration attaches the lazy updater to the menu object).
    if (Id windows = send(app, sel("windowsMenu")); windows != nullptr) {
        send_obj(app, sel("setWindowsMenu:"), nullptr);
        Id main_menu = send(app, sel("mainMenu"));
        const long index = main_menu != nullptr
                               ? reinterpret_cast<long (*)(Id, SEL, Id)>(objc_msgSend)(main_menu, sel("indexOfItemWithSubmenu:"), windows)
                               : -1;
        if (index >= 0) {
            Id top = reinterpret_cast<Id (*)(Id, SEL, long)>(objc_msgSend)(main_menu, sel("itemAtIndex:"), index);
            Id title = send(windows, sel("title"));
            Id plain = reinterpret_cast<Id (*)(Id, SEL, Id)>(objc_msgSend)(
                send(reinterpret_cast<Id>(objc_getClass("NSMenu")), sel("alloc")), sel("initWithTitle:"), title);
            const auto count = reinterpret_cast<long (*)(Id, SEL)>(objc_msgSend);
            while (count(windows, sel("numberOfItems")) > 0) {
                Id item = reinterpret_cast<Id (*)(Id, SEL, long)>(objc_msgSend)(windows, sel("itemAtIndex:"), 0l);
                send(item, sel("retain"));
                reinterpret_cast<void (*)(Id, SEL, long)>(objc_msgSend)(windows, sel("removeItemAtIndex:"), 0l);
                send_obj(plain, sel("addItem:"), item);
                send(item, sel("release"));
            }
            send_obj(top, sel("setSubmenu:"), plain);
            send(plain, sel("release"));  // the menu item keeps it
        }
    }
}
}  // namespace
#endif

bool Platform::init(RunMode mode) {
    if (initialized_) return true;
    mode_ = mode;
    SDL_SetAppMetadata("Engine", nullptr, nullptr);
    SDL_InitFlags flags = SDL_INIT_VIDEO | SDL_INIT_GAMEPAD;
    if (mode == RunMode::Background) {
        // Quiet window: the app must not activate or steal focus from the user's work.
        // macOS: accessory activation policy (no Dock icon, no menu bar, no activation at
        // launch); windows are not activated when shown or raised. No gamepads: input is
        // ignored anyway.
        SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
        SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, "0");
        SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_RAISED, "0");
        flags = SDL_INIT_VIDEO;
    } else if (mode == RunMode::Headless) {
        // No window system at all (macOS: no NSApplication, no Dock icon). Events only, so
        // SIGINT/SIGTERM still arrive as a quit event.
        flags = SDL_INIT_EVENTS;
    }
    if (!SDL_Init(flags)) {
        ENGINE_LOG_CRITICAL("SDL initialization failed: {}", SDL_GetError());
        return false;
    }
    initialized_ = true;
#if defined(__APPLE__)
    if (mode == RunMode::Interactive) {
        skip_menu_search_for_plain_keys();
        detach_lazy_menus();  // SDL created them in SDL_Init; this keeps Command shortcuts cheap too
    }
#endif
#ifndef NDEBUG
    SDL_AddEventWatch(record_push, nullptr);  // pump timing (Debug builds only)
#if defined(__APPLE__)
    g_main_thread = mach_thread_self();
    g_stack_hi = reinterpret_cast<std::uintptr_t>(pthread_get_stackaddr_np(pthread_self()));
    g_stack_lo = g_stack_hi - pthread_get_stacksize_np(pthread_self());
    g_watchdog_stop.store(false);
    g_watchdog = std::thread(watchdog_loop);
#endif
#endif
    const int v = SDL_GetVersion();
    const char* mode_name = mode == RunMode::Interactive  ? "interactive"
                            : mode == RunMode::Background ? "background (quiet window, input ignored)"
                                                          : "headless (no window, no input)";
    ENGINE_LOG_INFO("Platform: SDL {}.{}.{}, video driver '{}', {}", SDL_VERSIONNUM_MAJOR(v), SDL_VERSIONNUM_MINOR(v),
                    SDL_VERSIONNUM_MICRO(v), SDL_GetCurrentVideoDriver() ? SDL_GetCurrentVideoDriver() : "none",
                    mode_name);
    return true;
}

void Platform::shutdown() {
    if (!initialized_) return;
    for (auto& slot : gamepads_) {
        if (slot.handle != nullptr) SDL_CloseGamepad(static_cast<SDL_Gamepad*>(slot.handle));
        slot = GamepadSlot{};
    }
#ifndef NDEBUG
    SDL_RemoveEventWatch(record_push, nullptr);
#if defined(__APPLE__)
    g_watchdog_stop.store(true);
    if (g_watchdog.joinable()) g_watchdog.join();
#endif
#endif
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

std::string Platform::clipboard_text() {
    char* text = SDL_GetClipboardText();
    std::string out = text != nullptr ? text : "";
    SDL_free(text);
    return out;
}

void Platform::set_clipboard_text(const std::string& text) { SDL_SetClipboardText(text.c_str()); }

void Platform::open_file(const std::string& path) {
    std::string url = "file://";
    for (const char c : path) {  // percent-encode what a URL path cannot hold as is
        const auto u = static_cast<unsigned char>(c);
        if (std::isalnum(u) || std::strchr("/-._~", c) != nullptr) {
            url += c;
        } else {
            char buf[4];
            std::snprintf(buf, sizeof(buf), "%%%02X", u);
            url += buf;
        }
    }
    if (!SDL_OpenURL(url.c_str())) ENGINE_LOG_WARN("Could not open {}: {}", path, SDL_GetError());
}

#if defined(__APPLE__)
// ClipboardApple.mm: NSPasteboard gives file URLs, and converts TIFF-only images to PNG.
bool apple_clipboard_attachment(Platform::ClipboardAttachment& out);
#endif

namespace {

// "file:///a/b%20c" -> "/a/b c"; empty for other URIs.
std::string file_uri_path(std::string_view uri) {
    constexpr std::string_view kScheme = "file://";
    if (!uri.starts_with(kScheme)) return {};
    uri.remove_prefix(kScheme.size());
    const std::size_t slash = uri.find('/');  // skip a host ("file://localhost/...")
    if (slash == std::string_view::npos) return {};
    uri.remove_prefix(slash);
    std::string path;
    for (std::size_t i = 0; i < uri.size(); ++i) {
        if (uri[i] == '%' && i + 2 < uri.size()) {
            const std::string hex(uri.substr(i + 1, 2));
            char* end = nullptr;
            const long v = std::strtol(hex.c_str(), &end, 16);
            if (end == hex.c_str() + 2) {
                path += static_cast<char>(v);
                i += 2;
                continue;
            }
        }
        path += uri[i];
    }
    return path;
}

}  // namespace

Platform::ClipboardAttachment Platform::clipboard_attachment() {
    ClipboardAttachment out;
#if defined(__APPLE__)
    if (apple_clipboard_attachment(out)) return out;
#endif
    // Other systems: SDL's MIME types (X11/Wayland offer text/uri-list for copied files).
    std::size_t size = 0;
    if (SDL_HasClipboardData("text/uri-list")) {
        if (void* data = SDL_GetClipboardData("text/uri-list", &size)) {
            const std::string_view list(static_cast<const char*>(data), size);
            std::size_t begin = 0;
            while (begin < list.size()) {
                std::size_t end = list.find('\n', begin);
                if (end == std::string_view::npos) end = list.size();
                std::string_view line = list.substr(begin, end - begin);
                while (!line.empty() && (line.back() == '\r' || line.back() == '\0')) line.remove_suffix(1);
                if (!line.empty() && line.front() != '#') {
                    if (std::string p = file_uri_path(line); !p.empty()) out.files.push_back(std::move(p));
                }
                begin = end + 1;
            }
            SDL_free(data);
        }
        if (!out.files.empty()) return out;
    }
    if (SDL_HasClipboardText()) return out;  // text (possibly with a rendering of itself): paste the text
    for (const char* mime : {"image/png", "image/jpeg", "image/gif", "image/bmp"}) {
        if (!SDL_HasClipboardData(mime)) continue;
        if (void* data = SDL_GetClipboardData(mime, &size)) {
            const auto* bytes = static_cast<const std::uint8_t*>(data);
            out.image.assign(bytes, bytes + size);
            SDL_free(data);
            if (!out.image.empty()) break;
        }
    }
    return out;
}

void Platform::show_open_image_dialog(std::function<void(std::vector<std::string>)> done, bool allow_many) {
    static const SDL_DialogFileFilter kFilters[] = {{"Images", "png;jpg;jpeg;webp;gif;bmp;tga"}};
    auto* holder = new std::function<void(std::vector<std::string>)>(std::move(done));
    SDL_ShowOpenFileDialog(
        [](void* userdata, const char* const* files, int) {
            auto* cb = static_cast<std::function<void(std::vector<std::string>)>*>(userdata);
            std::vector<std::string> paths;
            for (const char* const* f = files; f != nullptr && *f != nullptr; ++f) paths.emplace_back(*f);
            (*cb)(std::move(paths));
            delete cb;
        },
        holder, nullptr, kFilters, 1, nullptr, allow_many);
}

void Platform::show_save_image_dialog(std::function<void(std::string)> done, const std::string& default_path) {
    static const SDL_DialogFileFilter kFilters[] = {{"PNG image", "png"}, {"JPEG image", "jpg;jpeg"}};
    auto* holder = new std::function<void(std::string)>(std::move(done));
    SDL_ShowSaveFileDialog(
        [](void* userdata, const char* const* files, int) {
            auto* cb = static_cast<std::function<void(std::string)>*>(userdata);
            (*cb)(files != nullptr && files[0] != nullptr ? std::string(files[0]) : std::string{});
            delete cb;
        },
        holder, nullptr, kFilters, 2, default_path.empty() ? nullptr : default_path.c_str());
}

void Platform::sleep_precise(std::int64_t ns) {
    if (ns > 0) SDL_DelayPrecise(static_cast<Uint64>(ns));
}


void Platform::pump_events(const Window& window, Input& input, EventDispatcher& events) {
    const SDL_WindowID window_id = window.id();
    bool resized = false;
    bool scale_changed = false;

    SDL_Event e;
#ifndef NDEBUG
    // Debug builds: a slow pump is logged with the events it delivered, to find which OS
    // input path stalls (the OS work happens inside the poll that returns the next event).
    PumpTrace trace;
    trace.begin();
    while (SDL_PollEvent(&e)) {
#else
    while (SDL_PollEvent(&e)) {
#endif
        // Window events carry a window id; drop those meant for other windows.
        if (e.type >= SDL_EVENT_WINDOW_FIRST && e.type <= SDL_EVENT_WINDOW_LAST && e.window.windowID != window_id) {
            continue;
        }
        // Automated runs (quiet window, headless): the user's keyboard and mouse belong to
        // the user, never to the game.
        if (mode_ != RunMode::Interactive && is_input_event(e.type)) continue;
        switch (e.type) {
            case SDL_EVENT_QUIT: events.publish(QuitRequestedEvent{}); break;
            case SDL_EVENT_WINDOW_CLOSE_REQUESTED: events.publish(WindowCloseRequestedEvent{}); break;
            case SDL_EVENT_WINDOW_RESIZED:
            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED: resized = true; break;
            case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED: scale_changed = true; break;
            case SDL_EVENT_WINDOW_EXPOSED: window_exposed_ = true; break;
            case SDL_EVENT_WINDOW_HIDDEN: window_exposed_ = false; break;
            case SDL_EVENT_WINDOW_FOCUS_GAINED:
                relative_motion_seen_ = false;
                deliver(WindowFocusChangedEvent{true}, input, events);
                break;
            case SDL_EVENT_WINDOW_FOCUS_LOST:
                relative_motion_seen_ = false;
                deliver(WindowFocusChangedEvent{false}, input, events);
                break;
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

            case SDL_EVENT_TEXT_INPUT: {
                TextInputEvent t;
                std::size_t n = std::strlen(e.text.text);
                if (n >= sizeof(t.text)) {
                    n = sizeof(t.text) - 1;
                    while (n > 0 && (static_cast<unsigned char>(e.text.text[n]) & 0xC0) == 0x80) --n;  // not mid-character
                }
                std::memcpy(t.text, e.text.text, n);
                deliver(t, input, events);
                break;
            }

            case SDL_EVENT_MOUSE_MOTION: {
                // The first relative motion after relative mode turns on (it is re-applied on
                // every focus gain) is not a real movement: SDL warps the cursor to the window
                // centre and, on macOS, adds the warp to the first delta (measured: -640, -360
                // in a 1280x720 window), which would snap a mouse-look camera. Drop that delta.
                float dx = e.motion.xrel, dy = e.motion.yrel;
                const bool relative = SDL_GetWindowRelativeMouseMode(SDL_GetWindowFromID(window_id));
                if (relative && !relative_motion_seen_) dx = dy = 0.0f;
                relative_motion_seen_ = relative;
                deliver(MouseMoveEvent{e.motion.x, e.motion.y, dx, dy}, input, events);
                break;
            }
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

#ifndef NDEBUG
    trace.end();
#endif
    if (resized) {
        const Extent2D s = window.size();
        const Extent2D p = window.pixel_size();
        events.publish(WindowResizedEvent{s.width, s.height, p.width, p.height});
    }
    if (scale_changed) {
        events.publish(WindowDisplayScaleChangedEvent{window.display_scale()});
    }
}

// ---- Application menu items -------------------------------------------------------------------

#if defined(__APPLE__)
namespace {
struct AppMenuItem {
    id item = nullptr;  // the NSMenuItem (retained)
    std::function<void()> on_choose;
};
std::map<std::string, AppMenuItem>& app_menu_items() {
    static std::map<std::string, AppMenuItem> items;
    return items;
}

SEL app_menu_action() { return sel_registerName("engineAppMenuItem:"); }

// The menu items' action: the item's title says which callback to run.
void app_menu_item_chosen(id, SEL, id sender) {
    const auto send = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend);
    id title = send(sender, sel_registerName("title"));
    const char* utf8 = title != nullptr ? reinterpret_cast<const char* (*)(id, SEL)>(objc_msgSend)(title, sel_registerName("UTF8String")) : nullptr;
    if (utf8 == nullptr) return;
    const auto it = app_menu_items().find(utf8);
    if (it == app_menu_items().end() || !it->second.on_choose) return;
    const std::function<void()> f = it->second.on_choose;  // the callback may remove the item
    f();
}

// One object, of a class made at run time, is the target of every item.
id app_menu_target() {
    static id target = [] {
        Class cls = objc_getClass("EngineAppMenuTarget");
        if (cls == nullptr) {
            cls = objc_allocateClassPair(objc_getClass("NSObject"), "EngineAppMenuTarget", 0);
            class_addMethod(cls, app_menu_action(), reinterpret_cast<IMP>(app_menu_item_chosen), "v@:@");
            objc_registerClassPair(cls);
        }
        const auto send = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend);
        return send(send(reinterpret_cast<id>(cls), sel_registerName("alloc")), sel_registerName("init"));
    }();
    return target;
}

// The submenu of the first item of the menu bar: the application menu.
id app_menu() {
    const auto send = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend);
    id app = send(reinterpret_cast<id>(objc_getClass("NSApplication")), sel_registerName("sharedApplication"));
    id main_menu = app != nullptr ? send(app, sel_registerName("mainMenu")) : nullptr;
    if (main_menu == nullptr || reinterpret_cast<long (*)(id, SEL)>(objc_msgSend)(main_menu, sel_registerName("numberOfItems")) == 0) {
        return nullptr;
    }
    id first = reinterpret_cast<id (*)(id, SEL, long)>(objc_msgSend)(main_menu, sel_registerName("itemAtIndex:"), 0l);
    return first != nullptr ? send(first, sel_registerName("submenu")) : nullptr;
}
}  // namespace
#endif

void Platform::add_app_menu_item(const std::string& title, std::function<void()> on_choose) {
#if defined(__APPLE__)
    auto& items = app_menu_items();
    if (auto it = items.find(title); it != items.end()) {
        it->second.on_choose = std::move(on_choose);
        return;
    }
    id menu = app_menu();
    if (menu == nullptr) return;
    const auto send = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend);
    const auto string = [&](const char* s) {
        return reinterpret_cast<id (*)(id, SEL, const char*)>(objc_msgSend)(reinterpret_cast<id>(objc_getClass("NSString")),
                                                                            sel_registerName("stringWithUTF8String:"), s);
    };
    id item = reinterpret_cast<id (*)(id, SEL, id, SEL, id)>(objc_msgSend)(
        send(reinterpret_cast<id>(objc_getClass("NSMenuItem")), sel_registerName("alloc")),
        sel_registerName("initWithTitle:action:keyEquivalent:"), string(title.c_str()), app_menu_action(), string(""));
    reinterpret_cast<void (*)(id, SEL, id)>(objc_msgSend)(item, sel_registerName("setTarget:"), app_menu_target());
    // Above "About ...": the items added first stay on top.
    reinterpret_cast<void (*)(id, SEL, id, long)>(objc_msgSend)(menu, sel_registerName("insertItem:atIndex:"), item,
                                                               static_cast<long>(items.size()));
    items[title] = AppMenuItem{item, std::move(on_choose)};  // keeps the reference from alloc
    if (items.size() == 1) {  // a separator between the engine's items and the system's
        id sep = send(reinterpret_cast<id>(objc_getClass("NSMenuItem")), sel_registerName("separatorItem"));
        reinterpret_cast<void (*)(id, SEL, id, long)>(objc_msgSend)(menu, sel_registerName("insertItem:atIndex:"), sep, 1l);
    }
#else
    (void)title;
    (void)on_choose;
#endif
}

void Platform::remove_app_menu_item(const std::string& title) {
#if defined(__APPLE__)
    auto& items = app_menu_items();
    const auto it = items.find(title);
    if (it == items.end()) return;
    id item = it->second.item;
    items.erase(it);
    const auto send = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend);
    if (id menu = send(item, sel_registerName("menu")); menu != nullptr) {
        const long index = reinterpret_cast<long (*)(id, SEL, id)>(objc_msgSend)(menu, sel_registerName("indexOfItem:"), item);
        reinterpret_cast<void (*)(id, SEL, id)>(objc_msgSend)(menu, sel_registerName("removeItem:"), item);
        // The separator under the last engine item goes with it.
        if (items.empty() && index >= 0 &&
            index < reinterpret_cast<long (*)(id, SEL)>(objc_msgSend)(menu, sel_registerName("numberOfItems"))) {
            id next = reinterpret_cast<id (*)(id, SEL, long)>(objc_msgSend)(menu, sel_registerName("itemAtIndex:"), index);
            if (reinterpret_cast<signed char (*)(id, SEL)>(objc_msgSend)(next, sel_registerName("isSeparatorItem"))) {
                reinterpret_cast<void (*)(id, SEL, long)>(objc_msgSend)(menu, sel_registerName("removeItemAtIndex:"), index);
            }
        }
    }
    send(item, sel_registerName("release"));
#else
    (void)title;
#endif
}

}  // namespace engine
