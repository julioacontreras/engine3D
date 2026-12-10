#pragma once

#include <cstdint>
#include <string_view>

namespace engine {

struct WindowDesc {
    std::string_view title = "Engine";
    std::int32_t width = 1280;   // logical points; the pixel size depends on the display scale
    std::int32_t height = 720;
    bool resizable = true;
    // Created hidden; show() makes it visible. The application shows the window once the
    // first frame can be drawn, so window activation does not land in gameplay frames.
    bool hidden = false;
    // Quiet window for automated runs (RunMode::Background): never takes focus, and show()
    // puts it behind the other windows instead of raising it. Requires a Platform
    // initialized in Background mode, so the app itself does not activate either.
    bool quiet = false;
    // Window for the Vulkan backend (SDL_WINDOW_VULKAN; also on macOS, through MoltenVK)
    // instead of Metal. create_vulkan_surface() needs it.
    bool vulkan = false;
};

struct Extent2D {
    std::int32_t width = 0;
    std::int32_t height = 0;
};

// OS window handles for graphics backends. The engine never interprets them; a
// backend casts them to its own types (for example NSWindow* on macOS).
enum class NativeWindowSystem : std::uint8_t { Unknown, Cocoa, Win32, X11, Wayland };

struct NativeWindowHandle {
    NativeWindowSystem system = NativeWindowSystem::Unknown;
    void* window = nullptr;   // Cocoa: NSWindow*. Win32: HWND. Wayland: wl_surface*. X11: unused.
    void* display = nullptr;  // Win32: HINSTANCE. Wayland: wl_display*. X11: Display*. Cocoa: unused.
    std::uint64_t x11_window = 0;  // X11: Window
};

// One OS window. Move-only RAII: the window closes when the object is destroyed.
// Requires an initialized Platform (see platform/Platform.h).
//
// The window is created high-DPI aware (back buffer at full pixel density) and, on
// macOS, as a Metal-capable window, so the Phase 2 Metal backend can attach a
// CAMetalLayer to it. Renderers must size their swapchain from pixel_size(), not
// size().
class Window {
public:
    Window() = default;
    ~Window();
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;
    Window(Window&& other) noexcept;
    Window& operator=(Window&& other) noexcept;

    // Opens the window. Returns false (and logs why) on failure.
    bool create(const WindowDesc& desc);
    void destroy();
    bool is_open() const { return handle_ != nullptr; }

    Extent2D size() const;        // logical points
    Extent2D pixel_size() const;  // drawable pixels
    float display_scale() const;  // pixels per point times the OS UI scale; 1.0 if unknown
    float refresh_rate() const;   // Hz of the display showing the window; 0 if unknown
    bool is_minimized() const;
    bool is_visible() const;
    // Makes a hidden window visible and brings it to the front; a quiet window is shown
    // behind every other window without activating.
    void show();
    // Brings the window to the front (not in the quiet modes, which never take focus).
    void raise();
    bool has_focus() const;

    // Copies the title (allocates); not for per-frame use.
    void set_title(std::string_view title);

    // Hides the cursor and reports unbounded relative motion (mouse-look).
    bool set_relative_mouse_mode(bool enabled);

    // Starts or stops text input (Input::text_input(), TextInputEvent). Off by default: games
    // read physical keys, and on macOS text input has a start-up cost (see Application.cpp).
    void set_text_input(bool enabled);

    // Platform-neutral id used to route OS events to this window.
    std::uint32_t id() const;

    NativeWindowHandle native_handle() const;

    // macOS: creates (once) a Metal view covering the window's content area and returns
    // its CAMetalLayer* as an opaque pointer, for the Metal backend's swapchain. The view
    // is owned by the window and destroyed with it. Returns nullptr (and logs why) on
    // failure or on platforms without Metal. Repeated calls return the same layer.
    void* metal_layer();

    // Vulkan: creates a VkSurfaceKHR for this window on `instance` (a VkInstance, opaque so no
    // Vulkan header leaks out) through SDL_Vulkan_CreateSurface, and returns its handle bits;
    // 0 (logged) on failure. The window must have been created with WindowDesc::vulkan. The
    // caller owns the surface and destroys it before the window.
    std::uint64_t create_vulkan_surface(void* instance);

private:
    void destroy_metal_view();

    void* handle_ = nullptr;      // SDL_Window*; kept opaque so no SDL header leaks out
    void* metal_view_ = nullptr;  // SDL_MetalView (macOS only)
    bool quiet_ = false;
};

}  // namespace engine
