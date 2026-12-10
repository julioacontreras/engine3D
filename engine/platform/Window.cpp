#include "platform/Window.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <string>
#include <cstring>
#include <utility>

#if defined(__APPLE__)
#include <objc/message.h>
#include <objc/runtime.h>
#endif

#include "core/Log.h"

namespace engine {
namespace {

SDL_Window* sdl(void* handle) { return static_cast<SDL_Window*>(handle); }

}  // namespace

Window::~Window() { destroy(); }

Window::Window(Window&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      metal_view_(std::exchange(other.metal_view_, nullptr)),
      quiet_(std::exchange(other.quiet_, false)) {}

Window& Window::operator=(Window&& other) noexcept {
    if (this != &other) {
        destroy();
        handle_ = std::exchange(other.handle_, nullptr);
        metal_view_ = std::exchange(other.metal_view_, nullptr);
        quiet_ = std::exchange(other.quiet_, false);
    }
    return *this;
}

bool Window::create(const WindowDesc& desc) {
    destroy();
    SDL_WindowFlags flags = SDL_WINDOW_HIGH_PIXEL_DENSITY;
    if (desc.resizable) flags |= SDL_WINDOW_RESIZABLE;
    if (desc.hidden) flags |= SDL_WINDOW_HIDDEN;
    if (desc.quiet) flags |= SDL_WINDOW_NOT_FOCUSABLE;
    if (desc.vulkan) {
        flags |= SDL_WINDOW_VULKAN;
    } else {
#if defined(__APPLE__)
        flags |= SDL_WINDOW_METAL;
#endif
    }
    const std::string title(desc.title);  // SDL needs a NUL-terminated string
    SDL_Window* window = SDL_CreateWindow(title.c_str(), desc.width, desc.height, flags);
    if (window == nullptr) {
        ENGINE_LOG_ERROR("Window creation failed: {}", SDL_GetError());
        return false;
    }
    handle_ = window;
    quiet_ = desc.quiet;
    const Extent2D px = pixel_size();
    ENGINE_LOG_INFO("Window '{}' opened: {}x{} points, {}x{} pixels, scale {:.2f}, display {:.1f} Hz", title,
                    desc.width, desc.height, px.width, px.height, display_scale(), refresh_rate());
    return true;
}

void Window::destroy() {
    destroy_metal_view();  // SDL requires the view to go before the window
    if (handle_ != nullptr) {
        SDL_DestroyWindow(sdl(handle_));
        handle_ = nullptr;
    }
}

Extent2D Window::size() const {
    Extent2D e;
    if (handle_ != nullptr) SDL_GetWindowSize(sdl(handle_), &e.width, &e.height);
    return e;
}

Extent2D Window::pixel_size() const {
    Extent2D e;
    if (handle_ != nullptr) SDL_GetWindowSizeInPixels(sdl(handle_), &e.width, &e.height);
    return e;
}

float Window::display_scale() const {
    if (handle_ == nullptr) return 1.0f;
    const float s = SDL_GetWindowDisplayScale(sdl(handle_));
    return s > 0.0f ? s : 1.0f;
}

float Window::refresh_rate() const {
    if (handle_ == nullptr) return 0.0f;
    const SDL_DisplayID display = SDL_GetDisplayForWindow(sdl(handle_));
    if (display == 0) return 0.0f;
    const SDL_DisplayMode* mode = SDL_GetCurrentDisplayMode(display);
    return mode != nullptr ? mode->refresh_rate : 0.0f;
}

bool Window::is_minimized() const {
    return handle_ != nullptr && (SDL_GetWindowFlags(sdl(handle_)) & SDL_WINDOW_MINIMIZED) != 0;
}

bool Window::is_visible() const {
    return handle_ != nullptr && (SDL_GetWindowFlags(sdl(handle_)) & SDL_WINDOW_HIDDEN) == 0;
}

void Window::raise() {
    if (handle_ != nullptr && !quiet_) SDL_RaiseWindow(sdl(handle_));
}

void Window::show() {
    if (handle_ == nullptr) return;
    SDL_ShowWindow(sdl(handle_));
    if (!quiet_) {
        SDL_RaiseWindow(sdl(handle_));
        return;
    }
#if defined(__APPLE__)
    // Quiet: SDL ordered the window in without activating (SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN
    // is 0 in Background mode); move it behind every other window on screen. Both happen in
    // the same run-loop turn, so the window server never composites it in front.
    const NativeWindowHandle h = native_handle();
    if (h.window != nullptr) {
        using OrderBack = void (*)(::id, SEL, ::id);
        reinterpret_cast<OrderBack>(objc_msgSend)(static_cast<::id>(h.window), sel_registerName("orderBack:"), nullptr);
    }
#endif
}

bool Window::has_focus() const {
    return handle_ != nullptr && (SDL_GetWindowFlags(sdl(handle_)) & SDL_WINDOW_INPUT_FOCUS) != 0;
}

void Window::set_title(std::string_view title) {
    if (handle_ == nullptr) return;
    const std::string t(title);
    SDL_SetWindowTitle(sdl(handle_), t.c_str());
}

bool Window::set_relative_mouse_mode(bool enabled) {
    if (handle_ == nullptr) return false;
    if (!SDL_SetWindowRelativeMouseMode(sdl(handle_), enabled)) {
        ENGINE_LOG_WARN("Relative mouse mode unavailable: {}", SDL_GetError());
        return false;
    }
    return true;
}

void Window::set_text_input(bool enabled) {
    if (handle_ == nullptr) return;
    if (enabled) {
        SDL_StartTextInput(sdl(handle_));
    } else {
        SDL_StopTextInput(sdl(handle_));
    }
}

void* Window::metal_layer() {
#if defined(__APPLE__)
    if (handle_ == nullptr) return nullptr;
    if (metal_view_ == nullptr) {
        metal_view_ = SDL_Metal_CreateView(sdl(handle_));
        if (metal_view_ == nullptr) {
            ENGINE_LOG_ERROR("Metal view creation failed: {}", SDL_GetError());
            return nullptr;
        }
    }
    void* layer = SDL_Metal_GetLayer(static_cast<SDL_MetalView>(metal_view_));
    if (layer == nullptr) ENGINE_LOG_ERROR("Metal view has no CAMetalLayer: {}", SDL_GetError());
    return layer;
#else
    ENGINE_LOG_ERROR("Metal is not available on this platform");
    return nullptr;
#endif
}

std::uint64_t Window::create_vulkan_surface(void* instance) {
    if (handle_ == nullptr || instance == nullptr) return 0;
    VkSurfaceKHR surface{};
    if (!SDL_Vulkan_CreateSurface(sdl(handle_), static_cast<VkInstance>(instance), nullptr, &surface)) {
        ENGINE_LOG_ERROR("Vulkan surface creation failed: {}", SDL_GetError());
        return 0;
    }
    // VkSurfaceKHR is a 64-bit handle: a pointer on 64-bit platforms, an integer on 32-bit ones.
    std::uint64_t bits = 0;
    std::memcpy(&bits, &surface, sizeof(surface));
    return bits;
}

void Window::destroy_metal_view() {
#if defined(__APPLE__)
    if (metal_view_ != nullptr) {
        SDL_Metal_DestroyView(static_cast<SDL_MetalView>(metal_view_));
        metal_view_ = nullptr;
    }
#endif
}

std::uint32_t Window::id() const { return handle_ != nullptr ? SDL_GetWindowID(sdl(handle_)) : 0; }

NativeWindowHandle Window::native_handle() const {
    NativeWindowHandle h;
    if (handle_ == nullptr) return h;
    const SDL_PropertiesID props = SDL_GetWindowProperties(sdl(handle_));
#if defined(__APPLE__)
    h.system = NativeWindowSystem::Cocoa;
    h.window = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr);
#elif defined(_WIN32)
    h.system = NativeWindowSystem::Win32;
    h.window = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
    h.display = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WIN32_INSTANCE_POINTER, nullptr);
#else
    const char* driver = SDL_GetCurrentVideoDriver();
    const std::string_view name = driver != nullptr ? driver : "";
    if (name == "wayland") {
        h.system = NativeWindowSystem::Wayland;
        h.window = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, nullptr);
        h.display = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER, nullptr);
    } else if (name == "x11") {
        h.system = NativeWindowSystem::X11;
        h.display = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_X11_DISPLAY_POINTER, nullptr);
        h.x11_window = static_cast<std::uint64_t>(SDL_GetNumberProperty(props, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0));
    }
#endif
    return h;
}

}  // namespace engine
