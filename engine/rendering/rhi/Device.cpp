#include "rendering/rhi/Device.h"

#include <cctype>
#include <cstdlib>
#include <string>

#include "core/Log.h"

namespace engine::rhi {

#if defined(__APPLE__)
std::unique_ptr<Device> create_metal_device(const DeviceDesc& desc);  // metal/MetalDevice.mm
#endif
#if defined(ENGINE_HAS_VULKAN)
std::unique_ptr<Device> create_vulkan_device(const DeviceDesc& desc);  // vulkan/VulkanDevice.cpp
#endif

std::string_view backend_name(Backend backend) {
    switch (backend) {
        case Backend::Metal: return "metal";
        case Backend::Vulkan: return "vulkan";
        case Backend::Default: break;
    }
    return "default";
}

Backend parse_backend(std::string_view text, bool* ok) {
    std::string lower(text);
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    Backend b = Backend::Default;
    if (lower == "metal") b = Backend::Metal;
    if (lower == "vulkan") b = Backend::Vulkan;
    if (ok != nullptr) *ok = b != Backend::Default;
    return b;
}

bool backend_available(Backend backend) {
    switch (backend) {
        case Backend::Metal:
#if defined(__APPLE__)
            return true;
#else
            return false;
#endif
        case Backend::Vulkan:
#if defined(ENGINE_HAS_VULKAN)
            return true;
#else
            return false;
#endif
        case Backend::Default: return true;
    }
    return false;
}

Backend resolve_backend(Backend requested) {
    if (requested != Backend::Default) return requested;
    if (const char* env = std::getenv("ENGINE_BACKEND"); env != nullptr && env[0] != '\0') {
        bool ok = false;
        const Backend b = parse_backend(env, &ok);
        if (ok) return b;
        ENGINE_LOG_WARN("ENGINE_BACKEND={} is not 'metal' or 'vulkan'; using the platform default", env);
    }
#if defined(__APPLE__)
    return Backend::Metal;
#else
    return Backend::Vulkan;
#endif
}

std::unique_ptr<Device> create_device(const DeviceDesc& in) {
    DeviceDesc desc = in;
    // ENGINE_GPU_VALIDATION=1 turns on the backend debug layers (Vulkan validation layers) without
    // rebuilding; DeviceDesc::validation does the same from code.
    if (const char* env = std::getenv("ENGINE_GPU_VALIDATION"); env != nullptr && env[0] != '\0' && env[0] != '0') {
        desc.validation = true;
    }
    const Backend backend = resolve_backend(desc.backend);
    if (!backend_available(backend)) {
        ENGINE_LOG_ERROR("The {} backend is not available in this build", backend_name(backend));
        return nullptr;
    }
    switch (backend) {
#if defined(__APPLE__)
        case Backend::Metal: return create_metal_device(desc);
#endif
#if defined(ENGINE_HAS_VULKAN)
        case Backend::Vulkan: return create_vulkan_device(desc);
#endif
        default: break;
    }
    ENGINE_LOG_ERROR("No rendering backend for this platform");
    return nullptr;
}

}  // namespace engine::rhi
