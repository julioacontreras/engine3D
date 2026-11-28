#include "rendering/rhi/Device.h"

#include "core/Log.h"

namespace engine::rhi {

#if defined(__APPLE__)
std::unique_ptr<Device> create_metal_device(const DeviceDesc& desc);  // metal/MetalDevice.mm
#endif

std::unique_ptr<Device> create_device(const DeviceDesc& desc) {
#if defined(__APPLE__)
    return create_metal_device(desc);
#else
    (void)desc;
    ENGINE_LOG_ERROR("No rendering backend for this platform yet (the Vulkan backend is not implemented)");
    return nullptr;
#endif
}

}  // namespace engine::rhi
