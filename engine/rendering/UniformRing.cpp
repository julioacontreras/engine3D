#include "rendering/UniformRing.h"

#include "core/Log.h"

namespace engine {

bool UniformRing::init(rhi::Device& device, std::size_t bytes_per_frame, std::string_view debug_name,
                       rhi::BufferUsage usage) {
    usage_ = usage;
    debug_name_ = debug_name;
    alignment_ = device.uniform_buffer_alignment();
    region_size_ = (bytes_per_frame + alignment_ - 1) / alignment_ * alignment_;
    rhi::BufferDesc desc;
    desc.size = region_size_ * device.frames_in_flight();
    desc.usage = usage_;
    desc.memory = rhi::MemoryType::Upload;
    desc.debug_name = debug_name;
    buffer_ = device.create_buffer(desc);
    base_ = static_cast<std::uint8_t*>(device.mapped_data(buffer_));
    region_offset_ = cursor_ = 0;
    overflow_logged_ = false;
    return base_ != nullptr;
}

bool UniformRing::resize(rhi::Device& device, std::size_t bytes_per_frame) {
    if (buffer_.valid()) device.destroy(buffer_);  // deferred until the GPU is done with it
    buffer_ = {};
    base_ = nullptr;
    return init(device, bytes_per_frame, debug_name_, usage_);
}

void UniformRing::shutdown(rhi::Device& device) {
    if (buffer_.valid()) device.destroy(buffer_);
    buffer_ = {};
    base_ = nullptr;
}

void UniformRing::begin_frame(std::uint32_t frame_index) {
    region_offset_ = region_size_ * frame_index;
    cursor_ = 0;
}

UniformRing::Allocation UniformRing::allocate(std::size_t size) {
    const std::size_t aligned = (size + alignment_ - 1) / alignment_ * alignment_;
    if (base_ == nullptr || cursor_ + aligned > region_size_) {
        if (!overflow_logged_) {
            ENGINE_LOG_ERROR("{}: frame region of {} bytes is full; draws are being dropped", debug_name_, region_size_);
            overflow_logged_ = true;
        }
        return {};
    }
    Allocation a{buffer_, region_offset_ + cursor_, base_ + region_offset_ + cursor_};
    cursor_ += aligned;
    return a;
}

}  // namespace engine
