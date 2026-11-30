#pragma once

// Per-frame linear allocator for uniform data, on one persistently mapped Upload buffer
// split into one region per frame in flight. Allocation is a pointer bump; nothing is
// allocated on the heap after init(). A region is rewritten only after
// Device::begin_frame() has waited for the frame that last used it.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#include "rendering/rhi/Device.h"

namespace engine {

class UniformRing {
public:
    struct Allocation {
        rhi::BufferHandle buffer;
        std::size_t offset = 0;
        void* cpu = nullptr;  // nullptr when the frame's region is full
        explicit operator bool() const { return cpu != nullptr; }
    };

    // `usage`: Uniform for uniform data; Storage | Indirect for GPU-driven draw data (structured
    // buffers and draw arguments the GPU may also write).
    bool init(rhi::Device& device, std::size_t bytes_per_frame, std::string_view debug_name = "Uniform ring",
              rhi::BufferUsage usage = rhi::BufferUsage::Uniform);
    void shutdown(rhi::Device& device);
    // Replaces the buffer with a larger one (contents are not kept); call begin_frame()
    // again afterwards. The old buffer is released by the device when the frames in flight
    // that read it have completed. Allocates GPU memory: scene load or logged growth only.
    bool resize(rhi::Device& device, std::size_t bytes_per_frame);

    // Call once per frame after Device::begin_frame().
    void begin_frame(std::uint32_t frame_index);

    Allocation allocate(std::size_t size);

    template <typename T>
    Allocation push(const T& value) {
        Allocation a = allocate(sizeof(T));
        if (a) std::memcpy(a.cpu, &value, sizeof(T));
        return a;
    }

    std::size_t used_bytes() const { return cursor_; }
    std::size_t capacity_per_frame() const { return region_size_; }
    std::size_t alignment() const { return alignment_; }

private:
    rhi::BufferHandle buffer_;
    std::uint8_t* base_ = nullptr;
    std::size_t region_size_ = 0;
    std::size_t region_offset_ = 0;
    std::size_t cursor_ = 0;
    std::size_t alignment_ = 256;
    bool overflow_logged_ = false;
    std::string_view debug_name_;
    rhi::BufferUsage usage_ = rhi::BufferUsage::Uniform;
};

}  // namespace engine
