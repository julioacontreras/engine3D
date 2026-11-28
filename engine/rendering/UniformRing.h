#pragma once

// Per-frame linear allocator for uniform data, on one persistently mapped Upload buffer
// split into one region per frame in flight. Allocation is a pointer bump; nothing is
// allocated on the heap after init(). A region is rewritten only after
// Device::begin_frame() has waited for the frame that last used it.

#include <cstddef>
#include <cstdint>
#include <cstring>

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

    bool init(rhi::Device& device, std::size_t bytes_per_frame);
    void shutdown(rhi::Device& device);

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

private:
    rhi::BufferHandle buffer_;
    std::uint8_t* base_ = nullptr;
    std::size_t region_size_ = 0;
    std::size_t region_offset_ = 0;
    std::size_t cursor_ = 0;
    std::size_t alignment_ = 256;
    bool overflow_logged_ = false;
};

}  // namespace engine
