// The Vulkan Memory Allocator's implementation (third_party/vma, MIT). Third-party code: this
// file is compiled without the engine's warning flags (engine/CMakeLists.txt). The loader is
// linked, so VMA calls the statically exported Vulkan functions.

#include <vulkan/vulkan.h>

#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 1
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 0
#include "vk_mem_alloc.h"
