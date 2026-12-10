// Vulkan backend: instance and device creation, resources, deferred destruction, load-time
// and background GPU work. Frames and the swapchain are in VulkanSwapchain.cpp, pipelines in
// VulkanPipelines.cpp, recording in VulkanCommandList.cpp, ray tracing in VulkanRayTracing.cpp.

#include "rendering/vulkan/VulkanDevice.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string_view>
#include <unordered_map>

#include "core/Log.h"
#include "core/Profiler.h"

namespace engine::rhi::vulkan {
namespace {

constexpr std::uint64_t kWaitTimeoutNs = 2'000'000'000;  // 2 s, then warn and keep waiting

// ---- Validation messages ----------------------------------------------------------------------
// Logged with a cap per message id (validation layers repeat the same message every draw), and
// counted; the device logs the totals when it is destroyed.
struct ValidationLog {
    std::mutex mutex;
    std::unordered_map<std::int32_t, std::uint32_t> seen;
    std::uint64_t errors = 0;
    std::uint64_t warnings = 0;
};
ValidationLog& validation_log() {
    static ValidationLog log;
    return log;
}

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                              VkDebugUtilsMessageTypeFlagsEXT /*types*/,
                                              const VkDebugUtilsMessengerCallbackDataEXT* data, void* /*user*/) {
    const bool error = (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0;
    const bool warning = (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0;
    if (!error && !warning) return VK_FALSE;
    ValidationLog& log = validation_log();
    std::uint32_t count = 0;
    {
        std::lock_guard lock(log.mutex);
        (error ? log.errors : log.warnings) += 1;
        count = ++log.seen[data->messageIdNumber];
    }
    constexpr std::uint32_t kMaxPerId = 3;
    if (count > kMaxPerId) return VK_FALSE;
    const char* suffix = count == kMaxPerId ? " (further occurrences not logged)" : "";
    if (error) {
        ENGINE_LOG_ERROR("Vulkan validation: {}{}", data->pMessage != nullptr ? data->pMessage : "", suffix);
    } else {
        ENGINE_LOG_WARN("Vulkan validation: {}{}", data->pMessage != nullptr ? data->pMessage : "", suffix);
    }
    return VK_FALSE;
}

bool has_extension(const std::vector<VkExtensionProperties>& list, const char* name) {
    return std::any_of(list.begin(), list.end(),
                       [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; });
}

VkBufferUsageFlags buffer_usage(BufferUsage usage, bool device_address) {
    // Every buffer gets every ordinary usage: Metal does not distinguish them, and code that
    // binds a buffer in a way its creator did not declare must not break the Vulkan backend.
    VkBufferUsageFlags flags = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (device_address) {
        flags |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (has_flag(usage, BufferUsage::AccelerationStructureInput)) {
            flags |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        }
    }
    return flags;
}

VkImageAspectFlags aspect_of(Format f) {
    return format_is_depth(f) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}

}  // namespace

// ---- Construction ------------------------------------------------------------------------------

VulkanDevice::VulkanDevice() : immediate_cmd_(*this), background_cmd_(*this), cmd_(*this) {}

VulkanDevice::~VulkanDevice() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        if (background_submitted_ > 0) poll_background();
        completed_frame_ = frame_number_;
        // Pools first (their objects go to the garbage list), then everything at once.
        if (VulkanTexture* slot = textures_.get(swapchain_texture_); slot != nullptr) *slot = VulkanTexture{};
        textures_.for_each([&](VulkanTexture& t) { defer_texture(t); });
        buffers_.for_each([&](VulkanBuffer& b) {
            vmaDestroyBuffer(allocator_, b.buffer, b.allocation);
        });
        samplers_.for_each([&](VulkanSampler& s) { vkDestroySampler(device_, s.sampler, nullptr); });
        pipelines_.for_each([&](VulkanPipeline& p) {
            vkDestroyPipeline(device_, p.pipeline, nullptr);
            defer_layout(p.layout);
        });
        compute_pipelines_.for_each([&](VulkanComputePipeline& p) {
            vkDestroyPipeline(device_, p.pipeline, nullptr);
            defer_layout(p.layout);
        });
        libraries_.for_each([&](VulkanShaderLibrary& l) { vkDestroyShaderModule(device_, l.module, nullptr); });
        acceleration_structures_.for_each([&](VulkanAccelerationStructure& a) {
            if (a.structure != VK_NULL_HANDLE && destroy_as != nullptr) destroy_as(device_, a.structure, nullptr);
            vmaDestroyBuffer(allocator_, a.buffer, a.allocation);
            vmaDestroyBuffer(allocator_, a.scratch, a.scratch_allocation);
            vmaDestroyBuffer(allocator_, a.instances, a.instances_allocation);
        });
        collect_garbage(true);
        heaps_.for_each([&](VulkanHeap& h) { vmaFreeMemory(allocator_, h.allocation); });
        destroy_offscreen_images();
        retire_swapchain();
        collect_garbage(true);
        for (DummyImage& d : dummies_) {
            if (d.view != VK_NULL_HANDLE) vkDestroyImageView(device_, d.view, nullptr);
            if (d.image != VK_NULL_HANDLE) vmaDestroyImage(allocator_, d.image, d.allocation);
        }
        if (dummy_buffer_.buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator_, dummy_buffer_.buffer, dummy_buffer_.allocation);
        }
        if (dummy_sampler_ != VK_NULL_HANDLE) vkDestroySampler(device_, dummy_sampler_, nullptr);
        for (FrameSlot& f : frames_) {
            if (f.pool != VK_NULL_HANDLE) vkDestroyCommandPool(device_, f.pool, nullptr);
            if (f.fence != VK_NULL_HANDLE) vkDestroyFence(device_, f.fence, nullptr);
            if (f.acquire != VK_NULL_HANDLE) vkDestroySemaphore(device_, f.acquire, nullptr);
            if (f.queries != VK_NULL_HANDLE) vkDestroyQueryPool(device_, f.queries, nullptr);
        }
        for (VkCommandPool p : background_pools_) {
            if (p != VK_NULL_HANDLE) vkDestroyCommandPool(device_, p, nullptr);
        }
        if (background_queries_ != VK_NULL_HANDLE) vkDestroyQueryPool(device_, background_queries_, nullptr);
        if (background_timeline_ != VK_NULL_HANDLE) vkDestroySemaphore(device_, background_timeline_, nullptr);
        if (immediate_pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, immediate_pool_, nullptr);
        if (immediate_fence_ != VK_NULL_HANDLE) vkDestroyFence(device_, immediate_fence_, nullptr);
        if (immediate_queries_ != VK_NULL_HANDLE) vkDestroyQueryPool(device_, immediate_queries_, nullptr);
        if (upload_pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, upload_pool_, nullptr);
        if (upload_fence_ != VK_NULL_HANDLE) vkDestroyFence(device_, upload_fence_, nullptr);
        if (probe_fence_ != VK_NULL_HANDLE) vkDestroyFence(device_, probe_fence_, nullptr);
        if (pipeline_cache_ != VK_NULL_HANDLE) vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
        if (allocator_ != VK_NULL_HANDLE) vmaDestroyAllocator(allocator_);
        vkDestroyDevice(device_, nullptr);
    }
    if (surface_ != VK_NULL_HANDLE) vkDestroySurfaceKHR(instance_, surface_, nullptr);
    if (messenger_ != VK_NULL_HANDLE) {
        auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        if (destroy != nullptr) destroy(instance_, messenger_, nullptr);
    }
    if (instance_ != VK_NULL_HANDLE) vkDestroyInstance(instance_, nullptr);
    if (validation_) {
        ValidationLog& log = validation_log();
        std::lock_guard lock(log.mutex);
        if (log.errors > 0 || log.warnings > 0) {
            ENGINE_LOG_WARN("Vulkan validation: {} errors, {} warnings in this run", log.errors, log.warnings);
        } else {
            ENGINE_LOG_INFO("Vulkan validation: no errors or warnings");
        }
    }
}

bool VulkanDevice::init(const DeviceDesc& desc) {
    shader_dir_ = desc.shader_dir;
    frames_in_flight_ = std::clamp<std::uint32_t>(desc.frames_in_flight, 1, kMaxFramesInFlight);
    if (!create_instance(desc.validation)) return false;
    if (!pick_physical_device()) return false;
    if (!create_logical_device()) return false;
    if (!create_allocator()) return false;
    if (!create_frame_objects()) return false;
    if (!create_dummies()) return false;
    VkPipelineCacheCreateInfo pc{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    vkCreatePipelineCache(device_, &pc, nullptr, &pipeline_cache_);
    swapchain_texture_ = textures_.insert(VulkanTexture{});
    pass_ms_.fill(-1.0);
    background_ms_.fill(-1.0);
    ENGINE_LOG_INFO("Vulkan device: {} (Vulkan {}.{}.{}, {} memory, {} frames in flight{}{}{})", device_name_,
                    VK_API_VERSION_MAJOR(api_version_), VK_API_VERSION_MINOR(api_version_),
                    VK_API_VERSION_PATCH(api_version_), unified_memory_ ? "unified" : "discrete", frames_in_flight_,
                    background_queue_ != queue_ ? ", background queue" : ", background work on the main queue",
                    ray_tracing_ ? ", ray queries" : ", no ray tracing", validation_ ? ", validation layers on" : "");
    return true;
}

bool VulkanDevice::create_instance(bool validation) {
    std::uint32_t count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> available(count);
    vkEnumerateInstanceExtensionProperties(nullptr, &count, available.data());

    std::vector<const char*> extensions;
    VkInstanceCreateFlags flags = 0;
    if (has_extension(available, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
    // Every window-system surface extension the loader offers: the window decides which one
    // its surface needs (platform/Window::create_vulkan_surface), after the device exists.
    for (const char* name : {"VK_KHR_surface", "VK_EXT_metal_surface", "VK_KHR_win32_surface", "VK_KHR_xlib_surface",
                             "VK_KHR_xcb_surface", "VK_KHR_wayland_surface"}) {
        if (has_extension(available, name)) extensions.push_back(name);
    }
    debug_labels_ = has_extension(available, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (debug_labels_) extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

    std::vector<const char*> layers;
    if (validation) {
        vkEnumerateInstanceLayerProperties(&count, nullptr);
        std::vector<VkLayerProperties> layer_list(count);
        vkEnumerateInstanceLayerProperties(&count, layer_list.data());
        const char* kValidation = "VK_LAYER_KHRONOS_validation";
        const bool found = std::any_of(layer_list.begin(), layer_list.end(), [&](const VkLayerProperties& l) {
            return std::strcmp(l.layerName, kValidation) == 0;
        });
        if (found && debug_labels_) {
            layers.push_back(kValidation);
            validation_ = true;
        } else {
            ENGINE_LOG_WARN("Vulkan: validation requested but VK_LAYER_KHRONOS_validation (or VK_EXT_debug_utils) "
                            "is not installed");
        }
    }

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "engine";
    app.pEngineName = "engine";
    app.apiVersion = VK_API_VERSION_1_3;

    VkDebugUtilsMessengerCreateInfoEXT messenger{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    messenger.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    messenger.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    messenger.pfnUserCallback = debug_callback;

    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pNext = validation_ ? &messenger : nullptr;
    ci.flags = flags;
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
    ci.ppEnabledExtensionNames = extensions.data();
    ci.enabledLayerCount = static_cast<std::uint32_t>(layers.size());
    ci.ppEnabledLayerNames = layers.data();
    const VkResult r = vkCreateInstance(&ci, nullptr, &instance_);
    if (r != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: instance creation failed ({}); is a Vulkan driver installed?", vk_result_name(r));
        return false;
    }
    if (validation_) {
        auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
        if (create != nullptr) create(instance_, &messenger, nullptr, &messenger_);
    }
    if (debug_labels_) {
        cmd_begin_label = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(
            vkGetInstanceProcAddr(instance_, "vkCmdBeginDebugUtilsLabelEXT"));
        cmd_end_label = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(
            vkGetInstanceProcAddr(instance_, "vkCmdEndDebugUtilsLabelEXT"));
        set_object_name = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
            vkGetInstanceProcAddr(instance_, "vkSetDebugUtilsObjectNameEXT"));
        debug_labels_ = cmd_begin_label != nullptr && cmd_end_label != nullptr;
    }
    return true;
}

bool VulkanDevice::pick_physical_device() {
    std::uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance_, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance_, &count, devices.data());
    int best_score = -1;
    for (VkPhysicalDevice d : devices) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d, &p);
        std::uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(d, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(d, nullptr, &n, exts.data());
        if (p.apiVersion < VK_API_VERSION_1_3 || !has_extension(exts, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
            ENGINE_LOG_INFO("Vulkan: skipping {} (needs Vulkan 1.3 and VK_KHR_push_descriptor)", p.deviceName);
            continue;
        }
        int score = 1;
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 3;
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 2;
        if (score > best_score) {
            best_score = score;
            physical_ = d;
        }
    }
    if (physical_ == VK_NULL_HANDLE) {
        ENGINE_LOG_ERROR("Vulkan: no GPU with Vulkan 1.3 and VK_KHR_push_descriptor");
        return false;
    }
    vkGetPhysicalDeviceProperties(physical_, &properties_);
    vkGetPhysicalDeviceFeatures(physical_, &features_);
    device_name_ = properties_.deviceName;
    api_version_ = properties_.apiVersion;
    unified_memory_ = properties_.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    max_uniform_range_ = properties_.limits.maxUniformBufferRange;
    timestamp_period_ns_ = properties_.limits.timestampPeriod;
    return true;
}

bool VulkanDevice::create_logical_device() {
    std::uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(physical_, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    vkEnumerateDeviceExtensionProperties(physical_, nullptr, &n, exts.data());

    // Queues: the main queue is the first graphics + compute family. Background work goes to a
    // second queue of that family, else to another graphics + compute family (resources are then
    // created with concurrent sharing between the two), else to the main queue.
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &n, nullptr);
    std::vector<VkQueueFamilyProperties> families(n);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &n, families.data());
    constexpr VkQueueFlags kNeeded = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    bool found = false;
    for (std::uint32_t i = 0; i < n && !found; ++i) {
        if ((families[i].queueFlags & kNeeded) == kNeeded) {
            queue_family_ = i;
            found = true;
        }
    }
    if (!found) {
        ENGINE_LOG_ERROR("Vulkan: no graphics + compute queue family");
        return false;
    }
    timestamps_ = families[queue_family_].timestampValidBits > 0 && properties_.limits.timestampComputeAndGraphics;
    std::uint32_t background_index = 0;
    bool separate_background = false;
    background_family_ = queue_family_;
    if (families[queue_family_].queueCount >= 2) {
        background_index = 1;
        separate_background = true;
    } else {
        for (std::uint32_t i = 0; i < n; ++i) {
            if (i != queue_family_ && (families[i].queueFlags & kNeeded) == kNeeded &&
                families[i].timestampValidBits > 0) {
                background_family_ = i;
                separate_background = true;
                concurrent_sharing_ = true;
                break;
            }
        }
    }
    const float priorities[2] = {1.0f, 0.5f};
    std::array<VkDeviceQueueCreateInfo, 2> queues{};
    std::uint32_t queue_count = 1;
    queues[0] = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queues[0].queueFamilyIndex = queue_family_;
    queues[0].queueCount = separate_background && background_family_ == queue_family_ ? 2 : 1;
    queues[0].pQueuePriorities = priorities;
    if (concurrent_sharing_) {
        queues[1] = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queues[1].queueFamilyIndex = background_family_;
        queues[1].queueCount = 1;
        queues[1].pQueuePriorities = &priorities[1];
        queue_count = 2;
    }

    std::vector<const char*> enabled;
    enabled.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    swapchain_extension_ = has_extension(exts, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (swapchain_extension_) enabled.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    portability_subset_ = has_extension(exts, "VK_KHR_portability_subset");
    if (portability_subset_) enabled.push_back("VK_KHR_portability_subset");
    memory_budget_ = has_extension(exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    if (memory_budget_) enabled.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    const bool rt_extensions = has_extension(exts, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
                               has_extension(exts, VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
                               has_extension(exts, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);

    // Features: everything the device supports, except robustness (a cost the engine does not
    // need) and the ones of extensions not enabled.
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR fas{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR frq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
#if defined(VK_ENABLE_BETA_EXTENSIONS)
    VkPhysicalDevicePortabilitySubsetFeaturesKHR fport{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PORTABILITY_SUBSET_FEATURES_KHR};
#endif
    f2.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &f13;
    void** tail = &f13.pNext;
    if (rt_extensions) {
        *tail = &fas;
        fas.pNext = &frq;
        tail = &frq.pNext;
    }
#if defined(VK_ENABLE_BETA_EXTENSIONS)
    if (portability_subset_) {
        *tail = &fport;
        tail = &fport.pNext;
    }
#endif
    vkGetPhysicalDeviceFeatures2(physical_, &f2);
    if (!f13.dynamicRendering || !f13.synchronization2 || !f12.timelineSemaphore) {
        ENGINE_LOG_ERROR("Vulkan: {} lacks dynamic rendering, synchronization2 or timeline semaphores", device_name_);
        return false;
    }
    // CPU implementations (Mesa's llvmpipe in CI) execute shaders as native code, where an
    // out-of-bounds access is a segfault instead of the harmless read of a GPU (or Metal); keep
    // robustness there. GPUs run without it.
    if (properties_.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
        f2.features.robustBufferAccess = VK_FALSE;
        f13.robustImageAccess = VK_FALSE;
    }
    features_ = f2.features;
    // CPU implementations: Mesa's llvmpipe exposes ray queries, but the probe passes crash inside
    // its JIT code (2026-12-10, Mesa 25 on Ubuntu 24.04; cause not found: see README "Vulkan
    // backend"). Ray tracing stays off there unless ENGINE_VULKAN_RAY_TRACING=1.
    bool allow_rt = properties_.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU;
    if (const char* v = std::getenv("ENGINE_VULKAN_RAY_TRACING"); v != nullptr && v[0] != '\0') {
        allow_rt = v[0] != '0';
    }
    if (rt_extensions && !allow_rt) {
        ENGINE_LOG_INFO("Vulkan: {} supports ray queries; not used ({}ENGINE_VULKAN_RAY_TRACING=1 enables them)",
                        device_name_,
                        properties_.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ? "CPU implementation; " : "");
    }
    if (allow_rt && rt_extensions && fas.accelerationStructure && frq.rayQuery && f12.bufferDeviceAddress) {
        ray_tracing_ = true;
        enabled.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        enabled.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        enabled.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        fas.accelerationStructureCaptureReplay = VK_FALSE;
        fas.accelerationStructureIndirectBuild = VK_FALSE;
        fas.accelerationStructureHostCommands = VK_FALSE;
    } else if (rt_extensions) {
        // Unlink the ray tracing feature structs: their extensions are not enabled.
        f13.pNext = frq.pNext;
    }
    f12.bufferDeviceAddressCaptureReplay = VK_FALSE;
    f12.bufferDeviceAddressMultiDevice = VK_FALSE;

    VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    ci.pNext = &f2;
    ci.queueCreateInfoCount = queue_count;
    ci.pQueueCreateInfos = queues.data();
    ci.enabledExtensionCount = static_cast<std::uint32_t>(enabled.size());
    ci.ppEnabledExtensionNames = enabled.data();
    const VkResult r = vkCreateDevice(physical_, &ci, nullptr, &device_);
    if (r != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: device creation failed ({})", vk_result_name(r));
        return false;
    }
    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);
    if (separate_background) {
        vkGetDeviceQueue(device_, background_family_, background_family_ == queue_family_ ? background_index : 0,
                         &background_queue_);
    } else {
        background_queue_ = queue_;
    }

    cmd_push_descriptor_set =
        reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(vkGetDeviceProcAddr(device_, "vkCmdPushDescriptorSetKHR"));
    if (cmd_push_descriptor_set == nullptr) {
        ENGINE_LOG_ERROR("Vulkan: vkCmdPushDescriptorSetKHR not available");
        return false;
    }
    if (ray_tracing_) {
        get_as_build_sizes = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
            vkGetDeviceProcAddr(device_, "vkGetAccelerationStructureBuildSizesKHR"));
        create_as = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
            vkGetDeviceProcAddr(device_, "vkCreateAccelerationStructureKHR"));
        destroy_as = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
            vkGetDeviceProcAddr(device_, "vkDestroyAccelerationStructureKHR"));
        cmd_build_as = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
            vkGetDeviceProcAddr(device_, "vkCmdBuildAccelerationStructuresKHR"));
        get_as_address = reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
            vkGetDeviceProcAddr(device_, "vkGetAccelerationStructureDeviceAddressKHR"));
        ray_tracing_ = get_as_build_sizes && create_as && destroy_as && cmd_build_as && get_as_address;
    }
    return true;
}

bool VulkanDevice::create_allocator() {
    VmaAllocatorCreateInfo ci{};
    ci.physicalDevice = physical_;
    ci.device = device_;
    ci.instance = instance_;
    ci.vulkanApiVersion = VK_API_VERSION_1_3;
    if (memory_budget_) ci.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
    if (ray_tracing_) ci.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    if (vmaCreateAllocator(&ci, &allocator_) != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: memory allocator creation failed");
        return false;
    }
    return true;
}

bool VulkanDevice::create_frame_objects() {
    auto make_pool = [&](std::uint32_t family, VkCommandPoolCreateFlags flags, VkCommandPool& pool,
                         VkCommandBuffer& cb) {
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.flags = flags;
        pi.queueFamilyIndex = family;
        if (vkCreateCommandPool(device_, &pi, nullptr, &pool) != VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        return vkAllocateCommandBuffers(device_, &ai, &cb) == VK_SUCCESS;
    };
    auto make_fence = [&](VkFence& fence, bool signaled) {
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (signaled) fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        return vkCreateFence(device_, &fi, nullptr, &fence) == VK_SUCCESS;
    };
    auto make_queries = [&](std::uint32_t count, VkQueryPool& pool) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = count;
        return vkCreateQueryPool(device_, &qi, nullptr, &pool) == VK_SUCCESS;
    };
    for (std::uint32_t i = 0; i < frames_in_flight_; ++i) {
        FrameSlot& f = frames_[i];
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (!make_pool(queue_family_, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, f.pool, f.cb) ||
            !make_fence(f.fence, false) || vkCreateSemaphore(device_, &si, nullptr, &f.acquire) != VK_SUCCESS ||
            (timestamps_ && !make_queries(kMaxTimedPasses * 2 + 2, f.queries))) {
            ENGINE_LOG_ERROR("Vulkan: frame objects could not be created");
            return false;
        }
    }
    if (!make_pool(queue_family_, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, immediate_pool_, immediate_cb_) ||
        !make_fence(immediate_fence_, false) || (timestamps_ && !make_queries(2, immediate_queries_)) ||
        !make_pool(queue_family_, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, upload_pool_, upload_cb_) ||
        !make_fence(upload_fence_, false) || !make_fence(probe_fence_, false)) {
        ENGINE_LOG_ERROR("Vulkan: command pools could not be created");
        return false;
    }
    for (std::uint64_t i = 0; i < kBackgroundSlots; ++i) {
        if (!make_pool(background_family_, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, background_pools_[i],
                       background_cbs_[i])) {
            ENGINE_LOG_ERROR("Vulkan: background command pools could not be created");
            return false;
        }
    }
    if (timestamps_ && !make_queries(static_cast<std::uint32_t>(kBackgroundSlots * 2), background_queries_)) {
        return false;
    }
    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type.initialValue = 0;
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    si.pNext = &type;
    if (vkCreateSemaphore(device_, &si, nullptr, &background_timeline_) != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: timeline semaphore creation failed");
        return false;
    }
    return true;
}

void VulkanDevice::name_object(VkObjectType type, std::uint64_t handle, std::string_view name) {
    if (set_object_name == nullptr || name.empty() || handle == 0) return;
    char buffer[128];
    const std::size_t n = std::min(name.size(), sizeof(buffer) - 1);
    std::memcpy(buffer, name.data(), n);
    buffer[n] = '\0';
    VkDebugUtilsObjectNameInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
    info.objectType = type;
    info.objectHandle = handle;
    info.pObjectName = buffer;
    set_object_name(device_, &info);
}

std::uint32_t VulkanDevice::sharing_families(std::array<std::uint32_t, 2>& out) const {
    out = {queue_family_, background_family_};
    return concurrent_sharing_ ? 2u : 0u;
}

// ---- Dummies ------------------------------------------------------------------------------------

bool VulkanDevice::create_dummies() {
    if (!create_vk_buffer(65536, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          MemoryType::GpuOnly, dummy_buffer_, "Dummy buffer")) {
        return false;
    }
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.maxLod = VK_LOD_CLAMP_NONE;
    if (vkCreateSampler(device_, &si, nullptr, &dummy_sampler_) != VK_SUCCESS) return false;

    struct Spec {
        VkImageType type;
        VkImageViewType view;
        std::uint32_t layers;
        VkFormat format;
        bool storage;
    };
    const std::array<Spec, 9> specs = {{
        {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, 1, VK_FORMAT_R8G8B8A8_UNORM, false},
        {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, VK_FORMAT_R8G8B8A8_UNORM, false},
        {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE, 6, VK_FORMAT_R8G8B8A8_UNORM, false},
        {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 6, VK_FORMAT_R8G8B8A8_UNORM, false},
        {VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D, 1, VK_FORMAT_R8G8B8A8_UNORM, false},
        {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, 1, VK_FORMAT_R32_UINT, false},
        {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, 1, VK_FORMAT_R16G16B16A16_SFLOAT, true},
        {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, VK_FORMAT_R16G16B16A16_SFLOAT, true},
        {VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D, 1, VK_FORMAT_R16G16B16A16_SFLOAT, true},
    }};
    VkCommandBuffer cb = begin_upload();
    if (cb == VK_NULL_HANDLE) return false;
    vkCmdFillBuffer(cb, dummy_buffer_.buffer, 0, VK_WHOLE_SIZE, 0);
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const Spec& s = specs[i];
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.flags = s.layers == 6 ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
        ii.imageType = s.type;
        ii.format = s.format;
        ii.extent = {1, 1, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = s.layers;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   (s.storage ? VK_IMAGE_USAGE_STORAGE_BIT : 0);
        VmaAllocationCreateInfo ai{};
        ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        DummyImage& d = dummies_[i];
        if (vmaCreateImage(allocator_, &ii, &ai, &d.image, &d.allocation, nullptr) != VK_SUCCESS) {
            ENGINE_LOG_ERROR("Vulkan: dummy image creation failed");
            return false;
        }
        d.view = create_view(d.image, s.format, VK_IMAGE_ASPECT_COLOR_BIT, s.view, 0, 1, 0, s.layers);
        const VkImageLayout final_layout = s.storage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = d.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, s.layers};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cb, &dep);
        if (s.format == VK_FORMAT_R32_UINT) {
            VkClearColorValue c{};
            vkCmdClearColorImage(cb, d.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &c, 1, &b.subresourceRange);
        } else {
            VkClearColorValue c{{0.0f, 0.0f, 0.0f, 0.0f}};
            vkCmdClearColorImage(cb, d.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &c, 1, &b.subresourceRange);
        }
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = final_layout;
        vkCmdPipelineBarrier2(cb, &dep);
    }
    return end_upload();
}

VkDescriptorImageInfo VulkanDevice::dummy_image(const spirv::Binding& b) const {
    std::size_t index = 0;
    if (b.kind == spirv::DescriptorKind::StorageImage) {
        index = b.dim == spirv::ImageDim::Dim3D ? 8 : b.arrayed ? 7 : 6;
        return {VK_NULL_HANDLE, dummies_[index].view, VK_IMAGE_LAYOUT_GENERAL};
    }
    switch (b.dim) {
        case spirv::ImageDim::Cube: index = b.arrayed ? 3 : 2; break;
        case spirv::ImageDim::Dim3D: index = 4; break;
        default: index = b.arrayed ? 1 : (b.scalar == spirv::ScalarKind::Float ? 0 : 5); break;
    }
    return {VK_NULL_HANDLE, dummies_[index].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
}

// ---- Buffers ------------------------------------------------------------------------------------

bool VulkanDevice::create_vk_buffer(VkDeviceSize size, VkBufferUsageFlags usage, MemoryType memory, VulkanBuffer& out,
                                    std::string_view name) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    std::array<std::uint32_t, 2> families{};
    if (const std::uint32_t n = sharing_families(families); n > 0) {
        bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bi.queueFamilyIndexCount = n;
        bi.pQueueFamilyIndices = families.data();
    }
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    switch (memory) {
        case MemoryType::GpuOnly: ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE; break;
        case MemoryType::Upload:
            ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            break;
        case MemoryType::Readback:
            ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            break;
    }
    VmaAllocationInfo info{};
    const VkResult r = vmaCreateBuffer(allocator_, &bi, &ai, &out.buffer, &out.allocation, &info);
    if (r != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: buffer '{}' ({} bytes) creation failed ({})", name, size, vk_result_name(r));
        return false;
    }
    out.memory = memory;
    out.size = size;
    out.mapped = info.pMappedData;
    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0) {
        VkBufferDeviceAddressInfo a{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        a.buffer = out.buffer;
        out.address = vkGetBufferDeviceAddress(device_, &a);
    }
    name_object(VK_OBJECT_TYPE_BUFFER, handle_bits(out.buffer), name);
    return true;
}

BufferHandle VulkanDevice::create_buffer(const BufferDesc& desc, const void* initial_data) {
    if (desc.size == 0) {
        ENGINE_LOG_ERROR("Vulkan: buffer '{}' has size 0", desc.debug_name);
        return {};
    }
    VulkanBuffer b;
    if (!create_vk_buffer(desc.size, buffer_usage(desc.usage, ray_tracing_), desc.memory, b, desc.debug_name)) {
        return {};
    }
    if (initial_data != nullptr) {
        if (b.mapped != nullptr) {
            std::memcpy(b.mapped, initial_data, desc.size);
        } else {
            VulkanBuffer staging;
            if (!create_vk_buffer(desc.size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryType::Upload, staging,
                                  "Staging")) {
                vmaDestroyBuffer(allocator_, b.buffer, b.allocation);
                return {};
            }
            std::memcpy(staging.mapped, initial_data, desc.size);
            bool ok = false;
            if (VkCommandBuffer cb = begin_upload(); cb != VK_NULL_HANDLE) {
                const VkBufferCopy region{0, 0, desc.size};
                vkCmdCopyBuffer(cb, staging.buffer, b.buffer, 1, &region);
                ok = end_upload();
            }
            vmaDestroyBuffer(allocator_, staging.buffer, staging.allocation);
            if (!ok) {
                ENGINE_LOG_ERROR("Vulkan: upload to buffer '{}' failed", desc.debug_name);
                vmaDestroyBuffer(allocator_, b.buffer, b.allocation);
                return {};
            }
        }
    }
    return buffers_.insert(b);
}

void* VulkanDevice::mapped_data(BufferHandle h) {
    VulkanBuffer* b = buffers_.get(h);
    return b != nullptr ? b->mapped : nullptr;
}

void VulkanDevice::destroy(BufferHandle h) {
    VulkanBuffer dead;
    if (!buffers_.remove(h, dead)) return;
    defer(Garbage::Kind::Buffer, handle_bits(dead.buffer), dead.allocation);
}

// ---- Textures -----------------------------------------------------------------------------------

bool VulkanDevice::image_create_info(const TextureDesc& desc, VkImageCreateInfo& ii) const {
    const VkFormat format = to_vk(desc.format);
    if (format == VK_FORMAT_UNDEFINED || desc.width == 0 || desc.height == 0 || desc.depth == 0 ||
        desc.mip_levels == 0 || desc.array_layers == 0) {
        ENGINE_LOG_ERROR("Vulkan: texture '{}' has an invalid description", desc.debug_name);
        return false;
    }
    const bool cube = desc.type == TextureType::TextureCube || desc.type == TextureType::TextureCubeArray;
    if (cube && (desc.array_layers % 6 != 0 || desc.width != desc.height)) {
        ENGINE_LOG_ERROR("Vulkan: cube texture '{}' needs square faces and 6 layers", desc.debug_name);
        return false;
    }
    const bool single_layer = desc.type == TextureType::Texture2D || desc.type == TextureType::Texture3D;
    if ((single_layer && desc.array_layers != 1) || (desc.type != TextureType::Texture3D && desc.depth != 1)) {
        ENGINE_LOG_ERROR("Vulkan: texture '{}' has an invalid layer count or depth", desc.debug_name);
        return false;
    }
    if (!supports_format(desc.format)) {
        ENGINE_LOG_ERROR("Vulkan: texture '{}': format {} is not supported on this GPU", desc.debug_name,
                         format_name(desc.format));
        return false;
    }
    ii = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    ii.imageType = desc.type == TextureType::Texture3D ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {desc.width, desc.height, desc.type == TextureType::Texture3D ? desc.depth : 1};
    ii.mipLevels = desc.mip_levels;
    ii.arrayLayers = desc.array_layers;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    VkImageUsageFlags usage = 0;
    if (has_flag(desc.usage, TextureUsage::Sampled)) usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (has_flag(desc.usage, TextureUsage::Storage)) usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (has_flag(desc.usage, TextureUsage::RenderTarget)) usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (has_flag(desc.usage, TextureUsage::DepthStencil)) usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (has_flag(desc.usage, TextureUsage::Transient)) {
        usage |= VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
    } else {
        // Copies, mip generation and readback. Sampling is allowed too: Metal's ShaderRead is
        // implied by most usages and costs nothing to declare.
        usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    }
    if ((usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0 && format_is_srgb(desc.format)) {
        ENGINE_LOG_ERROR("Vulkan: texture '{}': sRGB formats cannot be storage textures", desc.debug_name);
        return false;
    }
    ii.usage = usage;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    return true;
}

VkImageView VulkanDevice::create_view(VkImage image, VkFormat format, VkImageAspectFlags aspect, VkImageViewType type,
                                      std::uint32_t base_mip, std::uint32_t mips, std::uint32_t base_layer,
                                      std::uint32_t layers) {
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = image;
    vi.viewType = type;
    vi.format = format;
    vi.subresourceRange = {aspect, base_mip, mips, base_layer, layers};
    VkImageView view = VK_NULL_HANDLE;
    if (vkCreateImageView(device_, &vi, nullptr, &view) != VK_SUCCESS) return VK_NULL_HANDLE;
    return view;
}

MemoryRequirements VulkanDevice::texture_memory_requirements(const TextureDesc& desc) const {
    VkImageCreateInfo ii;
    if (!image_create_info(desc, ii)) return {};
    std::array<std::uint32_t, 2> families{};
    if (const std::uint32_t n = sharing_families(families); n > 0) {
        ii.sharingMode = VK_SHARING_MODE_CONCURRENT;
        ii.queueFamilyIndexCount = n;
        ii.pQueueFamilyIndices = families.data();
    }
    VkDeviceImageMemoryRequirements info{VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS};
    info.pCreateInfo = &ii;
    VkMemoryRequirements2 req{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    vkGetDeviceImageMemoryRequirements(device_, &info, &req);
    return {req.memoryRequirements.size, std::max<std::uint64_t>(req.memoryRequirements.alignment, 1)};
}

HeapHandle VulkanDevice::create_heap(const HeapDesc& desc) {
    if (desc.size == 0) {
        ENGINE_LOG_ERROR("Vulkan: heap '{}' has size 0", desc.debug_name);
        return {};
    }
    // Memory types any optimal-tiling render target can live in: the intersection over a
    // color target, a storage target and a depth target (the render graph's transients).
    std::uint32_t type_bits = ~0u;
    for (Format f : {Format::RGBA16Float, Format::RG16Float, Format::D32Float}) {
        TextureDesc d;
        d.width = d.height = 256;
        d.format = f;
        d.usage = format_is_depth(f) ? TextureUsage::DepthStencil | TextureUsage::Sampled
                                     : TextureUsage::RenderTarget | TextureUsage::Sampled | TextureUsage::Storage;
        VkImageCreateInfo ii;
        if (!image_create_info(d, ii)) continue;
        VkDeviceImageMemoryRequirements info{VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS};
        info.pCreateInfo = &ii;
        VkMemoryRequirements2 req{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
        vkGetDeviceImageMemoryRequirements(device_, &info, &req);
        type_bits &= req.memoryRequirements.memoryTypeBits;
    }
    VkMemoryRequirements req{};
    req.size = desc.size;
    req.alignment = 65536;
    req.memoryTypeBits = type_bits;
    VmaAllocationCreateInfo ai{};
    ai.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    ai.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VulkanHeap heap;
    const VkResult r = vmaAllocateMemory(allocator_, &req, &ai, &heap.allocation, nullptr);
    if (r != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: heap '{}' ({} bytes) allocation failed ({})", desc.debug_name, desc.size,
                         vk_result_name(r));
        return {};
    }
    heap.size = desc.size;
    heap.memory_type_bits = type_bits;
    return heaps_.insert(heap);
}

void VulkanDevice::destroy(HeapHandle h) {
    VulkanHeap dead;
    if (!heaps_.remove(h, dead)) return;
    defer(Garbage::Kind::Allocation, 0, dead.allocation);
}

TextureHandle VulkanDevice::create_texture(const TextureDesc& desc, std::span<const TextureMipData> initial_data) {
    if (initial_data.size() > desc.mip_levels) {
        ENGINE_LOG_ERROR("Vulkan: texture '{}': more initial mips than mip levels", desc.debug_name);
        return {};
    }
    VkImageCreateInfo ii;
    if (!image_create_info(desc, ii)) return {};
    std::array<std::uint32_t, 2> families{};
    if (const std::uint32_t n = sharing_families(families); n > 0) {
        ii.sharingMode = VK_SHARING_MODE_CONCURRENT;
        ii.queueFamilyIndexCount = n;
        ii.pQueueFamilyIndices = families.data();
    }
    auto state = std::make_shared<ImageState>();
    state->format = ii.format;
    state->aspect = aspect_of(desc.format);
    state->mips = desc.mip_levels;
    state->layers = desc.array_layers;
    state->layouts.assign(std::size_t{state->mips} * state->layers, VK_IMAGE_LAYOUT_UNDEFINED);

    bool placed = false;
    if (desc.heap.valid()) {
        const VulkanHeap* heap = heaps_.get(desc.heap);
        if (heap == nullptr || !initial_data.empty() || has_flag(desc.usage, TextureUsage::Transient)) {
            ENGINE_LOG_ERROR("Vulkan: placed texture '{}': invalid heap, initial data or transient usage",
                             desc.debug_name);
            return {};
        }
        if (vkCreateImage(device_, &ii, nullptr, &state->image) != VK_SUCCESS) {
            ENGINE_LOG_ERROR("Vulkan: placed texture '{}' creation failed", desc.debug_name);
            return {};
        }
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(device_, state->image, &req);
        if ((req.memoryTypeBits & heap->memory_type_bits) != 0 && desc.heap_offset % req.alignment == 0 &&
            desc.heap_offset + req.size <= heap->size &&
            vmaBindImageMemory2(allocator_, heap->allocation, desc.heap_offset, state->image, nullptr) == VK_SUCCESS) {
            placed = true;
        } else {
            ENGINE_LOG_WARN("Vulkan: placed texture '{}' does not fit its heap; giving it its own memory",
                            desc.debug_name);
            vkDestroyImage(device_, state->image, nullptr);
            state->image = VK_NULL_HANDLE;
        }
    }
    if (!placed) {
        VmaAllocationCreateInfo ai{};
        ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (has_flag(desc.usage, TextureUsage::RenderTarget) || has_flag(desc.usage, TextureUsage::DepthStencil)) {
            ai.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;  // large, long-lived targets
        }
        VkResult r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        if (has_flag(desc.usage, TextureUsage::Transient)) {
            VmaAllocationCreateInfo lazy = ai;
            lazy.usage = VMA_MEMORY_USAGE_GPU_LAZILY_ALLOCATED;
            r = vmaCreateImage(allocator_, &ii, &lazy, &state->image, &state->allocation, nullptr);
        }
        if (r != VK_SUCCESS) r = vmaCreateImage(allocator_, &ii, &ai, &state->image, &state->allocation, nullptr);
        if (r != VK_SUCCESS) {
            ENGINE_LOG_ERROR("Vulkan: texture '{}' ({}x{}x{} {}) creation failed ({})", desc.debug_name, desc.width,
                             desc.height, desc.depth, format_name(desc.format), vk_result_name(r));
            return {};
        }
    }
    name_object(VK_OBJECT_TYPE_IMAGE, handle_bits(state->image), desc.debug_name);

    VulkanTexture t;
    t.image = state;
    t.desc = desc;
    t.desc.debug_name = {};
    t.desc.heap = {};
    t.mip_count = desc.mip_levels;
    t.layer_count = desc.array_layers;
    t.view = create_view(state->image, state->format, state->aspect, to_vk_view(desc.type, desc.array_layers), 0,
                         desc.mip_levels, 0, desc.array_layers);
    t.single_view = t.view;
    if (desc.mip_levels > 1) {
        t.single_view = create_view(state->image, state->format, state->aspect,
                                    to_vk_view(desc.type, desc.array_layers), 0, 1, 0, desc.array_layers);
    }
    if (t.view == VK_NULL_HANDLE || t.single_view == VK_NULL_HANDLE) {
        ENGINE_LOG_ERROR("Vulkan: texture '{}': view creation failed", desc.debug_name);
        defer_texture(t);
        return {};
    }
    if (!initial_data.empty() && !upload_texture(t, initial_data)) {
        ENGINE_LOG_ERROR("Vulkan: upload to texture '{}' failed", desc.debug_name);
        defer_texture(t);
        return {};
    }
    // Placed (aliased) and transient textures are always written first (with a discard barrier).
    if (initial_data.empty() && !placed && !has_flag(desc.usage, TextureUsage::Transient)) {
        const bool depth = (state->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
        VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        if (depth) {
            layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        } else if (!has_flag(desc.usage, TextureUsage::Sampled)) {
            layout = has_flag(desc.usage, TextureUsage::Storage) ? VK_IMAGE_LAYOUT_GENERAL
                                                                 : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        queue_initial_layout(state, layout);
    }
    return textures_.insert(std::move(t));
}

void VulkanDevice::queue_initial_layout(const std::shared_ptr<ImageState>& image, VkImageLayout layout) {
    std::lock_guard lock(initial_layout_mutex_);
    initial_layouts_.emplace_back(image, layout);
    initial_layouts_pending_.store(true, std::memory_order_release);
}

void VulkanDevice::flush_initial_layouts(VulkanCommandList& cmd) {
    if (!initial_layouts_pending_.load(std::memory_order_acquire)) return;
    std::vector<std::pair<std::weak_ptr<ImageState>, VkImageLayout>> pending;
    {
        std::lock_guard lock(initial_layout_mutex_);
        pending.swap(initial_layouts_);
        initial_layouts_pending_.store(false, std::memory_order_release);
    }
    for (auto& [weak, layout] : pending) {
        const std::shared_ptr<ImageState> image = weak.lock();
        if (!image || image->layout(0, 0) != VK_IMAGE_LAYOUT_UNDEFINED) continue;  // gone, or already written
        cmd.transition(*image, 0, image->mips, 0, image->layers, layout, true);
    }
}

bool VulkanDevice::upload_texture(VulkanTexture& t, std::span<const TextureMipData> mips) {
    const TextureDesc& desc = t.desc;
    const FormatBlock block = format_block(desc.format);
    std::size_t total = 0;
    for (std::size_t m = 0; m < mips.size(); ++m) {
        const std::uint32_t w = std::max(1u, desc.width >> m), h = std::max(1u, desc.height >> m);
        total += (texture_level_bytes(desc.format, w, h) + 255) / 256 * 256;
    }
    VulkanBuffer staging;
    if (!create_vk_buffer(total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryType::Upload, staging, "Texture staging")) {
        return false;
    }
    auto* base = static_cast<std::uint8_t*>(staging.mapped);
    VkCommandBuffer cb = begin_upload();
    if (cb == VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator_, staging.buffer, staging.allocation);
        return false;
    }
    VulkanCommandList recorder(*this);
    recorder.begin(cb, VK_NULL_HANDLE, 0);
    recorder.transition(*t.image, 0, t.image->mips, 0, t.image->layers, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true);
    std::size_t offset = 0;
    for (std::size_t m = 0; m < mips.size(); ++m) {
        const std::uint32_t w = std::max(1u, desc.width >> m), h = std::max(1u, desc.height >> m);
        const std::size_t rows = (h + block.height - 1) / block.height;
        const std::size_t row = (std::size_t{w} + block.width - 1) / block.width * block.bytes;
        const std::size_t src_pitch = mips[m].row_pitch != 0 ? mips[m].row_pitch : row;
        const auto* src = static_cast<const std::uint8_t*>(mips[m].data);
        for (std::size_t y = 0; y < rows; ++y) std::memcpy(base + offset + y * row, src + y * src_pitch, row);
        VkBufferImageCopy region{};
        region.bufferOffset = offset;
        region.imageSubresource = {t.image->aspect, static_cast<std::uint32_t>(m), 0, 1};
        region.imageExtent = {w, h, 1};
        vkCmdCopyBufferToImage(cb, staging.buffer, t.image->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        offset += (row * rows + 255) / 256 * 256;
    }
    const VkImageLayout final_layout = has_flag(desc.usage, TextureUsage::Storage) && !has_flag(desc.usage, TextureUsage::Sampled)
                                           ? VK_IMAGE_LAYOUT_GENERAL
                                           : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    // Mips without data stay in the copy layout until the caller generates or writes them.
    const std::uint32_t filled = static_cast<std::uint32_t>(mips.size());
    if (filled == t.image->mips) {
        recorder.transition(*t.image, 0, t.image->mips, 0, t.image->layers, final_layout, false);
    }
    const bool ok = end_upload();
    vmaDestroyBuffer(allocator_, staging.buffer, staging.allocation);
    return ok;
}

TextureHandle VulkanDevice::create_texture_view(const TextureViewDesc& desc) {
    const VulkanTexture* parent = textures_.get(desc.texture);
    if (parent == nullptr || !parent->image) {
        ENGINE_LOG_ERROR("Vulkan: texture view '{}' of an invalid texture", desc.debug_name);
        return {};
    }
    if (desc.mip_count == 0 || desc.layer_count == 0 || desc.base_mip + desc.mip_count > parent->mip_count ||
        desc.base_layer + desc.layer_count > parent->layer_count) {
        ENGINE_LOG_ERROR("Vulkan: texture view '{}' is out of range", desc.debug_name);
        return {};
    }
    VulkanTexture t;
    t.image = parent->image;
    t.is_view = true;
    t.base_mip = parent->base_mip + desc.base_mip;
    t.mip_count = desc.mip_count;
    t.base_layer = parent->base_layer + desc.base_layer;
    t.layer_count = desc.layer_count;
    t.desc = parent->desc;
    t.desc.width = std::max(1u, parent->desc.width >> desc.base_mip);
    t.desc.height = std::max(1u, parent->desc.height >> desc.base_mip);
    if (t.desc.type == TextureType::Texture3D) t.desc.depth = std::max(1u, parent->desc.depth >> desc.base_mip);
    t.desc.mip_levels = desc.mip_count;
    t.desc.array_layers = desc.layer_count;
    t.desc.type = desc.type;
    const ImageState& img = *t.image;
    const VkImageViewType type = to_vk_view(desc.type, desc.layer_count);
    t.view = create_view(img.image, img.format, img.aspect, type, t.base_mip, t.mip_count, t.base_layer, t.layer_count);
    t.single_view = t.view;
    if (t.mip_count > 1) {
        t.single_view = create_view(img.image, img.format, img.aspect, type, t.base_mip, 1, t.base_layer, t.layer_count);
    }
    if (t.view == VK_NULL_HANDLE || t.single_view == VK_NULL_HANDLE) {
        ENGINE_LOG_ERROR("Vulkan: texture view '{}' creation failed", desc.debug_name);
        defer_texture(t);
        return {};
    }
    name_object(VK_OBJECT_TYPE_IMAGE_VIEW, handle_bits(t.view), desc.debug_name);
    return textures_.insert(std::move(t));
}

void VulkanDevice::destroy(TextureHandle h) {
    if (h == swapchain_texture_) return;  // owned by the swapchain
    VulkanTexture dead;
    if (!textures_.remove(h, dead)) return;
    defer_texture(dead);
}

bool VulkanDevice::supports_format(Format format) const {
    switch (format) {
        case Format::ASTC4x4Unorm:
        case Format::ASTC4x4Srgb: return features_.textureCompressionASTC_LDR == VK_TRUE;
        case Format::BC7Unorm:
        case Format::BC7Srgb:
        case Format::BC6HUfloat: return features_.textureCompressionBC == VK_TRUE;
        case Format::RGB32Float:
        case Format::Undefined: return false;
        default: break;
    }
    VkFormatProperties p;
    vkGetPhysicalDeviceFormatProperties(physical_, to_vk(format), &p);
    return (p.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
}

std::uint64_t VulkanDevice::allocated_memory_bytes() const {
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(allocator_, budgets.data());
    const VkPhysicalDeviceMemoryProperties* props = nullptr;
    vmaGetMemoryProperties(allocator_, &props);
    std::uint64_t total = 0;
    for (std::uint32_t i = 0; i < props->memoryHeapCount; ++i) {
        // With VK_EXT_memory_budget `usage` is the process's usage as the driver reports it;
        // without it, VMA's own allocations.
        total += memory_budget_ ? budgets[i].usage : budgets[i].statistics.blockBytes;
    }
    return total;
}

// ---- Samplers -----------------------------------------------------------------------------------

SamplerHandle VulkanDevice::create_sampler(const SamplerDesc& desc) {
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = desc.mag_filter == Filter::Linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    si.minFilter = desc.min_filter == Filter::Linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    si.mipmapMode = desc.mip_filter == Filter::Linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = to_vk(desc.address_u);
    si.addressModeV = to_vk(desc.address_v);
    si.addressModeW = to_vk(desc.address_w);
    const float anisotropy = std::clamp(desc.max_anisotropy, 1.0f, properties_.limits.maxSamplerAnisotropy);
    si.anisotropyEnable = anisotropy > 1.0f && features_.samplerAnisotropy ? VK_TRUE : VK_FALSE;
    si.maxAnisotropy = anisotropy;
    si.compareEnable = desc.compare_enable ? VK_TRUE : VK_FALSE;
    si.compareOp = to_vk(desc.compare);
    si.minLod = 0.0f;
    si.maxLod = VK_LOD_CLAMP_NONE;
    VulkanSampler s;
    if (vkCreateSampler(device_, &si, nullptr, &s.sampler) != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: sampler '{}' creation failed", desc.debug_name);
        return {};
    }
    name_object(VK_OBJECT_TYPE_SAMPLER, handle_bits(s.sampler), desc.debug_name);
    return samplers_.insert(s);
}

void VulkanDevice::destroy(SamplerHandle h) {
    VulkanSampler dead;
    if (!samplers_.remove(h, dead)) return;
    defer(Garbage::Kind::Sampler, handle_bits(dead.sampler));
}

// ---- Upscaler -----------------------------------------------------------------------------------

UpscalerHandle VulkanDevice::create_upscaler(const UpscalerDesc& desc) {
    ENGINE_LOG_ERROR("Vulkan: upscaler '{}': no temporal upscaler on the Vulkan backend (FSR is not integrated)",
                     desc.debug_name);
    return {};
}

void VulkanDevice::destroy(UpscalerHandle h) {
    VulkanUpscaler dead;
    upscalers_.remove(h, dead);
}

// ---- Deferred destruction -------------------------------------------------------------------------

void VulkanDevice::defer(Garbage::Kind kind, std::uint64_t handle, VmaAllocation allocation) {
    if (handle == 0 && allocation == VK_NULL_HANDLE) return;
    Garbage g;
    g.kind = kind;
    g.handle = handle;
    g.allocation = allocation;
    g.frame = frame_number_;
    g.ticket = background_submitted_ + (in_background_ ? 1 : 0);
    std::lock_guard lock(garbage_mutex_);
    garbage_.push_back(g);
}

void VulkanDevice::defer_texture(VulkanTexture& t) {
    if (t.single_view != VK_NULL_HANDLE && t.single_view != t.view) {
        defer(Garbage::Kind::View, handle_bits(t.single_view));
    }
    if (t.view != VK_NULL_HANDLE) defer(Garbage::Kind::View, handle_bits(t.view));
    t.view = t.single_view = VK_NULL_HANDLE;
    if (!t.is_view && t.image && t.image->owned && t.image->image != VK_NULL_HANDLE) {
        defer(Garbage::Kind::Image, handle_bits(t.image->image), t.image->allocation);
        t.image->image = VK_NULL_HANDLE;
        t.image->allocation = VK_NULL_HANDLE;
    }
    t.image.reset();
}

void VulkanDevice::defer_layout(PipelineLayout& l) {
    defer(Garbage::Kind::Layout, handle_bits(l.layout));
    defer(Garbage::Kind::SetLayout, handle_bits(l.set_layout));
    l.layout = VK_NULL_HANDLE;
    l.set_layout = VK_NULL_HANDLE;
}

void VulkanDevice::destroy_now(const Garbage& g) {
    switch (g.kind) {
        case Garbage::Kind::Buffer:
            vmaDestroyBuffer(allocator_, from_bits<VkBuffer>(g.handle), g.allocation);
            break;
        case Garbage::Kind::Image:
            if (g.allocation != VK_NULL_HANDLE) {
                vmaDestroyImage(allocator_, from_bits<VkImage>(g.handle), g.allocation);
            } else {
                vkDestroyImage(device_, from_bits<VkImage>(g.handle), nullptr);
            }
            break;
        case Garbage::Kind::View: vkDestroyImageView(device_, from_bits<VkImageView>(g.handle), nullptr); break;
        case Garbage::Kind::Sampler: vkDestroySampler(device_, from_bits<VkSampler>(g.handle), nullptr); break;
        case Garbage::Kind::Module:
            vkDestroyShaderModule(device_, from_bits<VkShaderModule>(g.handle), nullptr);
            break;
        case Garbage::Kind::Pipeline: vkDestroyPipeline(device_, from_bits<VkPipeline>(g.handle), nullptr); break;
        case Garbage::Kind::Layout:
            vkDestroyPipelineLayout(device_, from_bits<VkPipelineLayout>(g.handle), nullptr);
            break;
        case Garbage::Kind::SetLayout:
            vkDestroyDescriptorSetLayout(device_, from_bits<VkDescriptorSetLayout>(g.handle), nullptr);
            break;
        case Garbage::Kind::Allocation: vmaFreeMemory(allocator_, g.allocation); break;
        case Garbage::Kind::AccelerationStructure:
            if (destroy_as != nullptr) {
                destroy_as(device_, from_bits<VkAccelerationStructureKHR>(g.handle), nullptr);
            }
            break;
        case Garbage::Kind::Swapchain:
            vkDestroySwapchainKHR(device_, from_bits<VkSwapchainKHR>(g.handle), nullptr);
            break;
        case Garbage::Kind::Surface:
            vkDestroySurfaceKHR(instance_, from_bits<VkSurfaceKHR>(g.handle), nullptr);
            break;
    }
}

void VulkanDevice::collect_garbage(bool all) {
    std::lock_guard lock(garbage_mutex_);
    auto ready = [&](const Garbage& g) {
        return all || (g.frame <= completed_frame_ && g.ticket <= background_completed_);
    };
    // Views before the images they view.
    for (const Garbage& g : garbage_) {
        if (g.kind == Garbage::Kind::View && ready(g)) destroy_now(g);
    }
    std::size_t kept = 0;
    for (std::size_t i = 0; i < garbage_.size(); ++i) {
        const Garbage& g = garbage_[i];
        if (ready(g)) {
            if (g.kind != Garbage::Kind::View) destroy_now(g);
        } else {
            garbage_[kept++] = g;
        }
    }
    garbage_.resize(kept);
}

// ---- Create-time uploads ----------------------------------------------------------------------------

VkCommandBuffer VulkanDevice::begin_upload() {
    upload_mutex_.lock();
    vkResetCommandPool(device_, upload_pool_, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(upload_cb_, &bi) != VK_SUCCESS) {
        upload_mutex_.unlock();
        return VK_NULL_HANDLE;
    }
    return upload_cb_;
}

bool VulkanDevice::end_upload() {
    vkEndCommandBuffer(upload_cb_);
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = upload_cb_;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    vkResetFences(device_, 1, &upload_fence_);
    VkResult r = vkQueueSubmit2(queue_, 1, &si, upload_fence_);
    if (r == VK_SUCCESS) {
        while ((r = vkWaitForFences(device_, 1, &upload_fence_, VK_TRUE, kWaitTimeoutNs)) == VK_TIMEOUT) {
            ENGINE_LOG_WARN("Vulkan: waiting for an upload");
        }
    }
    upload_mutex_.unlock();
    if (r != VK_SUCCESS) ENGINE_LOG_ERROR("Vulkan: upload failed ({})", vk_result_name(r));
    return r == VK_SUCCESS;
}

// ---- Immediate --------------------------------------------------------------------------------------

CommandList& VulkanDevice::begin_immediate() {
    if (in_immediate_) ENGINE_LOG_ERROR("begin_immediate called twice without submit_immediate");
    in_immediate_ = true;
    vkResetCommandPool(device_, immediate_pool_, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(immediate_cb_, &bi);
    if (immediate_queries_ != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(immediate_cb_, immediate_queries_, 0, 2);
        vkCmdWriteTimestamp2(immediate_cb_, VK_PIPELINE_STAGE_2_NONE, immediate_queries_, 0);
    }
    immediate_cmd_.begin(immediate_cb_, VK_NULL_HANDLE, frame_index_);
    flush_initial_layouts(immediate_cmd_);
    return immediate_cmd_;
}

bool VulkanDevice::submit_immediate(double* gpu_ms) {
    if (!in_immediate_) return false;
    in_immediate_ = false;
    immediate_cmd_.finish();
    if (immediate_queries_ != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(immediate_cb_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, immediate_queries_, 1);
    }
    vkEndCommandBuffer(immediate_cb_);
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = immediate_cb_;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    vkResetFences(device_, 1, &immediate_fence_);
    VkResult r = vkQueueSubmit2(queue_, 1, &si, immediate_fence_);
    if (r == VK_SUCCESS) {
        while ((r = vkWaitForFences(device_, 1, &immediate_fence_, VK_TRUE, kWaitTimeoutNs)) == VK_TIMEOUT) {
            ENGINE_LOG_WARN("Vulkan: waiting for load-time GPU work");
        }
    }
    if (r != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: load-time command buffer failed ({})", vk_result_name(r));
        return false;
    }
    if (gpu_ms != nullptr) {
        *gpu_ms = -1.0;
        std::array<std::uint64_t, 2> t{};
        if (immediate_queries_ != VK_NULL_HANDLE &&
            vkGetQueryPoolResults(device_, immediate_queries_, 0, 2, sizeof(t), t.data(), sizeof(std::uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
            t[1] >= t[0]) {
            *gpu_ms = static_cast<double>(t[1] - t[0]) * timestamp_period_ns_ * 1e-6;
        }
    }
    return true;
}

// ---- Background ---------------------------------------------------------------------------------------

CommandList& VulkanDevice::begin_background() {
    if (in_background_) ENGINE_LOG_ERROR("begin_background called twice without submit_background");
    const std::uint64_t ticket = background_submitted_ + 1;
    // The slot of this ticket must be free: wait for the submission 16 back (only when the
    // GPU is 16 background submits behind).
    if (ticket > kBackgroundSlots && background_completed_ < ticket - kBackgroundSlots) {
        ENGINE_PROFILE_SCOPE("Wait for background slot");
        wait_background(ticket - kBackgroundSlots);
    }
    in_background_ = true;
    const std::uint64_t slot = ticket % kBackgroundSlots;
    vkResetCommandPool(device_, background_pools_[slot], 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkCommandBuffer cb = background_cbs_[slot];
    vkBeginCommandBuffer(cb, &bi);
    if (background_queries_ != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cb, background_queries_, static_cast<std::uint32_t>(slot * 2), 2);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_NONE, background_queries_, static_cast<std::uint32_t>(slot * 2));
    }
    background_cmd_.begin(cb, VK_NULL_HANDLE, frame_index_);
    flush_initial_layouts(background_cmd_);
    return background_cmd_;
}

std::uint64_t VulkanDevice::submit_background() {
    if (!in_background_) return 0;
    const std::uint64_t ticket = background_submitted_ + 1;
    const std::uint64_t slot = ticket % kBackgroundSlots;
    VkCommandBuffer cb = background_cbs_[slot];
    background_cmd_.finish();
    if (background_queries_ != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, background_queries_,
                             static_cast<std::uint32_t>(slot * 2 + 1));
    }
    vkEndCommandBuffer(cb);
    in_background_ = false;
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cb;
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal.semaphore = background_timeline_;
    signal.value = ticket;
    signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &signal;
    const VkResult r = vkQueueSubmit2(background_queue_, 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: background submit failed ({})", vk_result_name(r));
        return 0;
    }
    background_submitted_ = ticket;
    return ticket;
}

void VulkanDevice::poll_background() {
    std::uint64_t value = 0;
    if (vkGetSemaphoreCounterValue(device_, background_timeline_, &value) != VK_SUCCESS) return;
    value = std::min(value, background_submitted_);
    while (background_completed_ < value) {
        const std::uint64_t ticket = background_completed_ + 1;
        const std::uint64_t slot = ticket % kBackgroundSlots;
        double ms = -1.0;
        std::array<std::uint64_t, 2> t{};
        if (background_queries_ != VK_NULL_HANDLE &&
            vkGetQueryPoolResults(device_, background_queries_, static_cast<std::uint32_t>(slot * 2), 2, sizeof(t),
                                  t.data(), sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
            t[1] >= t[0]) {
            ms = static_cast<double>(t[1] - t[0]) * timestamp_period_ns_ * 1e-6;
        }
        background_ms_[slot] = ms;
        background_completed_ = ticket;
    }
}

bool VulkanDevice::background_complete(std::uint64_t ticket) {
    if (ticket <= background_completed_) return true;
    poll_background();
    return ticket <= background_completed_;
}

void VulkanDevice::wait_background(std::uint64_t ticket) {
    ticket = std::min(ticket, background_submitted_);
    if (ticket <= background_completed_) return;
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &background_timeline_;
    wi.pValues = &ticket;
    while (vkWaitSemaphores(device_, &wi, kWaitTimeoutNs) == VK_TIMEOUT) {
        ENGINE_LOG_WARN("Vulkan: waiting for background ticket {}", ticket);
    }
    poll_background();
}

double VulkanDevice::background_gpu_ms(std::uint64_t ticket) const {
    if (ticket == 0 || ticket > background_completed_ || background_completed_ - ticket >= kBackgroundSlots) {
        return -1.0;
    }
    return background_ms_[ticket % kBackgroundSlots];
}

}  // namespace engine::rhi::vulkan

namespace engine::rhi {

std::unique_ptr<Device> create_vulkan_device(const DeviceDesc& desc) {
    auto device = std::make_unique<vulkan::VulkanDevice>();
    if (!device->init(desc)) return nullptr;
    return device;
}

}  // namespace engine::rhi
