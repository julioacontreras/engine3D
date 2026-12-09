// Vulkan backend: frames in flight, the swapchain (window or offscreen), GPU frame and pass
// timing, present pacing.

#include <algorithm>
#include <thread>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/vulkan/VulkanDevice.h"

namespace engine::rhi::vulkan {
namespace {

constexpr std::uint64_t kFrameWaitTimeoutNs = 2'000'000'000;
// The longest acquire_swapchain_texture() waits for an image (as Metal's drawable wait): past
// it the window is not being composited and frames are skipped (README "Hitch study").
constexpr std::uint64_t kAcquireTimeoutNs = 100'000'000;
constexpr std::uint32_t kFrameBeginQuery = kMaxTimedPasses * 2;
constexpr std::uint32_t kFrameEndQuery = kMaxTimedPasses * 2 + 1;

}  // namespace

// ---- Offscreen swapchain ---------------------------------------------------------------------

bool VulkanDevice::create_offscreen_images(std::uint32_t width, std::uint32_t height) {
    destroy_offscreen_images();
    for (std::uint32_t i = 0; i < frames_in_flight_; ++i) {
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = to_vk(swapchain_format_);
        ii.extent = {width, height, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        VmaAllocationCreateInfo ai{};
        ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        ai.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        auto state = std::make_shared<ImageState>();
        state->format = ii.format;
        state->layouts.assign(1, VK_IMAGE_LAYOUT_UNDEFINED);
        if (vmaCreateImage(allocator_, &ii, &ai, &state->image, &state->allocation, nullptr) != VK_SUCCESS) {
            ENGINE_LOG_ERROR("Vulkan: offscreen swapchain image creation failed ({}x{})", width, height);
            return false;
        }
        name_object(VK_OBJECT_TYPE_IMAGE, handle_bits(state->image), "Offscreen swapchain");
        offscreen_images_[i].view = create_view(state->image, state->format, VK_IMAGE_ASPECT_COLOR_BIT,
                                         VK_IMAGE_VIEW_TYPE_2D, 0, 1, 0, 1);
        offscreen_images_[i].image = std::move(state);
    }
    return true;
}

void VulkanDevice::destroy_offscreen_images() {
    for (OffscreenImage& o : offscreen_images_) {
        if (o.view != VK_NULL_HANDLE) defer(Garbage::Kind::View, handle_bits(o.view));
        if (o.image && o.image->image != VK_NULL_HANDLE) {
            defer(Garbage::Kind::Image, handle_bits(o.image->image), o.image->allocation);
        }
        o = {};
    }
}

// ---- Window swapchain ------------------------------------------------------------------------

bool VulkanDevice::create_vk_swapchain() {
    VkSurfaceCapabilitiesKHR caps;
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_, surface_, &caps) != VK_SUCCESS) return false;
    std::uint32_t n = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &n, nullptr);
    std::vector<VkPresentModeKHR> modes(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &n, modes.data());
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;  // vsync: paces the loop
    if (!vsync_) {
        for (VkPresentModeKHR m : {VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR}) {
            if (std::find(modes.begin(), modes.end(), m) != modes.end()) {
                mode = m;
                break;
            }
        }
    }
    VkExtent2D extent = caps.currentExtent;
    if (extent.width == ~0u) {
        extent.width = std::clamp(swapchain_width_, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(swapchain_height_, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (extent.width == 0 || extent.height == 0) return false;  // minimized
    std::uint32_t images = std::max(3u, caps.minImageCount);
    if (caps.maxImageCount > 0) images = std::min(images, caps.maxImageCount);
    VkCompositeAlphaFlagBitsKHR alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if ((caps.supportedCompositeAlpha & alpha) == 0) {
        for (VkCompositeAlphaFlagBitsKHR a : {VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
                                              VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR}) {
            if ((caps.supportedCompositeAlpha & a) != 0) {
                alpha = a;
                break;
            }
        }
    }
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface_;
    ci.minImageCount = images;
    ci.imageFormat = surface_format_.format;
    ci.imageColorSpace = surface_format_.colorSpace;
    ci.imageExtent = extent;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (allow_readback_ && (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0) {
        ci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    }
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = alpha;
    ci.presentMode = mode;
    ci.clipped = VK_TRUE;
    ci.oldSwapchain = swapchain_;
    VkSwapchainKHR created = VK_NULL_HANDLE;
    const VkResult r = vkCreateSwapchainKHR(device_, &ci, nullptr, &created);
    if (r != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: swapchain creation failed ({})", vk_result_name(r));
        return false;
    }
    retire_swapchain();
    swapchain_ = created;
    vkGetSwapchainImagesKHR(device_, swapchain_, &n, nullptr);
    std::vector<VkImage> vk_images(n);
    vkGetSwapchainImagesKHR(device_, swapchain_, &n, vk_images.data());
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (VkImage image : vk_images) {
        auto state = std::make_shared<ImageState>();
        state->image = image;
        state->format = surface_format_.format;
        state->owned = false;
        state->layouts.assign(1, VK_IMAGE_LAYOUT_UNDEFINED);
        swapchain_images_.push_back(state);
        swapchain_views_.push_back(
            create_view(image, surface_format_.format, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D, 0, 1, 0, 1));
        VkSemaphore s = VK_NULL_HANDLE;
        vkCreateSemaphore(device_, &si, nullptr, &s);
        present_semaphores_.push_back(s);
    }
    swapchain_width_ = extent.width;
    swapchain_height_ = extent.height;
    swapchain_dirty_ = false;
    return true;
}

void VulkanDevice::retire_swapchain() {
    // The old swapchain, its views and semaphores go once the frames that used them completed.
    for (VkImageView v : swapchain_views_) defer(Garbage::Kind::View, handle_bits(v));
    for (VkSemaphore s : present_semaphores_) {
        // Semaphores are not in the garbage kinds: wait for the queue instead (rare: resize).
        (void)s;
    }
    if (!present_semaphores_.empty()) {
        vkQueueWaitIdle(queue_);
        for (VkSemaphore s : present_semaphores_) vkDestroySemaphore(device_, s, nullptr);
    }
    if (swapchain_ != VK_NULL_HANDLE) defer(Garbage::Kind::Swapchain, handle_bits(swapchain_));
    swapchain_ = VK_NULL_HANDLE;
    swapchain_images_.clear();
    swapchain_views_.clear();
    present_semaphores_.clear();
}

bool VulkanDevice::create_swapchain(const SwapchainDesc& desc) {
    if (desc.format != Format::BGRA8Srgb && desc.format != Format::BGRA8Unorm && desc.format != Format::RGBA16Float) {
        ENGINE_LOG_ERROR("Vulkan: unsupported swapchain format {}", format_name(desc.format));
        return false;
    }
    swapchain_format_ = desc.format;
    vsync_ = desc.vsync;
    allow_readback_ = desc.allow_readback;
    if (desc.native_surface == nullptr && desc.create_surface == nullptr) {
        if (desc.width == 0 || desc.height == 0) {
            ENGINE_LOG_ERROR("Vulkan: an offscreen swapchain needs a size");
            return false;
        }
        offscreen_ = true;
        if (!create_offscreen_images(desc.width, desc.height)) return false;
        swapchain_width_ = desc.width;
        swapchain_height_ = desc.height;
        ENGINE_LOG_INFO("Vulkan offscreen swapchain: {}x{} px, {}, {} images (headless, nothing presented)",
                        swapchain_width_, swapchain_height_, format_name(desc.format), frames_in_flight_);
        return true;
    }
    if (!swapchain_extension_) {
        ENGINE_LOG_ERROR("Vulkan: the device has no VK_KHR_swapchain");
        return false;
    }
    if (desc.create_surface != nullptr) {
        surface_ = from_bits<VkSurfaceKHR>(desc.create_surface(desc.surface_context, instance_));
    } else {
        surface_ = from_bits<VkSurfaceKHR>(reinterpret_cast<std::uintptr_t>(desc.native_surface));
    }
    if (surface_ == VK_NULL_HANDLE) {
        ENGINE_LOG_ERROR("Vulkan: no window surface");
        return false;
    }
    VkBool32 present = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(physical_, queue_family_, surface_, &present);
    if (!present) {
        ENGINE_LOG_ERROR("Vulkan: the graphics queue cannot present to this window");
        return false;
    }
    std::uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &n, formats.data());
    const VkFormat wanted = to_vk(desc.format);
    auto it = std::find_if(formats.begin(), formats.end(), [&](const VkSurfaceFormatKHR& f) {
        return f.format == wanted && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    });
    if (it == formats.end()) {
        ENGINE_LOG_ERROR("Vulkan: the window does not offer {} (sRGB color space)", format_name(desc.format));
        return false;
    }
    surface_format_ = *it;
    swapchain_width_ = desc.width;
    swapchain_height_ = desc.height;
    if (!create_vk_swapchain()) return false;
    ENGINE_LOG_INFO("Vulkan swapchain: {}x{} px, {}, vsync {}, {} images", swapchain_width_, swapchain_height_,
                    format_name(desc.format), vsync_ ? "on" : "off", swapchain_images_.size());
    return true;
}

void VulkanDevice::resize_swapchain(std::uint32_t width, std::uint32_t height, float /*content_scale*/) {
    if (width == 0 || height == 0 || (width == swapchain_width_ && height == swapchain_height_)) return;
    if (offscreen_) {
        if (create_offscreen_images(width, height)) {
            swapchain_width_ = width;
            swapchain_height_ = height;
        }
        return;
    }
    swapchain_width_ = width;
    swapchain_height_ = height;
    swapchain_dirty_ = true;  // recreated at the next acquire
}

// ---- Frames ----------------------------------------------------------------------------------

void VulkanDevice::read_frame_timings(std::uint32_t slot) {
    FrameSlot& f = frames_[slot];
    if (f.queries == VK_NULL_HANDLE || !f.timed_frame) return;
    std::array<std::uint64_t, 2> frame{};
    if (vkGetQueryPoolResults(device_, f.queries, kFrameBeginQuery, 2, sizeof(frame), frame.data(),
                              sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
        frame[1] >= frame[0]) {
        last_gpu_ms_ = static_cast<double>(frame[1] - frame[0]) * timestamp_period_ns_ * 1e-6;
        last_gpu_busy_ms_ = last_gpu_ms_;
        if (last_gpu_end_tick_ != 0 && frame[1] > last_gpu_end_tick_) {
            last_gpu_busy_ms_ = std::min(
                last_gpu_ms_, static_cast<double>(frame[1] - last_gpu_end_tick_) * timestamp_period_ns_ * 1e-6);
        }
        last_gpu_end_tick_ = frame[1];
    }
    const std::uint64_t mask = f.timed_mask;
    f.timed_mask = 0;
    if (mask == 0) return;
    std::uint32_t count = 0;
    for (std::uint32_t i = 0; i < kMaxTimedPasses; ++i) {
        if (mask & (std::uint64_t{1} << i)) count = (i + 1) * 2;
    }
    std::array<std::uint64_t, kMaxTimedPasses * 2> t{};
    // Unwritten queries of untimed slots make the call return VK_NOT_READY; their values are
    // left alone and only timed slots are read.
    vkGetQueryPoolResults(device_, f.queries, 0, count, sizeof(std::uint64_t) * count, t.data(), sizeof(std::uint64_t),
                          VK_QUERY_RESULT_64_BIT);
    // Exclusive accounting, as on Metal (Device::read_pass_timings).
    struct Span {
        std::uint32_t slot;
        std::uint64_t begin, end;
    };
    std::array<Span, kMaxTimedPasses> spans{};
    std::uint32_t n = 0;
    pass_ms_.fill(-1.0);
    for (std::uint32_t i = 0; i < kMaxTimedPasses; ++i) {
        if ((mask & (std::uint64_t{1} << i)) == 0) continue;
        if (t[i * 2] == 0 || t[i * 2 + 1] < t[i * 2]) continue;
        spans[n++] = {i, t[i * 2], t[i * 2 + 1]};
    }
    std::sort(spans.begin(), spans.begin() + n, [](const Span& a, const Span& b) { return a.end < b.end; });
    std::uint64_t previous_end = 0;
    for (std::uint32_t k = 0; k < n; ++k) {
        const std::uint64_t start = k == 0 ? spans[k].begin : std::max(previous_end, spans[k].begin);
        pass_ms_[spans[k].slot] = static_cast<double>(spans[k].end - std::min(start, spans[k].end)) *
                                  timestamp_period_ns_ * 1e-6;
        previous_end = spans[k].end;
    }
}

bool VulkanDevice::read_pass_timings(std::span<double, kMaxTimedPasses> out_ms) const {
    for (std::size_t i = 0; i < kMaxTimedPasses; ++i) out_ms[i] = pass_ms_[i];
    return timestamps_;
}

CommandList& VulkanDevice::begin_frame() {
    ENGINE_PROFILE_SCOPE("rhi::begin_frame");
    if (in_frame_) ENGINE_LOG_ERROR("begin_frame called twice without end_frame");
    ++frame_number_;
    frame_index_ = static_cast<std::uint32_t>(frame_number_ % frames_in_flight_);
    FrameSlot& f = frames_[frame_index_];
    if (f.submitted) {
        ENGINE_PROFILE_SCOPE("Wait for GPU (frame slot)");
        VkResult r;
        while ((r = vkWaitForFences(device_, 1, &f.fence, VK_TRUE, kFrameWaitTimeoutNs)) == VK_TIMEOUT) {
            ENGINE_LOG_WARN("Vulkan: GPU frame {} has not completed after 2 s", frame_number_ - frames_in_flight_);
        }
        if (r != VK_SUCCESS) ENGINE_LOG_ERROR("Vulkan: waiting for a frame failed ({})", vk_result_name(r));
        f.submitted = false;
        completed_frame_ = std::max(completed_frame_, frame_number_ - frames_in_flight_);
        read_frame_timings(frame_index_);
    }
    poll_background();
    collect_garbage(false);
    vkResetCommandPool(device_, f.pool, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(f.cb, &bi);
    f.timed_frame = f.queries != VK_NULL_HANDLE;
    if (f.timed_frame) {
        vkCmdResetQueryPool(f.cb, f.queries, 0, kMaxTimedPasses * 2 + 2);
        vkCmdWriteTimestamp2(f.cb, VK_PIPELINE_STAGE_2_NONE, f.queries, kFrameBeginQuery);
    }
    cmd_.begin(f.cb, f.queries, frame_index_);
    flush_initial_layouts(cmd_);
    in_frame_ = true;
    image_acquired_ = false;
    return cmd_;
}

TextureHandle VulkanDevice::acquire_swapchain_texture() {
    ENGINE_PROFILE_SCOPE("rhi::acquire_swapchain_texture");
    if (!in_frame_) return {};
    VulkanTexture* t = textures_.get(swapchain_texture_);
    std::shared_ptr<ImageState> image;
    VkImageView view = VK_NULL_HANDLE;
    if (offscreen_) {
        image = offscreen_images_[frame_index_].image;
        view = offscreen_images_[frame_index_].view;
    } else {
        if (image_acquired_) return swapchain_texture_;
        if (swapchain_dirty_ || swapchain_ == VK_NULL_HANDLE) {
            if (probe_acquired_) {
                vkWaitForFences(device_, 1, &probe_fence_, VK_TRUE, UINT64_MAX);
                vkResetFences(device_, 1, &probe_fence_);
                probe_acquired_ = false;
            }
            if (!create_vk_swapchain()) return {};
        }
        FrameSlot& f = frames_[frame_index_];
        if (probe_acquired_) {
            ENGINE_PROFILE_SCOPE("Wait for swapchain image");
            vkWaitForFences(device_, 1, &probe_fence_, VK_TRUE, UINT64_MAX);
            vkResetFences(device_, 1, &probe_fence_);
            probe_acquired_ = false;
            image_index_ = probe_index_;
        } else {
            ENGINE_PROFILE_SCOPE("Wait for swapchain image");
            VkResult r = vkAcquireNextImageKHR(device_, swapchain_, kAcquireTimeoutNs, f.acquire, VK_NULL_HANDLE,
                                               &image_index_);
            if (r == VK_ERROR_OUT_OF_DATE_KHR) {
                if (!create_vk_swapchain()) return {};
                r = vkAcquireNextImageKHR(device_, swapchain_, kAcquireTimeoutNs, f.acquire, VK_NULL_HANDLE,
                                          &image_index_);
            }
            if (r == VK_TIMEOUT || r == VK_NOT_READY) {
                if (presenting_) {
                    ENGINE_LOG_INFO("Vulkan: no swapchain image within 100 ms (window not composited); skipping frames");
                    presenting_ = false;
                }
                visible_ = false;
                return {};
            }
            if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
                ENGINE_LOG_ERROR("Vulkan: vkAcquireNextImageKHR failed ({})", vk_result_name(r));
                return {};
            }
            if (r == VK_SUBOPTIMAL_KHR) swapchain_dirty_ = true;
            f.acquire_pending = true;
        }
        if (!presenting_) {
            ENGINE_LOG_INFO("Vulkan: swapchain images available again; presenting");
            presenting_ = true;
        }
        image = swapchain_images_[image_index_];
        view = swapchain_views_[image_index_];
        image->layouts[0] = VK_IMAGE_LAYOUT_UNDEFINED;  // contents of an acquired image are undefined
        image_acquired_ = true;
    }
    t->image = image;
    t->view = t->single_view = view;
    t->desc = {};
    t->desc.width = swapchain_width_;
    t->desc.height = swapchain_height_;
    t->desc.format = swapchain_format_;
    t->desc.usage = TextureUsage::RenderTarget;
    t->mip_count = t->layer_count = 1;
    return swapchain_texture_;
}

bool VulkanDevice::swapchain_visible() {
    if (offscreen_) return true;
    if (swapchain_ == VK_NULL_HANDLE && !swapchain_dirty_) return false;
    if (visible_ || probe_acquired_) return true;
    // Not presenting: ask for an image without waiting; when one comes it is kept for the
    // next frame (acquired with a fence, so the frame does not wait on a semaphore).
    std::uint32_t index = 0;
    const VkResult r = vkAcquireNextImageKHR(device_, swapchain_, 0, VK_NULL_HANDLE, probe_fence_, &index);
    if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
        probe_acquired_ = true;
        probe_index_ = index;
        visible_ = true;
    } else if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        swapchain_dirty_ = true;
        visible_ = true;
    }
    return visible_;
}

void VulkanDevice::pace_present() {
    if (present_min_duration_ <= 0.0 || !vsync_) return;
    // CPU-side pacing (FIFO): no present before the previous one plus the minimum duration.
    // VK_EXT_present_timing / VK_GOOGLE_display_timing would let the display do this.
    const auto target =
        last_present_ + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                            std::chrono::duration<double>(present_min_duration_));
    if (std::chrono::steady_clock::now() < target) {
        ENGINE_PROFILE_SCOPE("Present pacing (CPU)");
        std::this_thread::sleep_until(target);
    }
}

void VulkanDevice::end_frame() {
    ENGINE_PROFILE_SCOPE("rhi::end_frame");
    if (!in_frame_) return;
    FrameSlot& f = frames_[frame_index_];
    cmd_.finish();
    const bool present = !offscreen_ && image_acquired_;
    if (present && swapchain_images_[image_index_]->layouts[0] != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
        // The caller should have moved it to Present (Device.h); do it for them.
        cmd_.begin(f.cb, VK_NULL_HANDLE, frame_index_);
        cmd_.transition(*swapchain_images_[image_index_], 0, 1, 0, 1, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, false);
        cmd_.finish();
    }
    if (f.timed_frame) vkCmdWriteTimestamp2(f.cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, f.queries, kFrameEndQuery);
    vkEndCommandBuffer(f.cb);
    f.timed_mask = timestamps_ ? cmd_.timed_mask() : 0;

    std::array<VkSemaphoreSubmitInfo, 2> waits{};
    std::uint32_t wait_count = 0;
    if (f.acquire_pending) {
        waits[wait_count] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        waits[wait_count].semaphore = f.acquire;
        waits[wait_count].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        ++wait_count;
        f.acquire_pending = false;
    }
    if (background_queue_ != queue_ && background_completed_ > 0) {
        // Formal memory dependency on background work the CPU already saw complete (never stalls).
        waits[wait_count] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        waits[wait_count].semaphore = background_timeline_;
        waits[wait_count].value = background_completed_;
        waits[wait_count].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        ++wait_count;
    }
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    if (present) {
        signal.semaphore = present_semaphores_[image_index_];
        signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    }
    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = f.cb;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = wait_count;
    si.pWaitSemaphoreInfos = waits.data();
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = present ? 1 : 0;
    si.pSignalSemaphoreInfos = &signal;
    vkResetFences(device_, 1, &f.fence);
    const VkResult r = vkQueueSubmit2(queue_, 1, &si, f.fence);
    if (r != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: frame submit failed ({})", vk_result_name(r));
    } else {
        f.submitted = true;
    }
    if (present && r == VK_SUCCESS) {
        pace_present();
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &present_semaphores_[image_index_];
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain_;
        pi.pImageIndices = &image_index_;
        const VkResult pr = vkQueuePresentKHR(queue_, &pi);
        last_present_ = std::chrono::steady_clock::now();
        if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) {
            swapchain_dirty_ = true;
        } else if (pr != VK_SUCCESS) {
            ENGINE_LOG_ERROR("Vulkan: present failed ({})", vk_result_name(pr));
        }
    }
    if (VulkanTexture* t = textures_.get(swapchain_texture_); t != nullptr) *t = VulkanTexture{};
    image_acquired_ = false;
    in_frame_ = false;
}

void VulkanDevice::wait_idle() {
    if (device_ == VK_NULL_HANDLE) return;
    vkQueueWaitIdle(queue_);
    if (!in_frame_) completed_frame_ = frame_number_;
}

}  // namespace engine::rhi::vulkan
