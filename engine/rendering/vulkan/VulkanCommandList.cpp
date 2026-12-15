// Vulkan backend: command recording (CommandList). No allocation while recording: bindings
// live in fixed arrays, descriptor writes are built on the stack and pushed with
// vkCmdPushDescriptorSetKHR.

#include <algorithm>
#include <cstring>

#include "core/Log.h"
#include "rendering/vulkan/VulkanDevice.h"

namespace engine::rhi::vulkan {
namespace {

struct Sync {
    VkPipelineStageFlags2 stage;
    VkAccessFlags2 access;
};

constexpr VkPipelineStageFlags2 kShaderStages =
    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

Sync sync_of(VkImageLayout layout) {
    switch (layout) {
        case VK_IMAGE_LAYOUT_UNDEFINED: return {VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE};
        case VK_IMAGE_LAYOUT_GENERAL:
            return {kShaderStages, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
            return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT};
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
            return {VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
            return {VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                        kShaderStages,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: return {kShaderStages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
            return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
        case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: return {VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE};
        default: break;
    }
    return {VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
}

Sync buffer_sync(ResourceState s) {
    switch (s) {
        case ResourceState::Undefined: return {VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE};
        case ResourceState::ShaderWrite:
            return {kShaderStages, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        case ResourceState::ShaderRead:
            return {kShaderStages | VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT |
                        VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT};
        case ResourceState::IndirectArgument:
            return {VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT};
        case ResourceState::CopySrc: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
        case ResourceState::CopyDst: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
        default: break;
    }
    return {VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
}

// RHI state -> layout for `image`. Depth images that are read (sampled or a read-only
// attachment) use DEPTH_STENCIL_READ_ONLY_OPTIMAL, which serves both.
VkImageLayout layout_for(ResourceState s, const ImageState& image) {
    const bool depth = (image.aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    switch (s) {
        case ResourceState::RenderTarget: return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        case ResourceState::DepthWrite: return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        case ResourceState::DepthRead: return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        case ResourceState::ShaderRead:
            return depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        case ResourceState::ShaderWrite: return VK_IMAGE_LAYOUT_GENERAL;
        case ResourceState::CopySrc: return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        case ResourceState::CopyDst: return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        case ResourceState::Present:
            // Offscreen swapchain images have no presentation engine: keep them renderable.
            return image.owned ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        case ResourceState::Undefined:
        case ResourceState::IndirectArgument: break;
    }
    return VK_IMAGE_LAYOUT_UNDEFINED;
}

}  // namespace

void VulkanCommandList::begin(VkCommandBuffer cb, VkQueryPool timing, std::uint32_t frame_slot) {
    cb_ = cb;
    timing_ = timing;
    timed_mask_ = 0;
    frame_slot_ = frame_slot;
    in_render_pass_ = false;
    in_compute_pass_ = false;
    copies_open_ = false;
    debug_depth_ = 0;
    pipeline_ = nullptr;
    compute_pipeline_ = nullptr;
    index_buffer_ = VK_NULL_HANDLE;
    reset_bindings();
}

void VulkanCommandList::finish() {
    if (in_render_pass_) end_render_pass();
    if (in_compute_pass_) end_compute_pass();
    end_copies();
    while (debug_depth_ > 0) pop_debug_group();
    cb_ = VK_NULL_HANDLE;
}

void VulkanCommandList::reset_bindings() {
    uniforms_.fill({});
    textures_.fill({});
    samplers_.fill({});
    storage_textures_.fill({});
    storage_buffers_.fill({});
    acceleration_structures_.fill(VK_NULL_HANDLE);
    vertex_buffers_.fill(VK_NULL_HANDLE);
    vertex_dirty_ = 0;
    index_dirty_ = index_buffer_ != VK_NULL_HANDLE;
    descriptors_dirty_ = true;
}

bool VulkanCommandList::outside_pass(const char* what) {
    if (cb_ == VK_NULL_HANDLE) return false;
    if (in_render_pass_ || in_compute_pass_) {
        ENGINE_LOG_ERROR("{} inside a pass", what);
        return false;
    }
    return true;
}

void VulkanCommandList::write_timestamp(std::uint32_t query, bool end) {
    if (timing_ == VK_NULL_HANDLE) return;
    vkCmdWriteTimestamp2(cb_, end ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_2_NONE, timing_, query);
}

void VulkanCommandList::begin_copies() {
    if (copies_open_ || cb_ == VK_NULL_HANDLE) return;
    copies_open_ = true;
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    b.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb_, &dep);
}

void VulkanCommandList::end_copies() {
    if (!copies_open_ || cb_ == VK_NULL_HANDLE) return;
    copies_open_ = false;
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb_, &dep);
}

// ---- Layout transitions -------------------------------------------------------------------------

void VulkanCommandList::transition(ImageState& image, std::uint32_t base_mip, std::uint32_t mip_count,
                                   std::uint32_t base_layer, std::uint32_t layer_count, VkImageLayout layout,
                                   bool discard) {
    if (cb_ == VK_NULL_HANDLE || image.image == VK_NULL_HANDLE || layout == VK_IMAGE_LAYOUT_UNDEFINED) return;
    std::array<VkImageMemoryBarrier2, 16> barriers{};
    std::uint32_t n = 0;
    auto flush = [&] {
        if (n == 0) return;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = n;
        dep.pImageMemoryBarriers = barriers.data();
        vkCmdPipelineBarrier2(cb_, &dep);
        n = 0;
    };
    const Sync dst = sync_of(layout);
    auto add = [&](VkImageLayout old_layout, std::uint32_t mip, std::uint32_t mips, std::uint32_t layer,
                   std::uint32_t layers) {
        VkImageMemoryBarrier2& b = barriers[n++];
        b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        if (discard) {
            // Placed (aliased) memory or contents not needed: wait for all earlier work on the
            // memory, whatever image used it.
            b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        } else {
            const Sync src = sync_of(old_layout);
            b.srcStageMask = src.stage;
            b.srcAccessMask = src.access;
            b.oldLayout = old_layout;
        }
        b.dstStageMask = dst.stage;
        b.dstAccessMask = dst.access;
        b.newLayout = layout;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image.image;
        b.subresourceRange = {image.aspect, mip, mips, layer, layers};
        if (n == barriers.size()) flush();
    };
    // One barrier when the whole range has one layout (the common case), else one per run of
    // mips with the same layout in each layer.
    const VkImageLayout first = image.layout(base_mip, base_layer);
    bool uniform = true;
    for (std::uint32_t l = base_layer; l < base_layer + layer_count && uniform; ++l) {
        for (std::uint32_t m = base_mip; m < base_mip + mip_count; ++m) {
            if (image.layout(m, l) != first) {
                uniform = false;
                break;
            }
        }
    }
    if (uniform || discard) {
        add(first, base_mip, mip_count, base_layer, layer_count);
    } else {
        for (std::uint32_t l = base_layer; l < base_layer + layer_count; ++l) {
            std::uint32_t m = base_mip;
            while (m < base_mip + mip_count) {
                const VkImageLayout old = image.layout(m, l);
                std::uint32_t end = m + 1;
                while (end < base_mip + mip_count && image.layout(end, l) == old) ++end;
                add(old, m, end - m, l, 1);
                m = end;
            }
        }
    }
    flush();
    for (std::uint32_t l = base_layer; l < base_layer + layer_count; ++l) {
        for (std::uint32_t m = base_mip; m < base_mip + mip_count; ++m) image.layouts[l * image.mips + m] = layout;
    }
}

void VulkanCommandList::barrier(TextureHandle handle, ResourceState before, ResourceState after) {
    VulkanTexture* t = device_.texture(handle);
    if (t == nullptr || !t->image || !outside_pass("barrier")) return;
    device_.flush_initial_layouts(*this);
    const VkImageLayout layout = layout_for(after, *t->image);
    if (layout == VK_IMAGE_LAYOUT_UNDEFINED) return;
    transition(*t->image, t->base_mip, t->mip_count, t->base_layer, t->layer_count, layout,
               before == ResourceState::Undefined);
}

void VulkanCommandList::buffer_barrier(BufferHandle handle, ResourceState before, ResourceState after) {
    const VulkanBuffer* b = device_.buffer(handle);
    if (b == nullptr || !outside_pass("buffer_barrier")) return;
    const Sync src = before == ResourceState::Undefined ? Sync{VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE}
                                                        : buffer_sync(before);
    const Sync dst = buffer_sync(after);
    VkBufferMemoryBarrier2 bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    bb.srcStageMask = src.stage;
    bb.srcAccessMask = src.access;
    bb.dstStageMask = dst.stage;
    bb.dstAccessMask = dst.access;
    bb.srcQueueFamilyIndex = bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.buffer = b->buffer;
    bb.offset = 0;
    bb.size = VK_WHOLE_SIZE;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.bufferMemoryBarrierCount = 1;
    dep.pBufferMemoryBarriers = &bb;
    vkCmdPipelineBarrier2(cb_, &dep);
}

// ---- Render passes ------------------------------------------------------------------------------

void VulkanCommandList::begin_render_pass(const RenderPassDesc& desc) {
    if (cb_ == VK_NULL_HANDLE) return;
    if (in_render_pass_) {
        ENGINE_LOG_ERROR("begin_render_pass: a render pass is already open");
        end_render_pass();
    }
    if (in_compute_pass_) {
        ENGINE_LOG_ERROR("begin_render_pass: a compute pass is still open");
        end_compute_pass();
    }
    device_.flush_initial_layouts(*this);  // textures created since this command list began
    end_copies();
    std::array<VkRenderingAttachmentInfo, kMaxColorTargets> colors{};
    std::uint32_t color_count = 0;
    std::uint32_t width = ~0u, height = ~0u;
    for (std::uint32_t i = 0; i < desc.color_count && i < kMaxColorTargets; ++i) {
        VulkanTexture* t = device_.texture(desc.colors[i].texture);
        if (t == nullptr || !t->image) continue;
        // Attachments must be in RenderTarget state (Device.h); fix up what the caller missed.
        if (t->image->layout(t->base_mip, t->base_layer) != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
            transition(*t->image, t->base_mip, 1, t->base_layer, t->layer_count,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, desc.colors[i].load != LoadOp::Load);
        }
        const ColorAttachment& c = desc.colors[i];
        VkRenderingAttachmentInfo& a = colors[color_count++];
        a = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        a.imageView = t->single_view;
        a.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        a.loadOp = to_vk(c.load);
        a.storeOp = to_vk(c.store);
        a.clearValue.color = {{c.clear.r, c.clear.g, c.clear.b, c.clear.a}};
        width = std::min(width, t->desc.width);
        height = std::min(height, t->desc.height);
    }
    VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    bool has_depth = false;
    if (desc.depth.texture.valid()) {
        VulkanTexture* t = device_.texture(desc.depth.texture);
        if (t != nullptr && t->image) {
            VkImageLayout layout = t->image->layout(t->base_mip, t->base_layer);
            if (layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL &&
                layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                transition(*t->image, t->base_mip, 1, t->base_layer, t->layer_count,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, desc.depth.load != LoadOp::Load);
                layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            }
            depth.imageView = t->single_view;
            depth.imageLayout = layout;
            depth.loadOp = to_vk(desc.depth.load);
            depth.storeOp = to_vk(desc.depth.store);
            if (layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
                // Read-only depth (DepthRead / ShaderRead): STORE would still count as a write
                // at the end of the pass, unsynchronized with the next transition. NONE leaves
                // the contents untouched without accessing them.
                depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                depth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
            }
            depth.clearValue.depthStencil = {desc.depth.clear_depth, 0};
            width = std::min(width, t->desc.width);
            height = std::min(height, t->desc.height);
            has_depth = true;
        }
    }
    if (width == ~0u) width = height = 1;
    if (desc.timing_slot < kMaxTimedPasses && timing_ != VK_NULL_HANDLE) {
        write_timestamp(desc.timing_slot * 2, false);
        timed_mask_ |= std::uint64_t{1} << desc.timing_slot;
        pass_timing_slot_ = desc.timing_slot;
    } else {
        pass_timing_slot_ = kNoTiming;
    }
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {width, height}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = color_count;
    ri.pColorAttachments = colors.data();
    ri.pDepthAttachment = has_depth ? &depth : nullptr;
    pass_debug_base_ = debug_depth_;
    pass_label_ = !desc.label.empty();
    if (pass_label_) begin_debug_label(desc.label);
    vkCmdBeginRendering(cb_, &ri);
    in_render_pass_ = true;
    pass_width_ = width;
    pass_height_ = height;
    pipeline_ = nullptr;
    reset_bindings();
    set_viewport({0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f});
    set_scissor({0, 0, width, height});
}

void VulkanCommandList::end_render_pass() {
    if (!in_render_pass_) return;
    // Groups pushed inside the pass close with it; the pass label after vkCmdEndRendering.
    while (debug_depth_ > pass_debug_base_ + (pass_label_ ? 1u : 0u)) pop_debug_group();
    vkCmdEndRendering(cb_);
    in_render_pass_ = false;
    if (pass_timing_slot_ != kNoTiming) write_timestamp(pass_timing_slot_ * 2 + 1, true);
    pass_timing_slot_ = kNoTiming;
    if (pass_label_ && debug_depth_ > pass_debug_base_) pop_debug_group();
    pass_label_ = false;
    pipeline_ = nullptr;
}

void VulkanCommandList::set_pipeline(GraphicsPipelineHandle handle) {
    const VulkanPipeline* p = device_.pipeline(handle);
    if (p == nullptr || !in_render_pass_) return;
    pipeline_ = p;
    vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_GRAPHICS, p->pipeline);
    if (p->depth_bias) vkCmdSetDepthBias(cb_, bias_constant_, bias_clamp_, bias_slope_);
    descriptors_dirty_ = true;
}

void VulkanCommandList::set_viewport(const Viewport& v) {
    if (!in_render_pass_) return;
    // Flipped: clip space +Y up as on Metal (README "Coordinate conventions").
    const VkViewport vp{v.x, v.y + v.height, v.width, -v.height, v.min_depth, v.max_depth};
    vkCmdSetViewport(cb_, 0, 1, &vp);
}

void VulkanCommandList::set_scissor(const ScissorRect& s) {
    if (!in_render_pass_) return;
    const VkRect2D rect{{std::max(s.x, 0), std::max(s.y, 0)}, {s.width, s.height}};
    vkCmdSetScissor(cb_, 0, 1, &rect);
}

void VulkanCommandList::set_vertex_buffer(std::uint32_t slot, BufferHandle handle, std::size_t offset) {
    const VulkanBuffer* b = device_.buffer(handle);
    if (b == nullptr || slot >= kMaxVertexBuffers) return;
    vertex_buffers_[slot] = b->buffer;
    vertex_offsets_[slot] = offset;
    vertex_dirty_ |= 1u << slot;
}

void VulkanCommandList::set_index_buffer(BufferHandle handle, IndexType type, std::size_t offset) {
    const VulkanBuffer* b = device_.buffer(handle);
    if (b == nullptr) return;
    index_buffer_ = b->buffer;
    index_offset_ = offset;
    index_type_ = type == IndexType::Uint16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
    index_dirty_ = true;
}

void VulkanCommandList::set_uniform_buffer(std::uint32_t slot, BufferHandle handle, std::size_t offset) {
    const VulkanBuffer* b = device_.buffer(handle);
    if (b == nullptr || slot >= kMaxUniformBuffers || offset >= b->size) return;
    uniforms_[slot] = {b->buffer, offset, std::min<VkDeviceSize>(b->size - offset, device_.max_uniform_range())};
    descriptors_dirty_ = true;
}

void VulkanCommandList::set_storage_buffer(std::uint32_t slot, BufferHandle handle, std::size_t offset) {
    const VulkanBuffer* b = device_.buffer(handle);
    if (b == nullptr || slot < kFirstStorageBufferSlot || slot >= kMaxStorageBufferSlots || offset >= b->size) return;
    storage_buffers_[slot] = {b->buffer, offset, b->size - offset};
    descriptors_dirty_ = true;
}

void VulkanCommandList::set_texture(std::uint32_t slot, TextureHandle handle) {
    const VulkanTexture* t = device_.texture(handle);
    if (t == nullptr || !t->image || slot >= kMaxTextures) return;
    VkImageLayout layout = t->image->layout(t->base_mip, t->base_layer);
    if (layout == VK_IMAGE_LAYOUT_UNDEFINED || layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ||
        layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL || layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
        layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
        // Not a readable layout: a missing barrier in the caller (validation reports it).
        layout = (t->image->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                                       : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    } else if (layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
        layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    }
    textures_[slot] = {VK_NULL_HANDLE, t->view, layout};
    descriptors_dirty_ = true;
}

void VulkanCommandList::set_sampler(std::uint32_t slot, SamplerHandle handle) {
    const VulkanSampler* s = device_.sampler(handle);
    if (s == nullptr || slot >= kMaxSamplers) return;
    samplers_[slot] = {s->sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    descriptors_dirty_ = true;
}

void VulkanCommandList::set_storage_texture(std::uint32_t slot, TextureHandle handle) {
    const VulkanTexture* t = device_.texture(handle);
    if (t == nullptr || !t->image || slot >= kMaxStorageTextureSlots) return;
    storage_textures_[slot] = {VK_NULL_HANDLE, t->single_view, VK_IMAGE_LAYOUT_GENERAL};
    descriptors_dirty_ = true;
}

void VulkanCommandList::set_depth_bias(float constant, float slope, float clamp) {
    bias_constant_ = constant;
    bias_slope_ = slope;
    bias_clamp_ = clamp;
    if (in_render_pass_ && pipeline_ != nullptr && pipeline_->depth_bias) {
        vkCmdSetDepthBias(cb_, constant, clamp, slope);
    }
}

// ---- Descriptors ----------------------------------------------------------------------------------

void VulkanCommandList::push_descriptors(VkPipelineBindPoint point, const PipelineLayout& layout) {
    if (layout.binding_count == 0) return;
    std::array<VkWriteDescriptorSet, kMaxPushBindings> writes{};
    std::array<VkDescriptorImageInfo, kMaxPushBindings> images{};
    std::array<VkDescriptorBufferInfo, kMaxPushBindings> buffers{};
    std::array<VkWriteDescriptorSetAccelerationStructureKHR, kMaxPushBindings> structures{};
    std::uint32_t n = 0;
    for (std::uint32_t i = 0; i < layout.binding_count; ++i) {
        const spirv::Binding& b = layout.bindings[i];
        VkWriteDescriptorSet& w = writes[n];
        w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = b.binding;
        w.descriptorCount = 1;
        bool missing = false;
        switch (b.kind) {
            case spirv::DescriptorKind::UniformBuffer: {
                buffers[n] = uniforms_[b.binding];
                if (buffers[n].buffer == VK_NULL_HANDLE) {
                    buffers[n] = device_.dummy_buffer();
                    buffers[n].range = std::min<VkDeviceSize>(65536, device_.max_uniform_range());
                    missing = true;
                }
                w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                w.pBufferInfo = &buffers[n];
                break;
            }
            case spirv::DescriptorKind::StorageBuffer: {
                buffers[n] = storage_buffers_[b.binding - kVulkanStorageBufferBindingOffset];
                if (buffers[n].buffer == VK_NULL_HANDLE) {
                    buffers[n] = device_.dummy_buffer();
                    missing = true;
                }
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w.pBufferInfo = &buffers[n];
                break;
            }
            case spirv::DescriptorKind::SampledImage: {
                const std::uint32_t slot = b.binding >= kVulkanHighTextureBindingOffset
                                               ? 16 + (b.binding - kVulkanHighTextureBindingOffset)
                                               : b.binding - kVulkanTextureBindingOffset;
                images[n] = textures_[slot];
                if (images[n].imageView == VK_NULL_HANDLE) {
                    images[n] = device_.dummy_image(b);
                    missing = true;
                }
                w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                w.pImageInfo = &images[n];
                break;
            }
            case spirv::DescriptorKind::StorageImage: {
                images[n] = storage_textures_[b.binding - kVulkanStorageTextureBindingOffset];
                if (images[n].imageView == VK_NULL_HANDLE) {
                    images[n] = device_.dummy_image(b);
                    missing = true;
                }
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                w.pImageInfo = &images[n];
                break;
            }
            case spirv::DescriptorKind::Sampler: {
                images[n] = samplers_[b.binding - kVulkanSamplerBindingOffset];
                if (images[n].sampler == VK_NULL_HANDLE) {
                    images[n] = {device_.dummy_sampler(), VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
                    missing = true;
                }
                w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
                w.pImageInfo = &images[n];
                break;
            }
            case spirv::DescriptorKind::AccelerationStructure: {
                const VkAccelerationStructureKHR as =
                    acceleration_structures_[b.binding - kVulkanStorageBufferBindingOffset];
                if (as == VK_NULL_HANDLE) {
                    missing = true;
                    continue;  // no dummy structure: leave the binding out (the dispatch is skipped)
                }
                structures[n] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
                structures[n].accelerationStructureCount = 1;
                structures[n].pAccelerationStructures = &acceleration_structures_[b.binding - kVulkanStorageBufferBindingOffset];
                w.pNext = &structures[n];
                w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                break;
            }
        }
        if (missing && !warned_missing_binding_) {
            ENGINE_LOG_DEBUG("Vulkan: binding {} is used by the pipeline but nothing is bound (dummy resource)",
                             b.binding);
            warned_missing_binding_ = true;
        }
        ++n;
    }
    if (n > 0) device_.cmd_push_descriptor_set(cb_, point, layout.layout, 0, n, writes.data());
}

void VulkanCommandList::flush_graphics() {
    if (vertex_dirty_ != 0) {
        for (std::uint32_t i = 0; i < kMaxVertexBuffers; ++i) {
            if ((vertex_dirty_ & (1u << i)) != 0 && vertex_buffers_[i] != VK_NULL_HANDLE) {
                vkCmdBindVertexBuffers(cb_, i, 1, &vertex_buffers_[i], &vertex_offsets_[i]);
            }
        }
        vertex_dirty_ = 0;
    }
    if (index_dirty_ && index_buffer_ != VK_NULL_HANDLE) {
        vkCmdBindIndexBuffer(cb_, index_buffer_, index_offset_, index_type_);
        index_dirty_ = false;
    }
    if (descriptors_dirty_ && pipeline_ != nullptr) {
        push_descriptors(VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_->layout);
        descriptors_dirty_ = false;
    }
}

bool VulkanCommandList::flush_compute() {
    if (!in_compute_pass_ || compute_pipeline_ == nullptr) return false;
    if (descriptors_dirty_) {
        for (std::uint32_t i = 0; i < compute_pipeline_->layout.binding_count; ++i) {
            const spirv::Binding& b = compute_pipeline_->layout.bindings[i];
            if (b.kind == spirv::DescriptorKind::AccelerationStructure &&
                acceleration_structures_[b.binding - kVulkanStorageBufferBindingOffset] == VK_NULL_HANDLE) {
                ENGINE_LOG_ERROR("Vulkan: dispatch skipped: acceleration structure binding {} is unbound", b.binding);
                return false;
            }
        }
        push_descriptors(VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline_->layout);
        descriptors_dirty_ = false;
    }
    return true;
}

// ---- Draws ------------------------------------------------------------------------------------------

void VulkanCommandList::draw(std::uint32_t vertex_count, std::uint32_t instance_count, std::uint32_t first_vertex,
                             std::uint32_t first_instance) {
    if (!in_render_pass_ || pipeline_ == nullptr) return;
    flush_graphics();
    vkCmdDraw(cb_, vertex_count, instance_count, first_vertex, first_instance);
}

void VulkanCommandList::draw_indexed(std::uint32_t index_count, std::uint32_t instance_count, std::uint32_t first_index,
                                     std::int32_t vertex_offset, std::uint32_t first_instance) {
    if (!in_render_pass_ || pipeline_ == nullptr || index_buffer_ == VK_NULL_HANDLE) return;
    flush_graphics();
    vkCmdDrawIndexed(cb_, index_count, instance_count, first_index, vertex_offset, first_instance);
}

void VulkanCommandList::draw_indexed_indirect(BufferHandle args, std::size_t offset) {
    const VulkanBuffer* b = device_.buffer(args);
    if (!in_render_pass_ || pipeline_ == nullptr || index_buffer_ == VK_NULL_HANDLE || b == nullptr) return;
    flush_graphics();
    vkCmdDrawIndexedIndirect(cb_, b->buffer, offset, 1, sizeof(DrawIndexedIndirectArgs));
}

void VulkanCommandList::draw_indirect(BufferHandle args, std::size_t offset) {
    const VulkanBuffer* b = device_.buffer(args);
    if (!in_render_pass_ || pipeline_ == nullptr || b == nullptr) return;
    flush_graphics();
    vkCmdDrawIndirect(cb_, b->buffer, offset, 1, sizeof(DrawIndirectArgs));
}

// ---- Compute ----------------------------------------------------------------------------------------

void VulkanCommandList::begin_compute_pass(std::string_view label, std::uint32_t timing_slot) {
    if (cb_ == VK_NULL_HANDLE) return;
    if (in_render_pass_) {
        ENGINE_LOG_ERROR("begin_compute_pass: a render pass is still open");
        end_render_pass();
    }
    if (in_compute_pass_) end_compute_pass();
    device_.flush_initial_layouts(*this);  // textures created since this command list began
    end_copies();
    if (timing_slot < kMaxTimedPasses && timing_ != VK_NULL_HANDLE) {
        write_timestamp(timing_slot * 2, false);
        timed_mask_ |= std::uint64_t{1} << timing_slot;
        pass_timing_slot_ = timing_slot;
    } else {
        pass_timing_slot_ = kNoTiming;
    }
    pass_debug_base_ = debug_depth_;
    pass_label_ = !label.empty();
    if (pass_label_) begin_debug_label(label);
    in_compute_pass_ = true;
    compute_pipeline_ = nullptr;
    reset_bindings();
}

void VulkanCommandList::end_compute_pass() {
    if (!in_compute_pass_) return;
    in_compute_pass_ = false;
    while (debug_depth_ > pass_debug_base_) pop_debug_group();  // inner groups and the pass label
    pass_label_ = false;
    if (pass_timing_slot_ != kNoTiming) write_timestamp(pass_timing_slot_ * 2 + 1, true);
    pass_timing_slot_ = kNoTiming;
    compute_pipeline_ = nullptr;
}

void VulkanCommandList::set_compute_pipeline(ComputePipelineHandle handle) {
    const VulkanComputePipeline* p = device_.compute_pipeline(handle);
    if (p == nullptr || !in_compute_pass_) return;
    compute_pipeline_ = p;
    vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
    descriptors_dirty_ = true;
}

void VulkanCommandList::dispatch(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    if (x == 0 || y == 0 || z == 0 || !flush_compute()) return;
    vkCmdDispatch(cb_, x, y, z);
}

void VulkanCommandList::dispatch_indirect(BufferHandle args, std::size_t offset) {
    const VulkanBuffer* b = device_.buffer(args);
    if (b == nullptr || !flush_compute()) return;
    vkCmdDispatchIndirect(cb_, b->buffer, offset);
}

// ---- Copies -----------------------------------------------------------------------------------------

void VulkanCommandList::generate_mips(TextureHandle handle) {
    VulkanTexture* t = device_.texture(handle);
    if (t == nullptr || !t->image || !outside_pass("generate_mips") || t->mip_count < 2) return;
    ImageState& img = *t->image;
    // The texture is in CopyDst; make sure every mip is (a fresh texture may still be Undefined).
    transition(img, t->base_mip, t->mip_count, t->base_layer, t->layer_count, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               false);
    std::int32_t w = static_cast<std::int32_t>(t->desc.width), h = static_cast<std::int32_t>(t->desc.height);
    std::int32_t d = t->desc.type == TextureType::Texture3D ? static_cast<std::int32_t>(t->desc.depth) : 1;
    for (std::uint32_t m = 1; m < t->mip_count; ++m) {
        const std::uint32_t src_mip = t->base_mip + m - 1;
        transition(img, src_mip, 1, t->base_layer, t->layer_count, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, false);
        const std::int32_t nw = std::max(w / 2, 1), nh = std::max(h / 2, 1), nd = std::max(d / 2, 1);
        VkImageBlit blit{};
        blit.srcSubresource = {img.aspect, src_mip, t->base_layer, t->layer_count};
        blit.srcOffsets[1] = {w, h, d};
        blit.dstSubresource = {img.aspect, src_mip + 1, t->base_layer, t->layer_count};
        blit.dstOffsets[1] = {nw, nh, nd};
        vkCmdBlitImage(cb_, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
        w = nw;
        h = nh;
        d = nd;
    }
    // Left in CopyDst, as on Metal.
    transition(img, t->base_mip, t->mip_count - 1, t->base_layer, t->layer_count, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               false);
}

void VulkanCommandList::copy_texture_to_buffer(TextureHandle src, BufferHandle dst, std::size_t dst_offset,
                                               std::size_t row_pitch) {
    VulkanTexture* t = device_.texture(src);
    const VulkanBuffer* b = device_.buffer(dst);
    if (t == nullptr || !t->image || b == nullptr || !outside_pass("copy_texture_to_buffer")) return;
    begin_copies();
    const std::uint32_t bpp = format_bytes_per_pixel(t->desc.format);
    const std::size_t needed = dst_offset + row_pitch * t->desc.height;
    if (bpp == 0 || needed > b->size || row_pitch < std::size_t{t->desc.width} * bpp || row_pitch % bpp != 0) {
        ENGINE_LOG_ERROR("copy_texture_to_buffer: destination buffer too small or bad row pitch");
        return;
    }
    if (t->image->layout(t->base_mip, t->base_layer) != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        transition(*t->image, t->base_mip, 1, t->base_layer, 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, false);
    }
    VkBufferImageCopy region{};
    region.bufferOffset = dst_offset;
    region.bufferRowLength = static_cast<std::uint32_t>(row_pitch / bpp);
    region.imageSubresource = {t->image->aspect, t->base_mip, t->base_layer, 1};
    region.imageExtent = {t->desc.width, t->desc.height, 1};
    vkCmdCopyImageToBuffer(cb_, t->image->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b->buffer, 1, &region);
}

void VulkanCommandList::copy_buffer(BufferHandle src, std::size_t src_offset, BufferHandle dst, std::size_t dst_offset,
                                    std::size_t size) {
    const VulkanBuffer* s = device_.buffer(src);
    const VulkanBuffer* d = device_.buffer(dst);
    if (s == nullptr || d == nullptr || size == 0 || !outside_pass("copy_buffer")) return;
    if (src_offset + size > s->size || dst_offset + size > d->size) {
        ENGINE_LOG_ERROR("copy_buffer: range out of bounds");
        return;
    }
    begin_copies();
    const VkBufferCopy region{src_offset, dst_offset, size};
    vkCmdCopyBuffer(cb_, s->buffer, d->buffer, 1, &region);
}

void VulkanCommandList::copy_buffer_to_texture(BufferHandle src, std::size_t src_offset, std::size_t row_pitch,
                                               TextureHandle dst, std::uint32_t mip, std::uint32_t layer,
                                               std::uint32_t y, std::uint32_t height) {
    const VulkanBuffer* s = device_.buffer(src);
    VulkanTexture* t = device_.texture(dst);
    if (s == nullptr || t == nullptr || !t->image || height == 0 || !outside_pass("copy_buffer_to_texture")) return;
    const TextureDesc& desc = t->desc;
    const std::uint32_t w = std::max(1u, desc.width >> mip), h = std::max(1u, desc.height >> mip);
    const FormatBlock block = format_block(desc.format);
    const std::size_t rows = (std::size_t{height} + block.height - 1) / block.height;
    if (mip >= t->mip_count || layer >= t->layer_count || y + height > h || y % block.height != 0 ||
        src_offset + row_pitch * rows > s->size || row_pitch % block.bytes != 0) {
        ENGINE_LOG_ERROR("copy_buffer_to_texture: region out of range");
        return;
    }
    begin_copies();
    const std::uint32_t image_mip = t->base_mip + mip, image_layer = t->base_layer + layer;
    if (t->image->layout(image_mip, image_layer) != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        transition(*t->image, image_mip, 1, image_layer, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, false);
    }
    VkBufferImageCopy region{};
    region.bufferOffset = src_offset;
    region.bufferRowLength = static_cast<std::uint32_t>(row_pitch / block.bytes * block.width);
    region.imageSubresource = {t->image->aspect, image_mip, image_layer, 1};
    region.imageOffset = {0, static_cast<std::int32_t>(y), 0};
    region.imageExtent = {w, height, 1};
    vkCmdCopyBufferToImage(cb_, s->buffer, t->image->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
}

void VulkanCommandList::upscale(UpscalerHandle, const UpscaleParams&) {
    if (!warned_upscale_) {
        ENGINE_LOG_ERROR("Vulkan: upscale() called, but the Vulkan backend has no temporal upscaler");
        warned_upscale_ = true;
    }
}

// ---- Debug labels -----------------------------------------------------------------------------------

void VulkanCommandList::begin_debug_label(std::string_view name) {
    if (debug_depth_ >= kMaxDebugDepth) return;
    if (device_.debug_labels()) {
        char buffer[96];
        const std::size_t n = std::min(name.size(), sizeof(buffer) - 1);
        std::memcpy(buffer, name.data(), n);
        buffer[n] = '\0';
        VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
        label.pLabelName = buffer;
        device_.cmd_begin_label(cb_, &label);
    }
    ++debug_depth_;
}

void VulkanCommandList::end_debug_label() {
    if (debug_depth_ == 0) return;
    --debug_depth_;
    if (device_.debug_labels()) device_.cmd_end_label(cb_);
}

void VulkanCommandList::push_debug_group(std::string_view name) {
    if (cb_ == VK_NULL_HANDLE) return;
    begin_debug_label(name);
}

void VulkanCommandList::pop_debug_group() {
    if (cb_ == VK_NULL_HANDLE || debug_depth_ == 0) return;
    // A group opened before the current pass cannot close inside it (it would cross the render
    // pass instance boundary); it closes when the pass ends.
    if ((in_render_pass_ || in_compute_pass_) && debug_depth_ <= pass_debug_base_ + (pass_label_ ? 1u : 0u)) return;
    end_debug_label();
}

}  // namespace engine::rhi::vulkan
