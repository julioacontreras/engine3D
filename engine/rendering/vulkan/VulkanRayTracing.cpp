// Vulkan backend: acceleration structures for inline ray queries (VK_KHR_acceleration_structure,
// VK_KHR_ray_query). Only active when Device::supports_ray_tracing() is true; MoltenVK has
// neither extension, so this path has not run on the development machine (see README).

#include <cstring>

#include "core/Log.h"
#include "rendering/vulkan/VulkanDevice.h"

namespace engine::rhi::vulkan {
namespace {

void as_barrier(VkCommandBuffer cb, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = src_stage;
    b.srcAccessMask = src_access;
    b.dstStageMask = dst_stage;
    b.dstAccessMask = dst_access;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &dep);
}

}  // namespace

AccelerationStructureHandle VulkanDevice::create_bottom_level(const BottomLevelDesc& desc) {
    if (!ray_tracing_ || desc.geometry_count == 0 || desc.geometries == nullptr) return {};
    VulkanAccelerationStructure entry;
    std::vector<std::uint32_t> primitive_counts;
    for (std::uint32_t i = 0; i < desc.geometry_count; ++i) {
        const RayTracingGeometry& g = desc.geometries[i];
        const VulkanBuffer* vb = buffers_.get(g.vertex_buffer);
        const VulkanBuffer* ib = buffers_.get(g.index_buffer);
        if (vb == nullptr || ib == nullptr || vb->address == 0 || ib->address == 0 || g.triangle_count == 0 ||
            g.vertex_stride < 12 || g.index_offset % 4 != 0 ||
            g.index_offset + std::size_t{g.triangle_count} * 12 > ib->size ||
            g.vertex_offset + std::size_t{g.vertex_count} * g.vertex_stride > vb->size) {
            ENGINE_LOG_ERROR("Vulkan: acceleration structure '{}': geometry {} is invalid", desc.debug_name, i);
            return {};
        }
        VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        // Non-opaque geometry: candidates reach the shader once each (as Metal's
        // allowDuplicateIntersectionFunctionInvocation = NO).
        geo.flags = g.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
        auto& tri = geo.geometry.triangles;
        tri = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
        tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        tri.vertexData.deviceAddress = vb->address + g.vertex_offset;
        tri.vertexStride = g.vertex_stride;
        tri.maxVertex = g.vertex_count > 0 ? g.vertex_count - 1 : 0;
        tri.indexType = VK_INDEX_TYPE_UINT32;
        tri.indexData.deviceAddress = ib->address + g.index_offset;
        entry.geometries.push_back(geo);
        VkAccelerationStructureBuildRangeInfoKHR range{};
        range.primitiveCount = g.triangle_count;
        entry.ranges.push_back(range);
        primitive_counts.push_back(g.triangle_count);
    }
    VkAccelerationStructureBuildGeometryInfoKHR build{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.geometryCount = desc.geometry_count;
    build.pGeometries = entry.geometries.data();
    VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    get_as_build_sizes(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, primitive_counts.data(),
                       &sizes);
    VulkanBuffer storage, scratch;
    if (!create_vk_buffer(sizes.accelerationStructureSize,
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                              VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                          MemoryType::GpuOnly, storage, desc.debug_name) ||
        !create_vk_buffer(std::max<VkDeviceSize>(sizes.buildScratchSize, 256),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                          MemoryType::GpuOnly, scratch, "Acceleration structure scratch")) {
        if (storage.buffer != VK_NULL_HANDLE) vmaDestroyBuffer(allocator_, storage.buffer, storage.allocation);
        return {};
    }
    VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    ci.buffer = storage.buffer;
    ci.size = sizes.accelerationStructureSize;
    ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (create_as(device_, &ci, nullptr, &entry.structure) != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: acceleration structure '{}' creation failed", desc.debug_name);
        vmaDestroyBuffer(allocator_, storage.buffer, storage.allocation);
        vmaDestroyBuffer(allocator_, scratch.buffer, scratch.allocation);
        return {};
    }
    VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    ai.accelerationStructure = entry.structure;
    entry.address = get_as_address(device_, &ai);
    entry.buffer = storage.buffer;
    entry.allocation = storage.allocation;
    entry.scratch = scratch.buffer;
    entry.scratch_allocation = scratch.allocation;
    entry.scratch_address = scratch.address;
    entry.bytes = sizes.accelerationStructureSize;
    return acceleration_structures_.insert(std::move(entry));
}

AccelerationStructureHandle VulkanDevice::create_top_level(const TopLevelDesc& desc) {
    if (!ray_tracing_ || desc.max_instances == 0) return {};
    VulkanAccelerationStructure entry;
    entry.top_level = true;
    entry.max_instances = desc.max_instances;
    entry.bottom_levels.resize(desc.bottom_level_count);
    for (std::uint32_t i = 0; i < desc.bottom_level_count; ++i) {
        const VulkanAccelerationStructure* b = acceleration_structures_.get(desc.bottom_levels[i]);
        if (b == nullptr || b->top_level) {
            ENGINE_LOG_ERROR("Vulkan: top-level structure '{}': bottom-level structure {} is invalid",
                             desc.debug_name, i);
            return {};
        }
        entry.bottom_levels[i] = b->address;
    }
    const VkDeviceSize region = VkDeviceSize{desc.max_instances} * sizeof(VkAccelerationStructureInstanceKHR);
    VulkanBuffer instances;
    if (!create_vk_buffer(region * frames_in_flight_,
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                              VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                          MemoryType::Upload, instances, "Top-level instances")) {
        return {};
    }
    VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geo.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    geo.geometry.instances.data.deviceAddress = instances.address;
    VkAccelerationStructureBuildGeometryInfoKHR build{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.geometryCount = 1;
    build.pGeometries = &geo;
    VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    get_as_build_sizes(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &desc.max_instances, &sizes);
    VulkanBuffer storage, scratch;
    if (!create_vk_buffer(sizes.accelerationStructureSize,
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                              VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                          MemoryType::GpuOnly, storage, desc.debug_name) ||
        !create_vk_buffer(std::max<VkDeviceSize>(sizes.buildScratchSize, 256),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                          MemoryType::GpuOnly, scratch, "Top-level scratch")) {
        vmaDestroyBuffer(allocator_, instances.buffer, instances.allocation);
        if (storage.buffer != VK_NULL_HANDLE) vmaDestroyBuffer(allocator_, storage.buffer, storage.allocation);
        return {};
    }
    VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    ci.buffer = storage.buffer;
    ci.size = sizes.accelerationStructureSize;
    ci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    if (create_as(device_, &ci, nullptr, &entry.structure) != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: top-level structure '{}' creation failed", desc.debug_name);
        vmaDestroyBuffer(allocator_, instances.buffer, instances.allocation);
        vmaDestroyBuffer(allocator_, storage.buffer, storage.allocation);
        vmaDestroyBuffer(allocator_, scratch.buffer, scratch.allocation);
        return {};
    }
    entry.buffer = storage.buffer;
    entry.allocation = storage.allocation;
    entry.scratch = scratch.buffer;
    entry.scratch_allocation = scratch.allocation;
    entry.scratch_address = scratch.address;
    entry.instances = instances.buffer;
    entry.instances_allocation = instances.allocation;
    entry.instances_mapped = instances.mapped;
    entry.instances_address = instances.address;
    entry.bytes = sizes.accelerationStructureSize;
    return acceleration_structures_.insert(std::move(entry));
}

std::uint64_t VulkanDevice::acceleration_structure_bytes(AccelerationStructureHandle h) const {
    const VulkanAccelerationStructure* a = acceleration_structures_.get(h);
    return a != nullptr ? a->bytes : 0;
}

void VulkanDevice::destroy(AccelerationStructureHandle h) {
    VulkanAccelerationStructure dead;
    if (!acceleration_structures_.remove(h, dead)) return;
    defer(Garbage::Kind::AccelerationStructure, handle_bits(dead.structure));
    defer(Garbage::Kind::Buffer, handle_bits(dead.buffer), dead.allocation);
    defer(Garbage::Kind::Buffer, handle_bits(dead.scratch), dead.scratch_allocation);
    defer(Garbage::Kind::Buffer, handle_bits(dead.instances), dead.instances_allocation);
}

void VulkanCommandList::build_bottom_level(AccelerationStructureHandle handle) {
    VulkanAccelerationStructure* a = device_.acceleration_structure(handle);
    if (a == nullptr || a->top_level || a->geometries.empty() || !outside_pass("build_bottom_level")) return;
    end_copies();  // the geometry may have just been copied
    VkAccelerationStructureBuildGeometryInfoKHR build{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.dstAccelerationStructure = a->structure;
    build.geometryCount = static_cast<std::uint32_t>(a->geometries.size());
    build.pGeometries = a->geometries.data();
    build.scratchData.deviceAddress = a->scratch_address;
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = a->ranges.data();
    // The geometry was written by earlier copies (uploads) of this or earlier submissions.
    as_barrier(cb_, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
               VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT);
    device_.cmd_build_as(cb_, 1, &build, &ranges);
    as_barrier(cb_, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
               VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
               VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    // The scratch buffer goes once this command list has run (deferred destruction).
    device_.defer(VulkanDevice::Garbage::Kind::Buffer, handle_bits(a->scratch), a->scratch_allocation);
    a->scratch = VK_NULL_HANDLE;
    a->scratch_allocation = VK_NULL_HANDLE;
    a->geometries.clear();
    a->ranges.clear();
    a->built = true;
}

void VulkanCommandList::build_top_level(AccelerationStructureHandle handle,
                                        std::span<const RayTracingInstance> instances) {
    VulkanAccelerationStructure* a = device_.acceleration_structure(handle);
    if (a == nullptr || !a->top_level || a->instances_mapped == nullptr || !outside_pass("build_top_level")) return;
    end_copies();
    const std::size_t region = std::size_t{a->max_instances} * sizeof(VkAccelerationStructureInstanceKHR);
    const std::size_t offset = std::size_t{frame_slot_} * region;
    auto* out = reinterpret_cast<VkAccelerationStructureInstanceKHR*>(static_cast<std::uint8_t*>(a->instances_mapped) +
                                                                      offset);
    std::uint32_t count = 0;
    for (const RayTracingInstance& in : instances) {
        if (count >= a->max_instances) break;
        if (in.blas_index >= a->bottom_levels.size() || a->bottom_levels[in.blas_index] == 0) continue;
        VkAccelerationStructureInstanceKHR& d = out[count++];
        std::memcpy(d.transform.matrix, in.transform.data(), sizeof(float) * 12);  // row-major 3x4, as here
        d.instanceCustomIndex = in.user_id & 0xFFFFFF;
        d.mask = in.mask;
        d.instanceShaderBindingTableRecordOffset = 0;
        d.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        d.accelerationStructureReference = a->bottom_levels[in.blas_index];
    }
    VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geo.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    geo.geometry.instances.data.deviceAddress = a->instances_address + offset;
    VkAccelerationStructureBuildGeometryInfoKHR build{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.dstAccelerationStructure = a->structure;
    build.geometryCount = 1;
    build.pGeometries = &geo;
    build.scratchData.deviceAddress = a->scratch_address;
    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = count;
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
    // Earlier ray queries (the previous frame) read the structure this build rewrites.
    as_barrier(cb_, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
               VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
               VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
               VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    device_.cmd_build_as(cb_, 1, &build, &ranges);
    as_barrier(cb_, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
               VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    a->built = true;
}

void VulkanCommandList::set_acceleration_structure(std::uint32_t slot, AccelerationStructureHandle handle) {
    const VulkanAccelerationStructure* a = device_.acceleration_structure(handle);
    if (a == nullptr || !a->top_level || !in_compute_pass_ || slot < kFirstStorageBufferSlot ||
        slot >= kMaxStorageBufferSlots) {
        return;
    }
    acceleration_structures_[slot] = a->structure;
    descriptors_dirty_ = true;
}

}  // namespace engine::rhi::vulkan
