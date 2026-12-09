// Vulkan backend: shader libraries (SPIR-V modules + reflection) and pipelines.
//
// Thread safety: these functions may run on the shader hot reload worker. Vulkan object
// creation is thread-safe per device (the pipeline cache is internally synchronized); the
// pools are guarded by shader_mutex_, held only around pool access.

#include <cstring>
#include <fstream>

#include "core/Log.h"
#include "rendering/vulkan/VulkanDevice.h"

namespace engine::rhi::vulkan {
namespace {

bool read_words(const std::filesystem::path& path, std::vector<std::uint32_t>& words, std::string& error) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        error = "cannot open file";
        return false;
    }
    const std::streamsize size = file.tellg();
    if (size <= 0 || size % 4 != 0) {
        error = "not a SPIR-V binary (size)";
        return false;
    }
    words.resize(static_cast<std::size_t>(size) / 4);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(words.data()), size);
    if (!file) {
        error = "read failed";
        return false;
    }
    return true;
}

// The RHI's binding ranges (Types.h): which descriptor kinds may live at a binding.
bool binding_matches_slot(const spirv::Binding& b) {
    const std::uint32_t n = b.binding;
    switch (b.kind) {
        case spirv::DescriptorKind::UniformBuffer: return n < kMaxUniformBuffers;
        case spirv::DescriptorKind::SampledImage:
            return (n >= kVulkanTextureBindingOffset && n < kVulkanSamplerBindingOffset) ||
                   (n >= kVulkanHighTextureBindingOffset && n < kVulkanHighTextureBindingOffset + (kMaxTextures - 16));
        case spirv::DescriptorKind::Sampler:
            return n >= kVulkanSamplerBindingOffset && n < kVulkanSamplerBindingOffset + kMaxSamplers;
        case spirv::DescriptorKind::StorageImage:
            return n >= kVulkanStorageTextureBindingOffset &&
                   n < kVulkanStorageTextureBindingOffset + kMaxStorageTextureSlots;
        case spirv::DescriptorKind::StorageBuffer:
        case spirv::DescriptorKind::AccelerationStructure:
            return n >= kVulkanStorageBufferBindingOffset + kFirstStorageBufferSlot &&
                   n < kVulkanStorageBufferBindingOffset + kMaxStorageBufferSlots;
    }
    return false;
}

VkDescriptorType descriptor_type(spirv::DescriptorKind k) {
    switch (k) {
        case spirv::DescriptorKind::UniformBuffer: return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        case spirv::DescriptorKind::StorageBuffer: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        case spirv::DescriptorKind::SampledImage: return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        case spirv::DescriptorKind::StorageImage: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        case spirv::DescriptorKind::Sampler: return VK_DESCRIPTOR_TYPE_SAMPLER;
        case spirv::DescriptorKind::AccelerationStructure: return VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    }
    return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
}

}  // namespace

ShaderLibraryHandle VulkanDevice::insert_library(VkShaderModule module, std::shared_ptr<const spirv::Module> reflection,
                                                 std::string name) {
    std::lock_guard lock(shader_mutex_);
    return libraries_.insert(VulkanShaderLibrary{module, std::move(reflection), std::move(name)});
}

ShaderLibraryHandle VulkanDevice::create_library(std::span<const std::uint32_t> words, std::string name) {
    auto reflection = std::make_shared<spirv::Module>();
    std::string error;
    if (!spirv::reflect(words, *reflection, error)) {
        ENGINE_LOG_ERROR("Vulkan: shader library '{}': {}", name, error);
        return {};
    }
    for (const std::string& cap : reflection->capabilities) {
        if ((cap == "RayQueryKHR" || cap == "RayTracingKHR") && !ray_tracing_) {
            // The module would need a feature this device does not have; the renderers check
            // supports_ray_tracing() and do without (light probes off).
            ENGINE_LOG_INFO("Vulkan: shader library '{}' needs ray queries, which this device lacks; not loaded",
                            name);
            return {};
        }
    }
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = words.size() * 4;
    ci.pCode = words.data();
    VkShaderModule module = VK_NULL_HANDLE;
    const VkResult r = vkCreateShaderModule(device_, &ci, nullptr, &module);
    if (r != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: shader module '{}' creation failed ({})", name, vk_result_name(r));
        return {};
    }
    name_object(VK_OBJECT_TYPE_SHADER_MODULE, handle_bits(module), name);
    return insert_library(module, std::move(reflection), std::move(name));
}

ShaderLibraryHandle VulkanDevice::load_shader_library(std::string_view name) {
    const std::filesystem::path path = shader_dir_ / (std::string(name) + ".spv");
    std::vector<std::uint32_t> words;
    std::string error;
    if (!read_words(path, words, error)) {
        ENGINE_LOG_ERROR("Vulkan: shader '{}' not found or unreadable ({}: {})", name, path.string(), error);
        return {};
    }
    ENGINE_LOG_DEBUG("Vulkan: loaded shader library {}", path.string());
    return create_library(words, std::string(name));
}

ShaderLibraryHandle VulkanDevice::load_shader_library_file(const std::filesystem::path& path) {
    std::vector<std::uint32_t> words;
    std::string error;
    if (!read_words(path, words, error)) {
        ENGINE_LOG_ERROR("Vulkan: loading {} failed: {}", path.string(), error);
        return {};
    }
    return create_library(words, path.stem().string());
}

bool VulkanDevice::library_object(ShaderLibraryHandle h, VkShaderModule& module,
                                  std::shared_ptr<const spirv::Module>& reflection, std::string* name) {
    std::lock_guard lock(shader_mutex_);
    const VulkanShaderLibrary* lib = libraries_.get(h);
    if (lib == nullptr) return false;
    // The module may be destroyed while a pipeline is created from it on another thread:
    // module destruction is deferred, so the handle stays valid for this call.
    module = lib->module;
    reflection = lib->reflection;
    if (name != nullptr) *name = lib->name;
    return true;
}

void VulkanDevice::destroy(ShaderLibraryHandle h) {
    VulkanShaderLibrary dead;
    {
        std::lock_guard lock(shader_mutex_);
        if (!libraries_.remove(h, dead)) return;
    }
    defer(Garbage::Kind::Module, handle_bits(dead.module));
}

bool VulkanDevice::create_layout(const std::vector<spirv::Binding>& bindings, VkShaderStageFlags stages,
                                 PipelineLayout& out, std::string_view name) {
    if (bindings.size() > kMaxPushBindings) {
        ENGINE_LOG_ERROR("Vulkan: pipeline '{}' uses {} bindings (at most {})", name, bindings.size(), kMaxPushBindings);
        return false;
    }
    std::array<VkDescriptorSetLayoutBinding, kMaxPushBindings> vk_bindings{};
    std::uint32_t n = 0;
    for (const spirv::Binding& b : bindings) {
        if (b.set != 0 || b.count != 1 || !binding_matches_slot(b)) {
            ENGINE_LOG_ERROR("Vulkan: pipeline '{}': binding {} (set {}, count {}) does not fit the RHI's binding "
                             "model (Types.h)",
                             name, b.binding, b.set, b.count);
            return false;
        }
        VkDescriptorSetLayoutBinding& v = vk_bindings[n];
        v.binding = b.binding;
        v.descriptorType = descriptor_type(b.kind);
        v.descriptorCount = 1;
        v.stageFlags = stages;
        out.bindings[n] = b;
        ++n;
    }
    out.binding_count = n;
    VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    si.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    si.bindingCount = n;
    si.pBindings = vk_bindings.data();
    VkResult r = vkCreateDescriptorSetLayout(device_, &si, nullptr, &out.set_layout);
    if (r != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: pipeline '{}': descriptor set layout creation failed ({}; {} bindings)", name,
                         vk_result_name(r), n);
        return false;
    }
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 1;
    li.pSetLayouts = &out.set_layout;
    r = vkCreatePipelineLayout(device_, &li, nullptr, &out.layout);
    if (r != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(device_, out.set_layout, nullptr);
        out.set_layout = VK_NULL_HANDLE;
        ENGINE_LOG_ERROR("Vulkan: pipeline '{}': pipeline layout creation failed ({})", name, vk_result_name(r));
        return false;
    }
    return true;
}

GraphicsPipelineHandle VulkanDevice::create_graphics_pipeline(const GraphicsPipelineDesc& desc) {
    struct Stage {
        VkShaderModule module = VK_NULL_HANDLE;
        std::shared_ptr<const spirv::Module> reflection;
        const spirv::EntryPoint* entry = nullptr;
        std::string entry_name;
    };
    auto stage = [&](const ShaderStageDesc& s, Stage& out) {
        std::string lib_name;
        if (!library_object(s.library, out.module, out.reflection, &lib_name)) return false;
        out.entry = out.reflection->find(s.entry_point);
        if (out.entry == nullptr) {
            ENGINE_LOG_ERROR("Vulkan: entry point '{}' not found in shader library '{}'", s.entry_point, lib_name);
            return false;
        }
        out.entry_name = std::string(s.entry_point);
        return true;
    };
    Stage vs, fs;
    const bool depth_only = !desc.fragment.library.valid();
    if (!stage(desc.vertex, vs) || (!depth_only && !stage(desc.fragment, fs))) {
        ENGINE_LOG_ERROR("Vulkan: pipeline '{}' is missing shaders", desc.debug_name);
        return {};
    }
    std::vector<spirv::Binding> bindings = vs.entry->bindings;
    std::string error;
    if (!depth_only && !spirv::merge_bindings(bindings, fs.entry->bindings, error)) {
        ENGINE_LOG_ERROR("Vulkan: pipeline '{}': {}", desc.debug_name, error);
        return {};
    }
    VulkanPipeline p;
    if (!create_layout(bindings, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, p.layout,
                       desc.debug_name)) {
        return {};
    }

    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs.module;
    stages[0].pName = vs.entry_name.c_str();
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs.module;
    stages[1].pName = fs.entry_name.c_str();

    const VertexLayout& vl = desc.vertex_layout;
    std::array<VkVertexInputBindingDescription, kMaxVertexBuffers> vbs{};
    std::array<VkVertexInputAttributeDescription, kMaxVertexAttributes> attrs{};
    const std::uint32_t buffer_count = std::min(vl.buffer_count, kMaxVertexBuffers);
    const std::uint32_t attribute_count = std::min(vl.attribute_count, kMaxVertexAttributes);
    for (std::uint32_t b = 0; b < buffer_count; ++b) {
        vbs[b].binding = b;
        vbs[b].stride = vl.buffers[b].stride;
        vbs[b].inputRate = vl.buffers[b].step_rate == VertexStepRate::PerInstance ? VK_VERTEX_INPUT_RATE_INSTANCE
                                                                                   : VK_VERTEX_INPUT_RATE_VERTEX;
    }
    for (std::uint32_t i = 0; i < attribute_count; ++i) {
        const VertexAttribute& a = vl.attributes[i];
        attrs[i].location = a.location;
        attrs[i].binding = a.buffer_slot;
        attrs[i].format = to_vk_vertex(a.format);
        attrs[i].offset = a.offset;
        if (attrs[i].format == VK_FORMAT_UNDEFINED || a.buffer_slot >= buffer_count) {
            ENGINE_LOG_ERROR("Vulkan: pipeline '{}': bad vertex attribute {}", desc.debug_name, a.location);
            defer_layout(p.layout);
            return {};
        }
    }
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = attribute_count > 0 ? buffer_count : 0;
    vi.pVertexBindingDescriptions = vbs.data();
    vi.vertexAttributeDescriptionCount = attribute_count;
    vi.pVertexAttributeDescriptions = attrs.data();

    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = to_vk(desc.topology);

    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    // The viewport is flipped (negative height, set_viewport), so clip space is +Y up as on
    // Metal and the counter-clockwise front face means the same on both APIs.
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = desc.cull_mode == CullMode::None    ? VK_CULL_MODE_NONE
                  : desc.cull_mode == CullMode::Front ? VK_CULL_MODE_FRONT_BIT
                                                      : VK_CULL_MODE_BACK_BIT;
    rs.frontFace =
        desc.front_face == FrontFace::CounterClockwise ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    rs.depthBiasEnable = desc.depth_bias ? VK_TRUE : VK_FALSE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    // Metal writes depth with test = false (compare Always); Vulkan needs the test enabled to write.
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    const bool has_depth = desc.depth_format != Format::Undefined;
    ds.depthTestEnable = has_depth && (desc.depth.test || desc.depth.write) ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = has_depth && desc.depth.write ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = desc.depth.test ? to_vk(desc.depth.compare) : VK_COMPARE_OP_ALWAYS;

    std::array<VkPipelineColorBlendAttachmentState, kMaxColorTargets> blends{};
    std::array<VkFormat, kMaxColorTargets> color_formats{};
    const std::uint32_t color_count = std::min(desc.color_count, kMaxColorTargets);
    for (std::uint32_t i = 0; i < color_count; ++i) {
        const BlendState& b = desc.blend[i];
        VkPipelineColorBlendAttachmentState& a = blends[i];
        a.blendEnable = b.enable ? VK_TRUE : VK_FALSE;
        a.srcColorBlendFactor = to_vk(b.src_color);
        a.dstColorBlendFactor = to_vk(b.dst_color);
        a.colorBlendOp = to_vk(b.color_op);
        a.srcAlphaBlendFactor = to_vk(b.src_alpha);
        a.dstAlphaBlendFactor = to_vk(b.dst_alpha);
        a.alphaBlendOp = to_vk(b.alpha_op);
        a.colorWriteMask = static_cast<VkColorComponentFlags>(b.write_mask & 0xF);
        color_formats[i] = to_vk(desc.color_formats[i]);
    }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = color_count;
    cb.pAttachments = blends.data();

    std::array<VkDynamicState, 3> dynamic = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                             VK_DYNAMIC_STATE_DEPTH_BIAS};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = desc.depth_bias ? 3 : 2;
    dyn.pDynamicStates = dynamic.data();

    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = color_count;
    ri.pColorAttachmentFormats = color_formats.data();
    ri.depthAttachmentFormat = has_depth ? to_vk(desc.depth_format) : VK_FORMAT_UNDEFINED;

    VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pi.pNext = &ri;
    pi.stageCount = depth_only ? 1 : 2;
    pi.pStages = stages.data();
    pi.pVertexInputState = &vi;
    pi.pInputAssemblyState = &ia;
    pi.pViewportState = &vp;
    pi.pRasterizationState = &rs;
    pi.pMultisampleState = &ms;
    pi.pDepthStencilState = &ds;
    pi.pColorBlendState = &cb;
    pi.pDynamicState = &dyn;
    pi.layout = p.layout.layout;
    const VkResult r = vkCreateGraphicsPipelines(device_, pipeline_cache_, 1, &pi, nullptr, &p.pipeline);
    if (r != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: pipeline '{}' creation failed ({})", desc.debug_name, vk_result_name(r));
        defer_layout(p.layout);
        return {};
    }
    name_object(VK_OBJECT_TYPE_PIPELINE, handle_bits(p.pipeline), desc.debug_name);
    p.depth_bias = desc.depth_bias;
    std::lock_guard lock(shader_mutex_);
    return pipelines_.insert(std::move(p));
}

ComputePipelineHandle VulkanDevice::create_compute_pipeline(const ComputePipelineDesc& desc) {
    VkShaderModule module = VK_NULL_HANDLE;
    std::shared_ptr<const spirv::Module> reflection;
    std::string lib_name;
    if (!library_object(desc.compute.library, module, reflection, &lib_name)) {
        ENGINE_LOG_ERROR("Vulkan: compute pipeline '{}' has no shader library", desc.debug_name);
        return {};
    }
    const spirv::EntryPoint* entry = reflection->find(desc.compute.entry_point);
    if (entry == nullptr) {
        ENGINE_LOG_ERROR("Vulkan: entry point '{}' not found in shader library '{}'", desc.compute.entry_point,
                         lib_name);
        return {};
    }
    if (entry->local_size != desc.thread_group_size) {
        ENGINE_LOG_WARN("Vulkan: compute pipeline '{}': thread group size {}x{}x{} differs from the shader's "
                        "[numthreads({}, {}, {})] (the shader's is used)",
                        desc.debug_name, desc.thread_group_size[0], desc.thread_group_size[1],
                        desc.thread_group_size[2], entry->local_size[0], entry->local_size[1], entry->local_size[2]);
    }
    VulkanComputePipeline p;
    if (!create_layout(entry->bindings, VK_SHADER_STAGE_COMPUTE_BIT, p.layout, desc.debug_name)) return {};
    const std::string entry_name(desc.compute.entry_point);
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = entry_name.c_str();
    ci.layout = p.layout.layout;
    const VkResult r = vkCreateComputePipelines(device_, pipeline_cache_, 1, &ci, nullptr, &p.pipeline);
    if (r != VK_SUCCESS) {
        ENGINE_LOG_ERROR("Vulkan: compute pipeline '{}' creation failed ({})", desc.debug_name, vk_result_name(r));
        defer_layout(p.layout);
        return {};
    }
    name_object(VK_OBJECT_TYPE_PIPELINE, handle_bits(p.pipeline), desc.debug_name);
    std::lock_guard lock(shader_mutex_);
    return compute_pipelines_.insert(std::move(p));
}

void VulkanDevice::destroy(GraphicsPipelineHandle h) {
    VulkanPipeline dead;
    {
        std::lock_guard lock(shader_mutex_);
        if (!pipelines_.remove(h, dead)) return;
    }
    defer(Garbage::Kind::Pipeline, handle_bits(dead.pipeline));
    defer_layout(dead.layout);
}

void VulkanDevice::destroy(ComputePipelineHandle h) {
    VulkanComputePipeline dead;
    {
        std::lock_guard lock(shader_mutex_);
        if (!compute_pipelines_.remove(h, dead)) return;
    }
    defer(Garbage::Kind::Pipeline, handle_bits(dead.pipeline));
    defer_layout(dead.layout);
}

}  // namespace engine::rhi::vulkan
