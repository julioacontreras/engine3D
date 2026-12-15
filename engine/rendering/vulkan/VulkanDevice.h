#pragma once

// Vulkan backend internals (rendering/rhi/Device.h). Included only by the .cpp files of
// engine/rendering/vulkan/; no Vulkan type leaves this folder.
//
// Mapping (engine/rendering/README.md "Vulkan backend" has the full rationale):
// - Vulkan 1.3 with dynamic rendering, synchronization2 and timeline semaphores, plus
//   VK_KHR_push_descriptor (core in 1.4). Memory through the Vulkan Memory Allocator (VMA).
// - Bindings: one push-descriptor set layout per pipeline with only the bindings its
//   shaders use (SPIR-V reflection, SpirvReflection.h). The command list keeps the bound
//   resources per slot and pushes the pipeline's bindings before a draw or dispatch when any
//   changed. Unbound bindings get small dummy resources.
// - Image layouts are tracked per subresource on the CPU at record time (submission order is
//   record order on the main queue), so barrier() uses the tracked layout as the old layout
//   and only trusts the caller's `before` when it is Undefined (discard, aliasing).
// - Frames in flight: a fence, a command pool and an acquire semaphore per frame slot;
//   render-finished semaphores per swapchain image. Destruction is deferred until the frames
//   (and background tickets) that may use an object have completed.

#if !defined(VK_ENABLE_BETA_EXTENSIONS)
#define VK_ENABLE_BETA_EXTENSIONS  // VK_KHR_portability_subset features (MoltenVK)
#endif
#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#include "rendering/rhi/Device.h"
#include "rendering/rhi/HandlePool.h"
#include "rendering/vulkan/SpirvReflection.h"

// VMA is configured in VulkanMemory.cpp (VMA_IMPLEMENTATION); everyone else sees declarations.
#include "vk_mem_alloc.h"

namespace engine::rhi::vulkan {

constexpr std::size_t kUniformAlignment = 256;

// Non-dispatchable handles are pointers on 64-bit platforms and uint64_t on 32-bit ones.
template <typename T>
std::uint64_t handle_bits(T h) {
    if constexpr (std::is_pointer_v<T>) {
        return reinterpret_cast<std::uint64_t>(h);
    } else {
        return static_cast<std::uint64_t>(h);
    }
}
template <typename T>
T from_bits(std::uint64_t v) {
    if constexpr (std::is_pointer_v<T>) {
        return reinterpret_cast<T>(v);
    } else {
        return static_cast<T>(v);
    }
}
constexpr std::uint32_t kMaxPushBindings = 64;  // per pipeline (bindings 0..83 exist, few are used)
constexpr std::uint32_t kMaxStorageTextureSlots = 16;
constexpr std::uint64_t kBackgroundSlots = 16;

// ---- Conversions (VulkanFormats.cpp) ---------------------------------------------------------
VkFormat to_vk(Format f);
VkFormat to_vk_vertex(Format f);
VkCompareOp to_vk(CompareOp op);
VkBlendFactor to_vk(BlendFactor f);
VkBlendOp to_vk(BlendOp op);
VkSamplerAddressMode to_vk(AddressMode m);
VkPrimitiveTopology to_vk(PrimitiveTopology t);
VkAttachmentLoadOp to_vk(LoadOp op);
VkAttachmentStoreOp to_vk(StoreOp op);
VkImageViewType to_vk_view(TextureType t, std::uint32_t layers);
const char* vk_result_name(VkResult r);

// ---- Pool entries ----------------------------------------------------------------------------

struct VulkanBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    MemoryType memory = MemoryType::GpuOnly;
    std::size_t size = 0;
    void* mapped = nullptr;
    VkDeviceAddress address = 0;  // AccelerationStructureInput buffers
};

// A VkImage and its per-subresource layouts, shared by a texture and its views.
struct ImageState {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;  // null: swapchain image or placed in a heap
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    std::uint32_t mips = 1;
    std::uint32_t layers = 1;
    bool owned = true;  // false for swapchain images
    std::vector<VkImageLayout> layouts;  // [layer * mips + mip]

    VkImageLayout layout(std::uint32_t mip, std::uint32_t layer) const { return layouts[layer * mips + mip]; }
};

struct VulkanTexture {
    std::shared_ptr<ImageState> image;
    VkImageView view = VK_NULL_HANDLE;         // sampled view (whole range, the texture's type)
    VkImageView single_view = VK_NULL_HANDLE;  // base mip only (storage writes, attachments); may equal view
    TextureDesc desc;                          // views: size of the base mip, their own type
    std::uint32_t base_mip = 0, mip_count = 1, base_layer = 0, layer_count = 1;
    bool is_view = false;
};

struct VulkanSampler {
    VkSampler sampler = VK_NULL_HANDLE;
};

struct VulkanShaderLibrary {
    VkShaderModule module = VK_NULL_HANDLE;
    std::shared_ptr<const spirv::Module> reflection;
    std::string name;
};

// Layout objects of one pipeline: a push-descriptor set layout with the reflected bindings.
struct PipelineLayout {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::uint32_t binding_count = 0;
    std::array<spirv::Binding, kMaxPushBindings> bindings{};
};

struct VulkanPipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    PipelineLayout layout;
    bool depth_bias = false;
};

struct VulkanComputePipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    PipelineLayout layout;
};

struct VulkanHeap {
    VmaAllocation allocation = VK_NULL_HANDLE;
    std::uint64_t size = 0;
    std::uint32_t memory_type_bits = 0;
};

struct VulkanUpscaler {};

struct VulkanAccelerationStructure {
    VkAccelerationStructureKHR structure = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkBuffer scratch = VK_NULL_HANDLE;
    VmaAllocation scratch_allocation = VK_NULL_HANDLE;
    VkDeviceAddress scratch_address = 0;
    VkDeviceAddress address = 0;
    std::uint64_t bytes = 0;
    bool top_level = false;
    bool built = false;
    // Bottom level: the geometry, kept until the build is recorded.
    std::vector<VkAccelerationStructureGeometryKHR> geometries;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    // Top level: instance memory (one region of max_instances per frame in flight).
    std::uint32_t max_instances = 0;
    VkBuffer instances = VK_NULL_HANDLE;
    VmaAllocation instances_allocation = VK_NULL_HANDLE;
    void* instances_mapped = nullptr;
    VkDeviceAddress instances_address = 0;
    std::vector<VkDeviceAddress> bottom_levels;  // index = RayTracingInstance::blas_index
};

class VulkanDevice;

// ---- Command list ----------------------------------------------------------------------------

class VulkanCommandList final : public CommandList {
public:
    explicit VulkanCommandList(VulkanDevice& device) : device_(device) {}

    // `timing`: the frame slot's query pool (frame command lists only), else null.
    void begin(VkCommandBuffer cb, VkQueryPool timing, std::uint32_t frame_slot);
    // Ends an open pass and closes debug groups; the command buffer can then be ended.
    void finish();
    VkCommandBuffer command_buffer() const { return cb_; }
    std::uint64_t timed_mask() const { return timed_mask_; }

    void begin_render_pass(const RenderPassDesc& desc) override;
    void end_render_pass() override;
    void set_pipeline(GraphicsPipelineHandle pipeline) override;
    void set_viewport(const Viewport& v) override;
    void set_scissor(const ScissorRect& s) override;
    void set_vertex_buffer(std::uint32_t slot, BufferHandle buffer, std::size_t offset) override;
    void set_index_buffer(BufferHandle buffer, IndexType type, std::size_t offset) override;
    void set_uniform_buffer(std::uint32_t slot, BufferHandle buffer, std::size_t offset) override;
    void set_texture(std::uint32_t slot, TextureHandle texture) override;
    void set_sampler(std::uint32_t slot, SamplerHandle sampler) override;
    void set_storage_texture(std::uint32_t slot, TextureHandle texture) override;
    void set_depth_bias(float constant, float slope, float clamp) override;
    void draw(std::uint32_t vertex_count, std::uint32_t instance_count, std::uint32_t first_vertex,
              std::uint32_t first_instance) override;
    void draw_indexed(std::uint32_t index_count, std::uint32_t instance_count, std::uint32_t first_index,
                      std::int32_t vertex_offset, std::uint32_t first_instance) override;
    void draw_indexed_indirect(BufferHandle args, std::size_t offset) override;
    void draw_indirect(BufferHandle args, std::size_t offset) override;
    void set_storage_buffer(std::uint32_t slot, BufferHandle buffer, std::size_t offset) override;
    void begin_compute_pass(std::string_view label, std::uint32_t timing_slot) override;
    void end_compute_pass() override;
    void set_compute_pipeline(ComputePipelineHandle pipeline) override;
    void dispatch(std::uint32_t x, std::uint32_t y, std::uint32_t z) override;
    void dispatch_indirect(BufferHandle args, std::size_t offset) override;
    void generate_mips(TextureHandle texture) override;
    void barrier(TextureHandle texture, ResourceState before, ResourceState after) override;
    void buffer_barrier(BufferHandle buffer, ResourceState before, ResourceState after) override;
    void copy_texture_to_buffer(TextureHandle src, BufferHandle dst, std::size_t dst_offset,
                                std::size_t row_pitch) override;
    void copy_buffer(BufferHandle src, std::size_t src_offset, BufferHandle dst, std::size_t dst_offset,
                     std::size_t size) override;
    void copy_buffer_to_texture(BufferHandle src, std::size_t src_offset, std::size_t row_pitch, TextureHandle dst,
                                std::uint32_t mip, std::uint32_t layer, std::uint32_t y,
                                std::uint32_t height) override;
    void upscale(UpscalerHandle upscaler, const UpscaleParams& params) override;
    void build_bottom_level(AccelerationStructureHandle blas) override;
    void build_top_level(AccelerationStructureHandle tlas, std::span<const RayTracingInstance> instances) override;
    void set_acceleration_structure(std::uint32_t slot, AccelerationStructureHandle tlas) override;
    void push_debug_group(std::string_view name) override;
    void pop_debug_group() override;

    // Moves the given subresource range of `image` to `layout` (used by the device too).
    void transition(ImageState& image, std::uint32_t base_mip, std::uint32_t mip_count, std::uint32_t base_layer,
                    std::uint32_t layer_count, VkImageLayout layout, bool discard);

private:
    void reset_bindings();
    bool outside_pass(const char* what);
    void flush_graphics();
    bool flush_compute();
    void push_descriptors(VkPipelineBindPoint point, const PipelineLayout& layout);
    void write_timestamp(std::uint32_t query, bool end);
    void begin_debug_label(std::string_view name);
    void end_debug_label();
    // Copies run in batches between passes, as Metal's blit encoders do. Opening a batch waits
    // for all earlier work (write-after-read and write-after-write on the destinations, reads of
    // GPU-written sources); closing it makes the copies visible to everything after, including
    // the host (readback). The RHI asks for no barriers around buffer copies: Metal orders them.
    void begin_copies();
    void end_copies();

    VulkanDevice& device_;
    VkCommandBuffer cb_ = VK_NULL_HANDLE;
    VkQueryPool timing_ = VK_NULL_HANDLE;
    std::uint64_t timed_mask_ = 0;
    std::uint32_t frame_slot_ = 0;
    std::uint32_t pass_timing_slot_ = kNoTiming;

    bool in_render_pass_ = false;
    bool copies_open_ = false;
    bool in_compute_pass_ = false;
    std::uint32_t pass_width_ = 0, pass_height_ = 0;

    const VulkanPipeline* pipeline_ = nullptr;
    const VulkanComputePipeline* compute_pipeline_ = nullptr;
    bool descriptors_dirty_ = true;
    float bias_constant_ = 0.0f, bias_slope_ = 0.0f, bias_clamp_ = 0.0f;

    // Bound resources per slot (descriptor contents, resolved when bound).
    std::array<VkDescriptorBufferInfo, kMaxUniformBuffers> uniforms_{};
    std::array<VkDescriptorImageInfo, kMaxTextures> textures_{};
    std::array<VkDescriptorImageInfo, kMaxSamplers> samplers_{};
    std::array<VkDescriptorImageInfo, kMaxStorageTextureSlots> storage_textures_{};
    std::array<VkDescriptorBufferInfo, kMaxStorageBufferSlots> storage_buffers_{};
    std::array<VkAccelerationStructureKHR, kMaxStorageBufferSlots> acceleration_structures_{};

    std::array<VkBuffer, kMaxVertexBuffers> vertex_buffers_{};
    std::array<VkDeviceSize, kMaxVertexBuffers> vertex_offsets_{};
    std::uint32_t vertex_dirty_ = 0;
    VkBuffer index_buffer_ = VK_NULL_HANDLE;
    VkDeviceSize index_offset_ = 0;
    VkIndexType index_type_ = VK_INDEX_TYPE_UINT32;
    bool index_dirty_ = false;

    // Debug groups (labels). Groups opened inside a pass close with it.
    static constexpr std::uint32_t kMaxDebugDepth = 32;
    std::uint32_t debug_depth_ = 0;
    std::uint32_t pass_debug_base_ = 0;  // depth when the current pass began
    bool pass_label_ = false;            // the pass pushed its own label
    bool warned_missing_binding_ = false;
    bool warned_upscale_ = false;
};

// ---- Device ----------------------------------------------------------------------------------

class VulkanDevice final : public Device {
public:
    VulkanDevice();
    ~VulkanDevice() override;

    bool init(const DeviceDesc& desc);

    DeviceInfo info() const override { return {"Vulkan", device_name_, unified_memory_}; }
    std::uint32_t frames_in_flight() const override { return frames_in_flight_; }
    std::size_t uniform_buffer_alignment() const override { return kUniformAlignment; }

    BufferHandle create_buffer(const BufferDesc& desc, const void* initial_data) override;
    TextureHandle create_texture(const TextureDesc& desc, std::span<const TextureMipData> initial_data) override;
    SamplerHandle create_sampler(const SamplerDesc& desc) override;
    ShaderLibraryHandle load_shader_library(std::string_view name) override;
    ShaderLibraryHandle load_shader_library_file(const std::filesystem::path& path) override;
    GraphicsPipelineHandle create_graphics_pipeline(const GraphicsPipelineDesc& desc) override;
    ComputePipelineHandle create_compute_pipeline(const ComputePipelineDesc& desc) override;
    TextureHandle create_texture_view(const TextureViewDesc& desc) override;

    bool supports_placed_resources() const override { return true; }
    MemoryRequirements texture_memory_requirements(const TextureDesc& desc) const override;
    HeapHandle create_heap(const HeapDesc& desc) override;
    void destroy(HeapHandle h) override;

    void destroy(BufferHandle h) override;
    void destroy(TextureHandle h) override;
    void destroy(SamplerHandle h) override;
    void destroy(ShaderLibraryHandle h) override;
    void destroy(GraphicsPipelineHandle h) override;
    void destroy(ComputePipelineHandle h) override;
    void destroy(UpscalerHandle h) override;

    UpscalerKind temporal_upscaler() const override { return UpscalerKind::None; }
    UpscalerHandle create_upscaler(const UpscalerDesc& desc) override;

    bool supports_ray_tracing() const override { return ray_tracing_; }
    AccelerationStructureHandle create_bottom_level(const BottomLevelDesc& desc) override;
    AccelerationStructureHandle create_top_level(const TopLevelDesc& desc) override;
    std::uint64_t acceleration_structure_bytes(AccelerationStructureHandle h) const override;
    void destroy(AccelerationStructureHandle h) override;

    bool supports_format(Format format) const override;
    std::uint64_t allocated_memory_bytes() const override;

    CommandList& begin_immediate() override;
    bool submit_immediate(double* gpu_ms) override;
    CommandList& begin_background() override;
    std::uint64_t submit_background() override;
    bool background_complete(std::uint64_t ticket) override;
    void wait_background(std::uint64_t ticket) override;
    double background_gpu_ms(std::uint64_t ticket) const override;

    void* mapped_data(BufferHandle h) override;

    bool create_swapchain(const SwapchainDesc& desc) override;
    void resize_swapchain(std::uint32_t width, std::uint32_t height, float content_scale) override;
    Format swapchain_format() const override { return swapchain_format_; }

    CommandList& begin_frame() override;
    std::uint32_t frame_index() const override { return frame_index_; }
    TextureHandle acquire_swapchain_texture() override;
    bool swapchain_visible() override;
    std::uint32_t swapchain_width() const override { return swapchain_width_; }
    std::uint32_t swapchain_height() const override { return swapchain_height_; }
    void end_frame() override;
    void set_present_min_duration(double seconds) override { present_min_duration_ = std::max(seconds, 0.0); }
    void wait_idle() override;
    double last_gpu_frame_ms() const override { return last_gpu_ms_; }
    double last_gpu_frame_busy_ms() const override { return last_gpu_busy_ms_; }
    bool read_pass_timings(std::span<double, kMaxTimedPasses> out_ms) const override;

    // ---- For the command list -------------------------------------------------------------
    VulkanBuffer* buffer(BufferHandle h) { return buffers_.get(h); }
    VulkanTexture* texture(TextureHandle h) { return textures_.get(h); }
    VulkanSampler* sampler(SamplerHandle h) { return samplers_.get(h); }
    VulkanPipeline* pipeline(GraphicsPipelineHandle h) {
        std::lock_guard lock(shader_mutex_);
        return pipelines_.get(h);
    }
    VulkanComputePipeline* compute_pipeline(ComputePipelineHandle h) {
        std::lock_guard lock(shader_mutex_);
        return compute_pipelines_.get(h);
    }
    VulkanAccelerationStructure* acceleration_structure(AccelerationStructureHandle h) {
        return acceleration_structures_.get(h);
    }
    // Dummy descriptors for bindings a pipeline uses but nothing is bound to.
    VkDescriptorImageInfo dummy_image(const spirv::Binding& b) const;
    VkDescriptorBufferInfo dummy_buffer() const { return {dummy_buffer_.buffer, 0, VK_WHOLE_SIZE}; }
    VkSampler dummy_sampler() const { return dummy_sampler_; }
    VkDeviceSize max_uniform_range() const { return max_uniform_range_; }
    bool debug_labels() const { return debug_labels_; }

    // Extension entry points.
    PFN_vkCmdPushDescriptorSetKHR cmd_push_descriptor_set = nullptr;
    PFN_vkCmdBeginDebugUtilsLabelEXT cmd_begin_label = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT cmd_end_label = nullptr;
    PFN_vkSetDebugUtilsObjectNameEXT set_object_name = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR get_as_build_sizes = nullptr;
    PFN_vkCreateAccelerationStructureKHR create_as = nullptr;
    PFN_vkDestroyAccelerationStructureKHR destroy_as = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR cmd_build_as = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR get_as_address = nullptr;

    VkDevice vk_device() const { return device_; }

private:
    friend class VulkanCommandList;

    // ---- init (VulkanDevice.cpp) ----
    bool create_instance(bool validation);
    bool pick_physical_device();
    bool create_logical_device();
    bool create_allocator();
    bool create_frame_objects();
    bool create_dummies();
    void name_object(VkObjectType type, std::uint64_t handle, std::string_view name);

    // ---- resources ----
    bool create_vk_buffer(VkDeviceSize size, VkBufferUsageFlags usage, MemoryType memory, VulkanBuffer& out,
                          std::string_view name);
    bool image_create_info(const TextureDesc& desc, VkImageCreateInfo& out) const;
    VkImageView create_view(VkImage image, VkFormat format, VkImageAspectFlags aspect, VkImageViewType type,
                            std::uint32_t base_mip, std::uint32_t mips, std::uint32_t base_layer,
                            std::uint32_t layers);
    // One-shot upload command buffer on the main queue; waits. Load time only.
    VkCommandBuffer begin_upload();
    bool end_upload();
    bool upload_texture(VulkanTexture& t, std::span<const TextureMipData> mips);
    std::uint32_t sharing_families(std::array<std::uint32_t, 2>& out) const;
    // New textures without initial data are moved from UNDEFINED to their read layout by the next
    // command list that begins (or starts a pass), so that sampling a texture nothing has
    // written yet (Metal allows it: e.g. a history buffer on its first frame) is valid.
    void queue_initial_layout(const std::shared_ptr<ImageState>& image, VkImageLayout layout);
    void flush_initial_layouts(VulkanCommandList& cmd);

    // ---- deferred destruction ----
    struct Garbage {
        enum class Kind : std::uint8_t {
            Buffer, Image, View, Sampler, Module, Pipeline, Layout, SetLayout, Allocation, AccelerationStructure,
            Swapchain, Surface
        };
        Kind kind;
        std::uint64_t handle = 0;
        VmaAllocation allocation = VK_NULL_HANDLE;
        std::uint64_t frame = 0;   // frames begun when destroyed
        std::uint64_t ticket = 0;  // background tickets handed out (or recording) when destroyed
    };
    void defer(Garbage::Kind kind, std::uint64_t handle, VmaAllocation allocation = VK_NULL_HANDLE);
    void defer_texture(VulkanTexture& t);
    void defer_layout(PipelineLayout& l);
    void collect_garbage(bool all);
    void destroy_now(const Garbage& g);

    // ---- pipelines (VulkanPipelines.cpp) ----
    ShaderLibraryHandle insert_library(VkShaderModule module, std::shared_ptr<const spirv::Module> reflection,
                                       std::string name);
    ShaderLibraryHandle create_library(std::span<const std::uint32_t> words, std::string name);
    bool library_object(ShaderLibraryHandle h, VkShaderModule& module, std::shared_ptr<const spirv::Module>& reflection,
                        std::string* name);
    bool create_layout(const std::vector<spirv::Binding>& bindings, VkShaderStageFlags stages, PipelineLayout& out,
                       std::string_view name);

    // ---- frames and swapchain (VulkanSwapchain.cpp) ----
    bool create_offscreen_images(std::uint32_t width, std::uint32_t height);
    void destroy_offscreen_images();
    bool create_vk_swapchain();
    void retire_swapchain();
    void read_frame_timings(std::uint32_t slot);
    void pace_present();

    // Instance and device
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VmaAllocator allocator_ = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    std::uint32_t api_version_ = 0;
    std::string device_name_;
    bool unified_memory_ = false;
    bool validation_ = false;
    bool debug_labels_ = false;
    bool memory_budget_ = false;
    bool ray_tracing_ = false;
    bool portability_subset_ = false;
    bool swapchain_extension_ = false;
    VkPhysicalDeviceProperties properties_{};
    VkPhysicalDeviceFeatures features_{};
    VkDeviceSize max_uniform_range_ = 65536;
    double timestamp_period_ns_ = 1.0;
    bool timestamps_ = false;
    std::filesystem::path shader_dir_;

    // Queues
    std::uint32_t queue_family_ = 0;
    VkQueue queue_ = VK_NULL_HANDLE;
    std::uint32_t background_family_ = 0;
    VkQueue background_queue_ = VK_NULL_HANDLE;  // may equal queue_
    bool concurrent_sharing_ = false;            // background queue in another family

    // Pools
    HandlePool<BufferHandle, VulkanBuffer> buffers_;
    HandlePool<TextureHandle, VulkanTexture> textures_;
    HandlePool<SamplerHandle, VulkanSampler> samplers_;
    HandlePool<ShaderLibraryHandle, VulkanShaderLibrary> libraries_;
    HandlePool<GraphicsPipelineHandle, VulkanPipeline> pipelines_;
    HandlePool<ComputePipelineHandle, VulkanComputePipeline> compute_pipelines_;
    HandlePool<HeapHandle, VulkanHeap> heaps_;
    HandlePool<UpscalerHandle, VulkanUpscaler> upscalers_;
    HandlePool<AccelerationStructureHandle, VulkanAccelerationStructure> acceleration_structures_;
    std::mutex shader_mutex_;   // libraries_, pipelines_, compute_pipelines_
    std::mutex garbage_mutex_;  // garbage_
    std::vector<Garbage> garbage_;

    // Dummies
    VulkanBuffer dummy_buffer_;
    VkSampler dummy_sampler_ = VK_NULL_HANDLE;
    struct DummyImage {
        VkImage image = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };
    // [kind] : 2D, 2D array, cube, cube array, 3D, 2D uint, storage 2D (RGBA16F), storage 2D array, storage 3D
    std::array<DummyImage, 9> dummies_{};

    // Upload (create-time initial data)
    VkCommandPool upload_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer upload_cb_ = VK_NULL_HANDLE;
    VkFence upload_fence_ = VK_NULL_HANDLE;
    std::mutex upload_mutex_;
    std::mutex initial_layout_mutex_;
    std::vector<std::pair<std::weak_ptr<ImageState>, VkImageLayout>> initial_layouts_;
    std::atomic<bool> initial_layouts_pending_{false};

    // Immediate
    VulkanCommandList immediate_cmd_;
    VkCommandPool immediate_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer immediate_cb_ = VK_NULL_HANDLE;
    VkFence immediate_fence_ = VK_NULL_HANDLE;
    VkQueryPool immediate_queries_ = VK_NULL_HANDLE;
    bool in_immediate_ = false;

    // Background
    VulkanCommandList background_cmd_;
    std::array<VkCommandPool, kBackgroundSlots> background_pools_{};
    std::array<VkCommandBuffer, kBackgroundSlots> background_cbs_{};
    VkQueryPool background_queries_ = VK_NULL_HANDLE;  // 2 per slot
    VkSemaphore background_timeline_ = VK_NULL_HANDLE;
    bool in_background_ = false;
    std::uint64_t background_submitted_ = 0;
    std::uint64_t background_completed_ = 0;
    std::array<double, kBackgroundSlots> background_ms_{};
    void poll_background();

    // Frames
    VulkanCommandList cmd_;
    struct FrameSlot {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore acquire = VK_NULL_HANDLE;
        VkQueryPool queries = VK_NULL_HANDLE;  // 2 per timed pass + frame begin/end
        bool submitted = false;
        bool acquire_pending = false;  // acquire semaphore signalled and not yet waited
        std::uint64_t timed_mask = 0;
        bool timed_frame = false;
    };
    std::array<FrameSlot, kMaxFramesInFlight> frames_{};
    std::uint32_t frames_in_flight_ = 3;
    std::uint32_t frame_index_ = 0;
    std::uint64_t frame_number_ = 0;     // frames begun
    std::uint64_t completed_frame_ = 0;  // every frame <= this has completed on the GPU
    bool in_frame_ = false;
    double last_gpu_ms_ = -1.0;
    double last_gpu_busy_ms_ = -1.0;
    std::uint64_t last_gpu_end_tick_ = 0;
    std::array<double, kMaxTimedPasses> pass_ms_{};

    // Swapchain
    Format swapchain_format_ = Format::Undefined;
    std::uint32_t swapchain_width_ = 0;
    std::uint32_t swapchain_height_ = 0;
    TextureHandle swapchain_texture_;  // reserved slot, re-pointed at the acquired image
    bool offscreen_ = false;
    struct OffscreenImage {
        std::shared_ptr<ImageState> image;
        VkImageView view = VK_NULL_HANDLE;
    };
    std::array<OffscreenImage, kMaxFramesInFlight> offscreen_images_{};
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkSurfaceFormatKHR surface_format_{};
    bool vsync_ = true;
    bool allow_readback_ = false;
    bool swapchain_dirty_ = false;
    std::vector<std::shared_ptr<ImageState>> swapchain_images_;
    std::vector<VkImageView> swapchain_views_;
    std::vector<VkSemaphore> present_semaphores_;  // per swapchain image
    std::uint32_t image_index_ = ~0u;
    bool image_acquired_ = false;
    // An image acquired by swapchain_visible() (with the fence below) for the next frame.
    VkFence probe_fence_ = VK_NULL_HANDLE;
    bool probe_acquired_ = false;
    std::uint32_t probe_index_ = 0;
    bool visible_ = true;
    bool presenting_ = true;
    double present_min_duration_ = 0.0;
    std::chrono::steady_clock::time_point last_present_{};
};

}  // namespace engine::rhi::vulkan
