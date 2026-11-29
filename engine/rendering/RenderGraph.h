#pragma once

// A small render graph: the frame is declared as passes with the textures each one reads
// and writes (and in which ResourceState), then compiled once, at load, resize or when a
// setting changes the set of passes, never per frame. Compiling:
//
//   1. culls passes whose results nothing uses (a pass is kept when it has side effects or
//      writes an imported texture or something a kept pass reads);
//   2. computes each transient texture's lifetime (first and last kept pass that touches it
//      or one of its views);
//   3. places the transient textures in one heap so that textures whose lifetimes do not
//      overlap share memory (first fit, largest first), when the device supports placed
//      resources and aliasing is on; otherwise each gets its own allocation;
//   4. derives every barrier: before each pass, every texture it uses moves from the state
//      it was left in to the state the pass declares (transients start Undefined, imported
//      textures in their declared initial state); after the last pass, imported textures
//      move to their declared final state. Metal ignores barriers; Vulkan gets exactly the
//      layout transitions and dependencies it needs, including the aliasing case (a first
//      use from Undefined waits for all earlier work on that memory: rhi::Device).
//
// Executing a frame then only walks the compiled arrays: barriers, then the pass's
// callback, which records its own render or compute pass with the handles that
// texture(id) returns. Nothing is allocated per frame. Imported textures (swapchain image,
// histories, persistent maps) are bound per frame with bind(); their states are part of
// the compiled plan, so a texture bound to an import must be in the import's initial state
// when the frame starts and is left in its final state.
//
// The planning half (cull, lifetimes, placement, barriers) does not touch the device, so
// unit tests run it with a fake memory-requirements function (tests/rendering).

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "rendering/rhi/Device.h"

namespace engine {

class RenderGraph {
public:
    using ResourceId = std::uint32_t;
    using PassId = std::uint32_t;
    static constexpr ResourceId kInvalid = ~0u;
    using Execute = std::function<void(rhi::CommandList&)>;

    struct Barrier {
        ResourceId resource = kInvalid;
        rhi::ResourceState before = rhi::ResourceState::Undefined;
        rhi::ResourceState after = rhi::ResourceState::Undefined;
    };

    struct CompileOptions {
        bool alias_memory = true;  // place transients in one heap, sharing memory where lifetimes allow
        // Memory requirements of a transient texture. Default: Device::texture_memory_requirements.
        std::function<rhi::MemoryRequirements(const rhi::TextureDesc&)> requirements;
        // Create the heap, textures and views (false: plan only, for tests and tools).
        bool create_resources = true;
    };

    RenderGraph() = default;
    ~RenderGraph();
    RenderGraph(const RenderGraph&) = delete;
    RenderGraph& operator=(const RenderGraph&) = delete;

    // ---- Declaration -----------------------------------------------------------------------
    // Destroys the compiled resources (if any) and starts an empty declaration.
    void reset(rhi::Device* device);

    // A texture that lives only during the frame. Its contents are undefined at its first use.
    ResourceId create_texture(std::string_view name, const rhi::TextureDesc& desc);
    // A view of a transient texture (one mip or layer range); tracked as its own resource
    // (Vulkan barriers on a view cover its subresources only). `view.texture` is ignored.
    ResourceId create_view(std::string_view name, ResourceId parent, const rhi::TextureViewDesc& view);
    // A texture owned outside the graph, bound per frame. `initial`: its state when the frame
    // starts (Undefined = its contents are not needed); `final_state`: where the frame leaves
    // it (Undefined = wherever its last use left it; the caller transitions it).
    ResourceId import_texture(std::string_view name, rhi::ResourceState initial, rhi::ResourceState final_state);

    // Passes run in declaration order. `side_effect`: never culled (writes outside the graph).
    PassId add_pass(std::string_view name, Execute execute, bool side_effect = false);
    void read(PassId pass, ResourceId resource, rhi::ResourceState state);
    void write(PassId pass, ResourceId resource, rhi::ResourceState state);

    // Plans and (with create_resources) creates the transients. Logs and returns false on
    // a malformed graph (a resource used in two states by one pass, a bad id) or when
    // creating a resource failed.
    bool compile(const CompileOptions& options);
    bool compiled() const { return compiled_; }

    // ---- Per frame ---------------------------------------------------------------------------
    void bind(ResourceId imported, rhi::TextureHandle texture);
    rhi::TextureHandle texture(ResourceId id) const;
    // Records passes [first, last) in order (culled ones skipped) with their barriers, and
    // the final transitions of imported textures when `last` is the pass count.
    void execute(rhi::CommandList& cmd, PassId first, PassId last) const;
    void execute(rhi::CommandList& cmd) const { execute(cmd, 0, pass_count()); }

    // ---- Inspection (tests, logs, the README's tables) ------------------------------------------
    PassId pass_count() const { return static_cast<PassId>(passes_.size()); }
    ResourceId resource_count() const { return static_cast<ResourceId>(resources_.size()); }
    bool culled(PassId pass) const { return passes_[pass].culled; }
    std::string_view pass_name(PassId pass) const { return passes_[pass].name; }
    std::string_view resource_name(ResourceId id) const { return resources_[id].name; }
    // Barriers recorded before `pass` (empty for culled passes) and after the last pass.
    std::vector<Barrier> barriers_before(PassId pass) const;
    const std::vector<Barrier>& final_barriers() const { return final_barriers_; }
    // Transient placement: offset in the heap (aliasing on), lifetime in kept-pass indices.
    std::uint64_t heap_offset(ResourceId id) const { return resources_[id].offset; }
    std::uint64_t resource_size(ResourceId id) const { return resources_[id].size; }
    int first_use(ResourceId id) const { return resources_[id].first; }
    int last_use(ResourceId id) const { return resources_[id].last; }
    // Bytes of transient memory: the heap (aliasing on) or the sum of separate allocations,
    // and what separate allocations would have needed.
    std::uint64_t transient_bytes() const { return transient_bytes_; }
    std::uint64_t unaliased_bytes() const { return unaliased_bytes_; }
    // Multi-line description of the compiled graph (log at debug level).
    std::string describe() const;

private:
    enum class Kind : std::uint8_t { Transient, View, Imported };
    struct Resource {
        std::string name;
        Kind kind = Kind::Transient;
        rhi::TextureDesc desc;      // transient
        rhi::TextureViewDesc view;  // view
        ResourceId parent = kInvalid;
        rhi::ResourceState initial = rhi::ResourceState::Undefined;
        rhi::ResourceState final_state = rhi::ResourceState::Undefined;
        // Compiled
        int first = -1, last = -1;
        std::uint64_t size = 0, alignment = 1, offset = 0;
        rhi::TextureHandle handle;  // created (transient, view) or bound (imported)
    };
    struct Access {
        ResourceId resource = kInvalid;
        rhi::ResourceState state = rhi::ResourceState::Undefined;
        bool write = false;
    };
    struct Pass {
        std::string name;
        Execute execute;
        bool side_effect = false;
        std::vector<Access> accesses;
        // Compiled
        bool culled = false;
        std::uint32_t first_barrier = 0, barrier_count = 0;
    };

    void add_access(PassId pass, ResourceId resource, rhi::ResourceState state, bool write);
    void destroy_resources();
    bool place(const CompileOptions& options);
    bool create(const CompileOptions& options);

    rhi::Device* device_ = nullptr;
    std::vector<Resource> resources_;
    std::vector<Pass> passes_;
    std::vector<Barrier> barriers_;  // all passes', in order
    std::vector<Barrier> final_barriers_;
    rhi::HeapHandle heap_;
    std::uint64_t transient_bytes_ = 0, unaliased_bytes_ = 0;
    bool compiled_ = false;
};

}  // namespace engine
