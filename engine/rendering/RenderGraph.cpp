#include "rendering/RenderGraph.h"

#include <algorithm>
#include <format>

#include "core/Log.h"
#include "core/Profiler.h"

namespace engine {
namespace {

std::string_view state_name(rhi::ResourceState s) {
    switch (s) {
        case rhi::ResourceState::Undefined: return "Undefined";
        case rhi::ResourceState::RenderTarget: return "RenderTarget";
        case rhi::ResourceState::DepthWrite: return "DepthWrite";
        case rhi::ResourceState::DepthRead: return "DepthRead";
        case rhi::ResourceState::ShaderRead: return "ShaderRead";
        case rhi::ResourceState::ShaderWrite: return "ShaderWrite";
        case rhi::ResourceState::CopySrc: return "CopySrc";
        case rhi::ResourceState::CopyDst: return "CopyDst";
        case rhi::ResourceState::Present: return "Present";
        case rhi::ResourceState::IndirectArgument: return "IndirectArgument";
    }
    return "?";
}

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return a <= 1 ? v : (v + a - 1) / a * a; }

}  // namespace

RenderGraph::~RenderGraph() { destroy_resources(); }

void RenderGraph::reset(rhi::Device* device) {
    destroy_resources();
    device_ = device;
    resources_.clear();
    passes_.clear();
    barriers_.clear();
    final_barriers_.clear();
    transient_bytes_ = unaliased_bytes_ = 0;
    compiled_ = false;
}

void RenderGraph::destroy_resources() {
    if (device_ != nullptr) {
        for (Resource& r : resources_) {  // views before the textures they view
            if (r.kind == Kind::View && r.handle.valid()) device_->destroy(r.handle);
        }
        for (Resource& r : resources_) {
            if (r.kind == Kind::Transient && r.handle.valid()) device_->destroy(r.handle);
        }
        if (heap_.valid()) device_->destroy(heap_);
    }
    for (Resource& r : resources_) {
        if (r.kind != Kind::Imported) r.handle = {};
    }
    heap_ = {};
}

RenderGraph::ResourceId RenderGraph::create_texture(std::string_view name, const rhi::TextureDesc& desc) {
    Resource r;
    r.name = name;
    r.kind = Kind::Transient;
    r.desc = desc;
    r.desc.debug_name = {};
    r.desc.heap = {};
    resources_.push_back(std::move(r));
    return static_cast<ResourceId>(resources_.size() - 1);
}

RenderGraph::ResourceId RenderGraph::create_view(std::string_view name, ResourceId parent,
                                                 const rhi::TextureViewDesc& view) {
    if (parent >= resources_.size() || resources_[parent].kind != Kind::Transient) {
        ENGINE_LOG_ERROR("Render graph: view '{}' of a resource that is not a transient texture", name);
        return kInvalid;
    }
    Resource r;
    r.name = name;
    r.kind = Kind::View;
    r.parent = parent;
    r.view = view;
    r.view.debug_name = {};
    resources_.push_back(std::move(r));
    return static_cast<ResourceId>(resources_.size() - 1);
}

RenderGraph::ResourceId RenderGraph::import_texture(std::string_view name, rhi::ResourceState initial,
                                                    rhi::ResourceState final_state) {
    Resource r;
    r.name = name;
    r.kind = Kind::Imported;
    r.initial = initial;
    r.final_state = final_state;
    resources_.push_back(std::move(r));
    return static_cast<ResourceId>(resources_.size() - 1);
}

RenderGraph::PassId RenderGraph::add_pass(std::string_view name, Execute execute, bool side_effect) {
    Pass p;
    p.name = name;
    p.execute = std::move(execute);
    p.side_effect = side_effect;
    passes_.push_back(std::move(p));
    return static_cast<PassId>(passes_.size() - 1);
}

void RenderGraph::add_access(PassId pass, ResourceId resource, rhi::ResourceState state, bool write) {
    if (pass >= passes_.size()) {
        ENGINE_LOG_ERROR("Render graph: access to an invalid pass");
        return;
    }
    passes_[pass].accesses.push_back({resource, state, write});
}

void RenderGraph::read(PassId pass, ResourceId resource, rhi::ResourceState state) {
    add_access(pass, resource, state, false);
}

void RenderGraph::write(PassId pass, ResourceId resource, rhi::ResourceState state) {
    add_access(pass, resource, state, true);
}

bool RenderGraph::compile(const CompileOptions& options) {
    ENGINE_PROFILE_FUNCTION();
    destroy_resources();
    compiled_ = false;
    barriers_.clear();
    final_barriers_.clear();

    // Validate and merge duplicate accesses (same resource twice in one pass: one state).
    for (Pass& p : passes_) {
        std::vector<Access> merged;
        for (const Access& a : p.accesses) {
            if (a.resource >= resources_.size()) {
                ENGINE_LOG_ERROR("Render graph: pass '{}' uses an invalid resource", p.name);
                return false;
            }
            auto it = std::find_if(merged.begin(), merged.end(),
                                   [&](const Access& m) { return m.resource == a.resource; });
            if (it == merged.end()) {
                merged.push_back(a);
            } else if (it->state != a.state) {
                ENGINE_LOG_ERROR("Render graph: pass '{}' uses '{}' in two states ({} and {})", p.name,
                                 resources_[a.resource].name, state_name(it->state), state_name(a.state));
                return false;
            } else {
                it->write = it->write || a.write;
            }
        }
        p.accesses = std::move(merged);
    }

    // 1. Culling, from the last pass back: keep passes with side effects, passes that write
    // imported textures, and passes that write something a kept pass reads.
    std::vector<bool> needed(resources_.size(), false);
    for (std::size_t i = passes_.size(); i-- > 0;) {
        Pass& p = passes_[i];
        bool keep = p.side_effect;
        for (const Access& a : p.accesses) {
            if (!a.write) continue;
            const Resource& r = resources_[a.resource];
            if (r.kind == Kind::Imported || needed[a.resource]) keep = true;
        }
        p.culled = !keep;
        if (!keep) continue;
        for (const Access& a : p.accesses) {
            if (!a.write) needed[a.resource] = true;
        }
    }

    // 2. Lifetimes, in pass indices, on the texture that owns the memory (views count for
    // their parent) and on each view.
    for (Resource& r : resources_) r.first = r.last = -1;
    auto touch = [](Resource& r, int index) {
        if (r.first < 0) r.first = index;
        r.last = index;
    };
    for (std::size_t i = 0; i < passes_.size(); ++i) {
        if (passes_[i].culled) continue;
        for (const Access& a : passes_[i].accesses) {
            Resource& r = resources_[a.resource];
            touch(r, static_cast<int>(i));
            if (r.kind == Kind::View) touch(resources_[r.parent], static_cast<int>(i));
        }
    }

    // 3. Memory placement.
    if (!place(options)) return false;

    // 4. Barriers.
    std::vector<rhi::ResourceState> state(resources_.size());
    for (std::size_t i = 0; i < resources_.size(); ++i) {
        state[i] = resources_[i].kind == Kind::Imported ? resources_[i].initial : rhi::ResourceState::Undefined;
    }
    for (Pass& p : passes_) {
        p.first_barrier = static_cast<std::uint32_t>(barriers_.size());
        p.barrier_count = 0;
        if (p.culled) continue;
        for (const Access& a : p.accesses) {
            rhi::ResourceState& s = state[a.resource];
            // Same state: no transition, except storage writes after storage writes (a write
            // hazard on Vulkan, which needs an execution and memory dependency).
            const bool storage_hazard = s == rhi::ResourceState::ShaderWrite && a.state == rhi::ResourceState::ShaderWrite;
            if (s != a.state || storage_hazard) {
                barriers_.push_back({a.resource, s, a.state});
                ++p.barrier_count;
            }
            s = a.state;
        }
    }
    for (std::size_t i = 0; i < resources_.size(); ++i) {
        const Resource& r = resources_[i];
        if (r.kind != Kind::Imported || r.first < 0 || r.final_state == rhi::ResourceState::Undefined) continue;
        if (state[i] != r.final_state) final_barriers_.push_back({static_cast<ResourceId>(i), state[i], r.final_state});
    }

    // 5. Resources.
    if (options.create_resources && !create(options)) {
        destroy_resources();
        return false;
    }
    compiled_ = true;
    return true;
}

bool RenderGraph::place(const CompileOptions& options) {
    transient_bytes_ = unaliased_bytes_ = 0;
    std::vector<ResourceId> order;
    for (std::size_t i = 0; i < resources_.size(); ++i) {
        Resource& r = resources_[i];
        r.offset = 0;
        r.size = 0;
        if (r.kind != Kind::Transient || r.first < 0) continue;
        rhi::MemoryRequirements req;
        if (options.requirements) {
            req = options.requirements(r.desc);
        } else if (device_ != nullptr) {
            req = device_->texture_memory_requirements(r.desc);
        }
        if (req.size == 0) {
            ENGINE_LOG_ERROR("Render graph: no memory requirements for '{}'", r.name);
            return false;
        }
        r.size = req.size;
        r.alignment = std::max<std::uint64_t>(req.alignment, 1);
        unaliased_bytes_ += r.size;
        order.push_back(static_cast<ResourceId>(i));
    }
    const bool alias = options.alias_memory &&
                       (!options.create_resources || (device_ != nullptr && device_->supports_placed_resources()));
    if (!alias) {
        transient_bytes_ = unaliased_bytes_;
        return true;
    }
    // First fit, largest first: each texture goes at the lowest offset that does not overlap
    // the memory of an already placed texture whose lifetime overlaps its own.
    std::stable_sort(order.begin(), order.end(),
                     [&](ResourceId a, ResourceId b) { return resources_[a].size > resources_[b].size; });
    std::vector<ResourceId> placed;
    placed.reserve(order.size());
    std::uint64_t heap_size = 0;
    for (ResourceId id : order) {
        Resource& r = resources_[id];
        auto lifetimes_overlap = [&](const Resource& o) { return o.first <= r.last && r.first <= o.last; };
        std::vector<std::uint64_t> candidates{0};
        for (ResourceId p : placed) {
            if (lifetimes_overlap(resources_[p])) candidates.push_back(resources_[p].offset + resources_[p].size);
        }
        std::uint64_t best = ~0ull;
        for (std::uint64_t c : candidates) {
            const std::uint64_t offset = align_up(c, r.alignment);
            bool fits = true;
            for (ResourceId p : placed) {
                const Resource& o = resources_[p];
                if (!lifetimes_overlap(o)) continue;
                if (offset < o.offset + o.size && o.offset < offset + r.size) {
                    fits = false;
                    break;
                }
            }
            if (fits) best = std::min(best, offset);
        }
        r.offset = best;
        heap_size = std::max(heap_size, best + r.size);
        placed.push_back(id);
    }
    transient_bytes_ = heap_size;
    return true;
}

bool RenderGraph::create(const CompileOptions& options) {
    if (device_ == nullptr) return false;
    const bool alias = options.alias_memory && device_->supports_placed_resources() && transient_bytes_ > 0;
    if (alias) {
        rhi::HeapDesc hd;
        hd.size = transient_bytes_;
        hd.debug_name = "Render graph transients";
        heap_ = device_->create_heap(hd);
        if (!heap_.valid()) return false;
    }
    for (Resource& r : resources_) {
        if (r.kind != Kind::Transient || r.first < 0) continue;
        rhi::TextureDesc d = r.desc;
        d.debug_name = r.name;
        if (alias) {
            d.heap = heap_;
            d.heap_offset = r.offset;
        }
        r.handle = device_->create_texture(d);
        if (!r.handle.valid()) return false;
    }
    for (Resource& r : resources_) {
        if (r.kind != Kind::View || r.first < 0) continue;
        rhi::TextureViewDesc v = r.view;
        v.texture = resources_[r.parent].handle;
        v.debug_name = r.name;
        r.handle = device_->create_texture_view(v);
        if (!r.handle.valid()) return false;
    }
    return true;
}

void RenderGraph::bind(ResourceId imported, rhi::TextureHandle texture) {
    if (imported < resources_.size() && resources_[imported].kind == Kind::Imported) resources_[imported].handle = texture;
}

rhi::TextureHandle RenderGraph::texture(ResourceId id) const {
    return id < resources_.size() ? resources_[id].handle : rhi::TextureHandle{};
}

void RenderGraph::execute(rhi::CommandList& cmd, PassId first, PassId last) const {
    if (!compiled_) return;
    last = std::min(last, pass_count());
    for (PassId i = first; i < last; ++i) {
        const Pass& p = passes_[i];
        if (p.culled) continue;
        for (std::uint32_t b = 0; b < p.barrier_count; ++b) {
            const Barrier& br = barriers_[p.first_barrier + b];
            cmd.barrier(resources_[br.resource].handle, br.before, br.after);
        }
        if (p.execute) p.execute(cmd);
    }
    if (last == pass_count()) {
        for (const Barrier& br : final_barriers_) cmd.barrier(resources_[br.resource].handle, br.before, br.after);
    }
}

std::vector<RenderGraph::Barrier> RenderGraph::barriers_before(PassId pass) const {
    const Pass& p = passes_[pass];
    return {barriers_.begin() + p.first_barrier, barriers_.begin() + p.first_barrier + p.barrier_count};
}

std::string RenderGraph::describe() const {
    std::string s;
    for (std::size_t i = 0; i < passes_.size(); ++i) {
        const Pass& p = passes_[i];
        s += std::format("  {:2} {}{}:", i, p.name, p.culled ? " (culled)" : "");
        for (const Access& a : p.accesses) {
            s += std::format(" {}{}({})", a.write ? "w " : "r ", resources_[a.resource].name, state_name(a.state));
        }
        s += "\n";
        for (std::uint32_t b = 0; b < p.barrier_count; ++b) {
            const Barrier& br = barriers_[p.first_barrier + b];
            s += std::format("       barrier {}: {} -> {}\n", resources_[br.resource].name, state_name(br.before),
                             state_name(br.after));
        }
    }
    for (const Barrier& br : final_barriers_) {
        s += std::format("  end: barrier {}: {} -> {}\n", resources_[br.resource].name, state_name(br.before),
                         state_name(br.after));
    }
    for (const Resource& r : resources_) {
        if (r.kind != Kind::Transient || r.first < 0) continue;
        s += std::format("  transient {}: passes {}-{}, {:.2f} MB at {:.2f} MB\n", r.name, r.first, r.last,
                         static_cast<double>(r.size) / (1024.0 * 1024.0), static_cast<double>(r.offset) / (1024.0 * 1024.0));
    }
    s += std::format("  transient memory {:.1f} MB (without aliasing {:.1f} MB)", static_cast<double>(transient_bytes_) / (1024.0 * 1024.0),
                     static_cast<double>(unaliased_bytes_) / (1024.0 * 1024.0));
    return s;
}

}  // namespace engine
