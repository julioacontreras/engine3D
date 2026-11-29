#pragma once

// Slot pool behind the RHI handles, shared by the backends. Not part of the public RHI:
// only backend code includes it.
//
// Slots are reused through a free list; each reuse bumps the slot's generation so stale
// handles are rejected. Growing the pool allocates, which only happens when resources are
// created (load time), never while recording commands.
//
// Slots live in a std::deque: growing never moves existing slots, so a pointer returned by
// get() stays valid while other slots are inserted (the command list keeps pointers to the
// bound pipeline while shader hot reload inserts new pipelines from a worker thread). The
// pool itself is not synchronized; backends that allow creation from other threads guard
// insert/get/remove with a mutex.

#include <cstdint>
#include <utility>
#include <deque>
#include <vector>

#include "rendering/rhi/Types.h"

namespace engine::rhi {

template <typename HandleT, typename T>
class HandlePool {
public:
    HandleT insert(T value) {
        std::uint32_t index;
        if (!free_.empty()) {
            index = free_.back();
            free_.pop_back();
        } else {
            index = static_cast<std::uint32_t>(slots_.size());
            slots_.emplace_back();
        }
        Slot& s = slots_[index];
        s.value = std::move(value);
        s.alive = true;
        if (++s.generation == 0) s.generation = 1;  // 0 means invalid
        return HandleT{index, s.generation};
    }

    T* get(HandleT h) {
        if (h.index >= slots_.size()) return nullptr;
        Slot& s = slots_[h.index];
        return (s.alive && s.generation == h.generation) ? &s.value : nullptr;
    }
    const T* get(HandleT h) const { return const_cast<HandlePool*>(this)->get(h); }

    // Moves the value out and frees the slot. Returns false for a stale handle.
    bool remove(HandleT h, T& out) {
        T* v = get(h);
        if (v == nullptr) return false;
        out = std::move(*v);
        *v = T{};
        slots_[h.index].alive = false;
        free_.push_back(h.index);
        return true;
    }

    template <typename F>
    void for_each(F&& f) {
        for (Slot& s : slots_) {
            if (s.alive) f(s.value);
        }
    }

    void clear() {
        slots_.clear();
        free_.clear();
    }

private:
    struct Slot {
        T value{};
        std::uint32_t generation = 0;
        bool alive = false;
    };
    std::deque<Slot> slots_;
    std::vector<std::uint32_t> free_;
};

}  // namespace engine::rhi
