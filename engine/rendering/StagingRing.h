#pragma once

// Offset allocator for a fixed-size staging buffer that the GPU reads asynchronously
// (rendering/UploadQueue.h). Plain C++ (no RHI), header-only, unit-tested.
//
// Allocations are carved from a ring in submission order. The bytes allocated since the
// last close() belong to the submission that close(ticket) names; release(completed)
// frees every closed range whose ticket is <= `completed` (tickets increase). Space
// skipped at the end of the ring when an allocation wraps counts as part of the
// submission that wrapped, so freeing in order frees it too. Nothing allocates after
// construction: the fence list is a fixed array (when it is full, a close merges into the
// newest fence, which only delays freeing).

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace engine {

class StagingRing {
public:
    static constexpr std::size_t kNoSpace = std::numeric_limits<std::size_t>::max();

    StagingRing() = default;
    explicit StagingRing(std::size_t capacity) { reset(capacity); }

    // Empties the ring (the GPU must no longer read any of it).
    void reset(std::size_t capacity) {
        capacity_ = capacity;
        head_ = tail_ = used_ = open_ = 0;
        fence_first_ = fence_count_ = 0;
    }

    std::size_t capacity() const { return capacity_; }
    std::size_t used() const { return used_; }  // including alignment and wrap padding
    std::size_t free_bytes() const { return capacity_ - used_; }
    bool empty() const { return used_ == 0; }

    // Returns the offset of `size` bytes aligned to `alignment` (a power of two), or
    // kNoSpace when the free space cannot hold them now (release some first).
    std::size_t allocate(std::size_t size, std::size_t alignment) {
        if (size == 0 || size > capacity_) return kNoSpace;
        if (used_ == 0) head_ = tail_ = 0;
        const std::size_t aligned = align_up(head_, alignment);
        std::size_t offset = kNoSpace, consumed = 0, new_head = 0;
        if (head_ > tail_ || used_ == 0) {
            // Free space: [head, capacity) and [0, tail).
            if (aligned + size <= capacity_) {
                offset = aligned;
                new_head = aligned + size;
                consumed = new_head - head_;
            } else if (size <= tail_ || (used_ == 0 && size <= capacity_)) {
                offset = 0;
                new_head = size;
                consumed = (capacity_ - head_) + size;
            }
        } else if (aligned + size <= tail_) {
            // Free space: [head, tail).
            offset = aligned;
            new_head = aligned + size;
            consumed = new_head - head_;
        }
        if (offset == kNoSpace || used_ + consumed > capacity_) return kNoSpace;
        head_ = new_head == capacity_ ? 0 : new_head;
        used_ += consumed;
        open_ += consumed;
        return offset;
    }

    // The allocations since the last close() are read by submission `ticket` (0 = nobody:
    // they are freed by the next release()).
    void close(std::uint64_t ticket) {
        if (open_ == 0) return;
        if (fence_count_ == kMaxFences) {
            Fence& newest = fences_[(fence_first_ + fence_count_ - 1) % kMaxFences];
            newest.bytes += open_;
            if (ticket > newest.ticket) newest.ticket = ticket;
        } else {
            fences_[(fence_first_ + fence_count_) % kMaxFences] = {ticket, open_};
            ++fence_count_;
        }
        open_ = 0;
    }

    // Frees the ranges of every submission with a ticket <= `completed`.
    void release(std::uint64_t completed) {
        while (fence_count_ > 0) {
            const Fence& f = fences_[fence_first_];
            if (f.ticket > completed) break;
            tail_ = (tail_ + f.bytes) % capacity_;
            used_ -= f.bytes;
            fence_first_ = (fence_first_ + 1) % kMaxFences;
            --fence_count_;
        }
        if (used_ == 0) head_ = tail_ = 0;
    }

private:
    static std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) & ~(a - 1); }

    struct Fence {
        std::uint64_t ticket = 0;
        std::size_t bytes = 0;
    };
    static constexpr std::size_t kMaxFences = 64;

    std::size_t capacity_ = 0;
    std::size_t head_ = 0;  // next free byte
    std::size_t tail_ = 0;  // oldest byte still in use
    std::size_t used_ = 0;
    std::size_t open_ = 0;  // bytes allocated since the last close()
    std::array<Fence, kMaxFences> fences_{};
    std::size_t fence_first_ = 0, fence_count_ = 0;
};

}  // namespace engine
