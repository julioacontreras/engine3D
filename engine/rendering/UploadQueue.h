#pragma once

// Asynchronous GPU uploads through a persistent staging ring (see "Asynchronous scene
// upload" in engine/rendering/README.md).
//
// Callers enqueue copies (buffer bytes, texture mips) whose source memory they keep alive
// until the queue is idle. Each frame, pump() copies as much as a CPU time and byte budget
// allows into the staging ring and records the GPU copies into the device's background
// command list; submit() hands that list to the background queue. The ring space of a
// submission is reused once the GPU has finished it, so the queue needs no allocation
// after init() (the task list grows only when a scene upload is enqueued, at load time).
// Big textures are copied in bands of rows, so one texture never needs more than a chunk
// of staging space per step and any size fits a fixed ring.
//
// The background command list is shared with other background work in the same frame
// (the IBL precomputation records its dispatches with commands() and takes its uniform
// parameters from allocate()). Render thread only.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <glm/gtc/packing.hpp>

#include "core/Log.h"
#include "core/Time.h"
#include "rendering/StagingRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

class UploadQueue {
public:
    static constexpr std::size_t kCopyAlignment = 256;
    static constexpr std::size_t kChunkBytes = 1u << 20;  // granularity of copies and budget checks
    static constexpr std::uint32_t kMaxMips = 16;

    struct Span {
        rhi::BufferHandle buffer;
        std::size_t offset = 0;
        std::uint8_t* data = nullptr;
    };

    bool init(rhi::Device& device, std::size_t ring_bytes) {
        device_ = &device;
        rhi::BufferDesc bd;
        bd.size = ring_bytes;
        bd.usage = rhi::BufferUsage::CopySrc | rhi::BufferUsage::Uniform;
        bd.memory = rhi::MemoryType::Upload;
        bd.debug_name = "Staging ring";
        buffer_ = device.create_buffer(bd);
        mapped_ = static_cast<std::uint8_t*>(device.mapped_data(buffer_));
        if (mapped_ == nullptr) return false;
        ring_.reset(ring_bytes);
        tasks_.reserve(1024);
        return true;
    }

    void shutdown() {
        if (device_ == nullptr) return;
        if (cmd_ != nullptr) submit();
        if (last_ticket_ > 0) device_->wait_background(last_ticket_);
        if (buffer_.valid()) device_->destroy(buffer_);
        buffer_ = {};
        mapped_ = nullptr;
        tasks_.clear();
        first_ = 0;
        device_ = nullptr;
    }

    // ---- Enqueue (load time; `src` must stay valid until the task is recorded) -----------
    void enqueue_buffer(std::uint32_t owner, rhi::BufferHandle dst, const void* src, std::size_t size) {
        if (!dst.valid() || src == nullptr || size == 0) return;
        Task t;
        t.kind = Kind::Buffer;
        t.owner = owner;
        t.buffer = dst;
        t.mip_src[0] = static_cast<const std::uint8_t*>(src);
        t.size = size;
        push(t);
    }

    // Every mip in `mips` (tightly packed, whole blocks), mip 0 first, into array layer `layer`.
    // The texture goes Undefined -> CopyDst before the first copy and CopyDst -> ShaderRead
    // after the last.
    void enqueue_texture(std::uint32_t owner, rhi::TextureHandle dst, rhi::Format format, std::uint32_t width,
                         std::uint32_t height, std::span<const void* const> mips, std::uint32_t layer = 0) {
        if (!dst.valid() || mips.empty() || mips.size() > kMaxMips) return;
        Task t;
        t.kind = Kind::Texture;
        t.owner = owner;
        t.texture = dst;
        t.format = format;
        t.width = width;
        t.height = height;
        t.layer = layer;
        t.mip_count = static_cast<std::uint32_t>(mips.size());
        for (std::size_t m = 0; m < mips.size(); ++m) t.mip_src[m] = static_cast<const std::uint8_t*>(mips[m]);
        push(t);
    }

    // One RGBA16Float mip from linear RGB float pixels (width * height * 3), converted
    // (finite, clamped to the half range, alpha 1) while it is copied into staging memory.
    void enqueue_texture_rgb32f_as_rgba16f(std::uint32_t owner, rhi::TextureHandle dst, std::uint32_t width,
                                           std::uint32_t height, const float* rgb) {
        if (!dst.valid() || rgb == nullptr) return;
        Task t;
        t.kind = Kind::RgbFloatToHalf;
        t.owner = owner;
        t.texture = dst;
        t.format = rhi::Format::RGBA16Float;
        t.width = width;
        t.height = height;
        t.mip_count = 1;
        t.mip_src[0] = reinterpret_cast<const std::uint8_t*>(rgb);
        push(t);
    }

    // Drops the unrecorded tasks of `owner` (its resources are being destroyed).
    void cancel(std::uint32_t owner) {
        for (std::size_t i = first_; i < tasks_.size(); ++i) {
            if (tasks_[i].owner == owner) tasks_[i].kind = Kind::Done;
        }
        skip_done();
    }

    bool has_tasks() const { return first_ < tasks_.size(); }
    bool has_tasks(std::uint32_t owner) const {
        for (std::size_t i = first_; i < tasks_.size(); ++i) {
            if (tasks_[i].owner == owner && tasks_[i].kind != Kind::Done) return true;
        }
        return false;
    }
    // Bytes still to copy (progress, logs).
    std::size_t pending_bytes() const {
        std::size_t n = 0;
        for (std::size_t i = first_; i < tasks_.size(); ++i) n += remaining_bytes(tasks_[i]);
        return n;
    }

    // ---- Per frame --------------------------------------------------------------------------
    // Frees the staging space of finished submissions.
    void poll() {
        while (completed_ < last_ticket_ && device_->background_complete(completed_ + 1)) ++completed_;
        ring_.release(completed_);
    }

    // The background command list of this frame (begun on first use).
    rhi::CommandList& commands() {
        if (cmd_ == nullptr) cmd_ = &device_->begin_background();
        return *cmd_;
    }

    // Staging memory read by this frame's background commands (uniform parameters).
    bool allocate(std::size_t size, Span& out) {
        const std::size_t offset = ring_.allocate(size, kCopyAlignment);
        if (offset == StagingRing::kNoSpace) return false;
        out = {buffer_, offset, mapped_ + offset};
        return true;
    }

    // Records copies until the tasks are done, the staging ring is full, `deadline_ns`
    // (Clock::now_ns) has passed or `max_bytes` were copied. Returns the bytes copied.
    std::size_t pump(std::int64_t deadline_ns, std::size_t max_bytes) {
        std::size_t copied = 0;
        while (has_tasks() && copied < max_bytes) {
            const std::size_t n = step(tasks_[first_]);
            if (n == 0) break;  // ring full: wait for the GPU to finish older copies
            copied += n;
            skip_done();
            if (Clock::now_ns() >= deadline_ns) break;
        }
        return copied;
    }

    // Submits this frame's background commands, if any. Returns the ticket (0 = none).
    std::uint64_t submit() {
        if (cmd_ == nullptr) return 0;
        cmd_ = nullptr;
        const std::uint64_t ticket = device_->submit_background();
        ring_.close(ticket);
        if (ticket != 0) last_ticket_ = ticket;
        return ticket;
    }

    // Every recorded copy has been submitted and has finished on the GPU.
    bool idle() {
        if (has_tasks() || cmd_ != nullptr) return false;
        poll();
        return completed_ >= last_ticket_;
    }
    std::uint64_t last_ticket() const { return last_ticket_; }
    std::uint64_t completed_ticket() const { return completed_; }
    // Blocks until everything submitted so far has finished (synchronous loads).
    void wait() {
        if (last_ticket_ > 0) device_->wait_background(last_ticket_);
        poll();
    }

private:
    enum class Kind : std::uint8_t { Buffer, Texture, RgbFloatToHalf, Done };

    struct Task {
        Kind kind = Kind::Done;
        std::uint32_t owner = 0;
        rhi::BufferHandle buffer;
        rhi::TextureHandle texture;
        rhi::Format format = rhi::Format::Undefined;
        std::uint32_t width = 0, height = 0, layer = 0;
        std::uint32_t mip_count = 0;
        std::uint32_t mip = 0;     // texture: current mip
        std::size_t size = 0;      // buffer: total bytes
        std::size_t done = 0;      // buffer: bytes copied; texture: block rows of `mip` copied
        std::array<const std::uint8_t*, kMaxMips> mip_src{};
    };

    void push(const Task& t) {
        if (first_ == tasks_.size()) {  // all done: reuse the storage from the start
            tasks_.clear();
            first_ = 0;
        }
        tasks_.push_back(t);
    }

    void skip_done() {
        while (first_ < tasks_.size() && tasks_[first_].kind == Kind::Done) ++first_;
    }

    struct MipLayout {
        std::uint32_t w = 0, h = 0, block_h = 1;
        std::size_t rows = 0;      // block rows
        std::size_t row_bytes = 0;  // staging bytes per block row
        std::size_t src_row_bytes = 0;
    };
    static MipLayout layout(const Task& t, std::uint32_t mip) {
        MipLayout l;
        l.w = std::max(1u, t.width >> mip);
        l.h = std::max(1u, t.height >> mip);
        if (t.kind == Kind::RgbFloatToHalf) {
            l.rows = l.h;
            l.row_bytes = std::size_t{l.w} * 8;
            l.src_row_bytes = std::size_t{l.w} * 3 * sizeof(float);
            return l;
        }
        const rhi::FormatBlock b = rhi::format_block(t.format);
        l.block_h = b.height;
        l.rows = (l.h + b.height - 1) / b.height;
        l.row_bytes = (std::size_t{l.w} + b.width - 1) / b.width * b.bytes;
        l.src_row_bytes = l.row_bytes;
        return l;
    }

    static std::size_t remaining_bytes(const Task& t) {
        switch (t.kind) {
            case Kind::Buffer: return t.size - t.done;
            case Kind::Texture:
            case Kind::RgbFloatToHalf: {
                std::size_t n = 0;
                for (std::uint32_t m = t.mip; m < t.mip_count; ++m) {
                    const MipLayout l = layout(t, m);
                    n += (l.rows - (m == t.mip ? t.done : 0)) * l.row_bytes;
                }
                return n;
            }
            case Kind::Done: break;
        }
        return 0;
    }

    // Copies one chunk of `t`; returns the bytes staged (0 = no staging space).
    std::size_t step(Task& t) {
        if (t.kind == Kind::Buffer) {
            const std::size_t n = std::min(kChunkBytes, t.size - t.done);
            const std::size_t offset = ring_.allocate(n, kCopyAlignment);
            if (offset == StagingRing::kNoSpace) return 0;
            std::memcpy(mapped_ + offset, t.mip_src[0] + t.done, n);
            commands().copy_buffer(buffer_, offset, t.buffer, t.done, n);
            t.done += n;
            if (t.done == t.size) t.kind = Kind::Done;
            return n;
        }
        const MipLayout l = layout(t, t.mip);
        const std::size_t rows = std::min(l.rows - t.done, std::max<std::size_t>(1, kChunkBytes / l.row_bytes));
        const std::size_t bytes = rows * l.row_bytes;
        const std::size_t offset = ring_.allocate(bytes, kCopyAlignment);
        if (offset == StagingRing::kNoSpace) return 0;
        const std::uint8_t* src = t.mip_src[t.mip] + t.done * l.src_row_bytes;
        std::uint8_t* dst = mapped_ + offset;
        if (t.kind == Kind::RgbFloatToHalf) {
            convert_rows(reinterpret_cast<const float*>(src), reinterpret_cast<std::uint16_t*>(dst),
                         rows * std::size_t{l.w});
        } else {
            std::memcpy(dst, src, bytes);
        }
        rhi::CommandList& cmd = commands();
        if (t.mip == 0 && t.done == 0) cmd.barrier(t.texture, rhi::ResourceState::Undefined, rhi::ResourceState::CopyDst);
        const auto y = static_cast<std::uint32_t>(t.done * l.block_h);
        const std::uint32_t height = std::min(static_cast<std::uint32_t>(rows * l.block_h), l.h - y);
        cmd.copy_buffer_to_texture(buffer_, offset, l.row_bytes, t.texture, t.mip, t.layer, y, height);
        t.done += rows;
        if (t.done == l.rows) {
            t.done = 0;
            if (++t.mip == t.mip_count) {
                cmd.barrier(t.texture, rhi::ResourceState::CopyDst, rhi::ResourceState::ShaderRead);
                t.kind = Kind::Done;
            }
        }
        return bytes;
    }

    static void convert_rows(const float* rgb, std::uint16_t* rgba, std::size_t pixels) {
        constexpr float kHalfMax = 65000.0f;
        const std::uint16_t one = glm::packHalf1x16(1.0f);
        for (std::size_t i = 0; i < pixels; ++i) {
            for (std::size_t c = 0; c < 3; ++c) {
                const float v = rgb[i * 3 + c];
                rgba[i * 4 + c] = glm::packHalf1x16(std::isfinite(v) ? std::clamp(v, 0.0f, kHalfMax) : 0.0f);
            }
            rgba[i * 4 + 3] = one;
        }
    }

    rhi::Device* device_ = nullptr;
    rhi::BufferHandle buffer_;
    std::uint8_t* mapped_ = nullptr;
    StagingRing ring_;
    rhi::CommandList* cmd_ = nullptr;
    std::uint64_t last_ticket_ = 0;
    std::uint64_t completed_ = 0;
    std::vector<Task> tasks_;
    std::size_t first_ = 0;  // first unfinished task
};

}  // namespace engine
