#pragma once

// Draws RenderWorld::debug_lines (the physics view, U) in world space over the tone-mapped
// image: one instanced screen-space quad per line (shaders/debug_lines.slang), alpha
// blended into the sRGB output, on top of everything (default) or depth-tested against the
// scene depth with hidden parts faded.
//
// Memory: the per-line vertex buffer (Upload memory, one region per frame in flight of
// kMaxLines lines, 16 MB with 3 frames) is created by init(), so turning a debug view on
// allocates nothing in the frame loop. Lines beyond kMaxLines in one frame are not drawn
// (counted for the label; logged once).

#include <cstdint>
#include <span>

#include <glm/glm.hpp>

#include "physics/DebugLines.h"
#include "rendering/ShaderHotReload.h"  // PipelineRegistry
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

class DebugLineRenderer {
public:
    // The producer's cap (DebugLineList::max_lines): 5.6 MB per frame in flight.
    static constexpr std::uint32_t kMaxLines = 200000;

    // Creates the pipeline and the line buffer (load time) for an output target of `color_format`.
    bool init(rhi::Device& device, PipelineRegistry& pipelines, rhi::Format color_format);
    void shutdown(rhi::Device& device);

    // Copies this frame's lines (`lines`, then `more_lines`) into the frame's region, after
    // Device::begin_frame(). Returns the number of lines that will be drawn.
    std::uint32_t prepare(rhi::Device& device, std::uint32_t frame_index, std::span<const DebugLine> lines,
                          std::span<const DebugLine> more_lines = {});
    // Records the draw into the current (output) render pass. `scene_depth` is sampled when
    // `depth_tested`; it must be in ShaderRead state.
    void record(rhi::CommandList& cmd, UniformRing& uniforms, const glm::mat4& view_proj, std::uint32_t output_width,
                std::uint32_t output_height, rhi::TextureHandle scene_depth, std::uint32_t depth_width,
                std::uint32_t depth_height, bool depth_tested, float width_pixels);

    std::uint32_t dropped() const { return dropped_; }

private:
    struct alignas(4) LineVertex {
        float from[3];
        float to[3];
        std::uint32_t color;
    };
    static_assert(sizeof(LineVertex) == 28);

    rhi::GraphicsPipelineHandle pipeline_;
    rhi::BufferHandle buffer_;
    std::uint32_t frames_ = 0;
    std::uint32_t count_ = 0;   // lines in this frame's region
    std::size_t offset_ = 0;    // this frame's region
    std::uint32_t dropped_ = 0;
    bool overflow_logged_ = false;
};

}  // namespace engine
